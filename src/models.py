"""Baselines (resnet50 / efficientnetv2_s / swinv2_tiny) and the proposed DS-CAOF dual-stream model.

DS-CAOF = local CNN stream (lesions) + global Swin stream (retinal context) + bidirectional
cross-attention fusion, trained with the hybrid focal+CORAL head. `--fusion concat` is the ablation
that keeps both streams but removes cross-attention.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

TIMM_NAMES = {
    "resnet50": "resnet50",
    "efficientnetv2_s": "tf_efficientnetv2_s",
    "swinv2_tiny": "swinv2_tiny_window16_256",
    "convnextv2_tiny": "convnextv2_tiny",
}
FUSIONS = ("concat", "cross_attn", "cross_g2l", "cross_l2g")


def _kw(arch: str, img_size: int) -> dict:
    return {"img_size": img_size} if arch == "swinv2_tiny" else {}


class Baseline(nn.Module):
    def __init__(self, arch: str, out_dim: int, img_size: int, pretrained: bool = True):
        super().__init__()
        self.net = timm.create_model(TIMM_NAMES[arch], pretrained=pretrained, num_classes=out_dim,
                                     drop_rate=0.2, **_kw(arch, img_size))
        self.new_params = list(self.net.get_classifier().parameters())

    def forward(self, x):
        return self.net(x)


class StreamExtractor(nn.Module):
    """timm backbone returning ONE feature map (the one with the requested stride) as NCHW + 1x1 projection to D."""

    def __init__(self, arch: str, stride: int, dim: int, img_size: int, pretrained: bool):
        super().__init__()
        probe = timm.create_model(TIMM_NAMES[arch], pretrained=False, features_only=True, **_kw(arch, img_size))
        reds = probe.feature_info.reduction()
        assert stride in reds, f"{arch} has no stride-{stride} stage (has {reds})"
        i = reds.index(stride)
        self.body = timm.create_model(TIMM_NAMES[arch], pretrained=pretrained, features_only=True,
                                      out_indices=(i,), **_kw(arch, img_size))
        self.c = self.body.feature_info.channels()[0]
        self.proj = nn.Conv2d(self.c, dim, 1)
        self.stride = stride

    def forward(self, x):
        f = self.body(x)[0]
        if f.shape[1] != self.c and f.shape[-1] == self.c:  # NHWC (Swin) -> NCHW
            f = f.permute(0, 3, 1, 2)
        return self.proj(f.contiguous())  # B, D, H, W


class CrossAttention(nn.Module):
    """q' = LN(q + Attn(q -> kv)); multi-head, scaled-dot-product (flash/mem-efficient kernels under bf16)."""

    def __init__(self, dim: int, heads: int = 8, drop: float = 0.0):
        super().__init__()
        self.h, self.drop = heads, drop
        self.nq, self.nkv = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.kv, self.o = nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)
        self.ln = nn.LayerNorm(dim)
        self.store_attn, self.last_attn = False, None  # XAI only; off during training

    def forward(self, q_tok, kv_tok):
        B, Nq, D = q_tok.shape
        q = self.q(self.nq(q_tok)).view(B, Nq, self.h, -1).transpose(1, 2)
        k, v = self.kv(self.nkv(kv_tok)).view(B, -1, 2, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        if self.store_attn:  # explicit softmax so the weights can be read out (same maths as SDPA)
            w = torch.softmax((q @ k.transpose(-2, -1)) / (q.size(-1) ** 0.5), dim=-1)
            self.last_attn = w.mean(1).detach()  # B, Nq, Nkv (head-averaged)
            a = w @ v
        else:
            a = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0)
        return self.ln(q_tok + self.o(a.transpose(1, 2).reshape(B, Nq, D)))


class DSCAOF(nn.Module):
    def __init__(self, out_dim: int, img_size: int, fusion: str = "cross_attn", dim: int = 256, heads: int = 8,
                 local: str = "convnextv2_tiny", glob: str = "swinv2_tiny", local_stride: int = 16,
                 global_stride: int = 32, pretrained: bool = True):
        super().__init__()
        assert fusion in FUSIONS
        self.fusion = fusion
        self.local = StreamExtractor(local, local_stride, dim, img_size, pretrained)
        self.glob = StreamExtractor(glob, global_stride, dim, img_size, pretrained)
        if fusion != "concat":
            self.g2l = CrossAttention(dim, heads) if fusion in ("cross_attn", "cross_g2l") else None
            self.l2g = CrossAttention(dim, heads) if fusion in ("cross_attn", "cross_l2g") else None
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * dim, out_dim))
        self.new_params = [p for m in (self.local.proj, self.glob.proj, self.head,
                                       *[getattr(self, n, None) for n in ("g2l", "l2g") if getattr(self, n, None) is not None])
                           for p in m.parameters()]

    def forward(self, x):
        L = self.local(x).flatten(2).transpose(1, 2)  # B, N_l, D
        G = self.glob(x).flatten(2).transpose(1, 2)   # B, N_g, D
        if self.fusion != "concat":
            # Direction A: global tokens query local K/V; Direction B: local tokens query global K/V.
            # Both use the ORIGINAL (pre-fusion) tokens of the other stream.
            G2 = self.g2l(G, L) if self.g2l is not None else G
            L2 = self.l2g(L, G) if self.l2g is not None else L
            L, G = L2, G2
        return self.head(torch.cat([G.mean(1), L.mean(1)], dim=1))


def build_model(model: str, out_dim: int, img_size: int, fusion: str = "cross_attn", pretrained: bool = True,
                local: str = "convnextv2_tiny", glob: str = "swinv2_tiny") -> nn.Module:
    if model == "dscaof":
        return DSCAOF(out_dim, img_size, fusion, local=local, glob=glob, pretrained=pretrained)
    return Baseline(model, out_dim, img_size, pretrained)
