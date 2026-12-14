"""Candidate forecasters. All map (B, L, C) -> (B, H, C)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RevIN(nn.Module):
    def __init__(self, c, affine=True, eps=1e-5):
        super().__init__()
        self.eps, self.affine = eps, affine
        if affine:
            self.w = nn.Parameter(torch.ones(c))
            self.b = nn.Parameter(torch.zeros(c))

    def norm(self, x):
        self.mu = x.mean(1, keepdim=True).detach()
        self.sd = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + self.eps).detach()
        x = (x - self.mu) / self.sd
        return x * self.w + self.b if self.affine else x

    def denorm(self, x):
        if self.affine:
            x = (x - self.b) / (self.w + self.eps * self.eps)
        return x * self.sd + self.mu


# ---------------------------------------------------------------- linear family (Zeng et al. 2023; Li et al. 2023)
class Linear(nn.Module):
    def __init__(self, L, H, C, **_):
        super().__init__()
        self.fc = nn.Linear(L, H)

    def forward(self, x):
        return self.fc(x.transpose(1, 2)).transpose(1, 2)


class NLinear(Linear):
    def forward(self, x):
        last = x[:, -1:, :].detach()
        return super().forward(x - last) + last


class DLinear(nn.Module):
    def __init__(self, L, H, C, kernel=25, **_):
        super().__init__()
        self.k = kernel
        self.fs, self.ft = nn.Linear(L, H), nn.Linear(L, H)

    def forward(self, x):
        p = (self.k - 1) // 2
        xp = torch.cat([x[:, :1].repeat(1, p, 1), x, x[:, -1:].repeat(1, p, 1)], 1)
        trend = F.avg_pool1d(xp.transpose(1, 2), self.k, 1).transpose(1, 2)
        seas = x - trend
        return (self.fs(seas.transpose(1, 2)) + self.ft(trend.transpose(1, 2))).transpose(1, 2)


class RLinear(nn.Module):
    def __init__(self, L, H, C, dropout=0.0, **_):
        super().__init__()
        self.rev = RevIN(C)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(L, H)

    def forward(self, x):
        x = self.rev.norm(x)
        y = self.fc(self.drop(x).transpose(1, 2)).transpose(1, 2)
        return self.rev.denorm(y)


class RMLP(nn.Module):
    def __init__(self, L, H, C, d_model=512, dropout=0.1, **_):
        super().__init__()
        self.rev = RevIN(C)
        self.mlp = nn.Sequential(nn.Linear(L, d_model), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_model, L))
        self.fc = nn.Linear(L, H)

    def forward(self, x):
        x = self.rev.norm(x).transpose(1, 2)
        y = self.fc(x + self.mlp(x)).transpose(1, 2)
        return self.rev.denorm(y)


# ---------------------------------------------------------------- PatchTST (Nie et al. 2023), supervised variant
class _ResAttn(nn.Module):
    def __init__(self, d, h, attn_drop=0.0, drop=0.0):
        super().__init__()
        self.h, self.dk = h, d // h
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.o = nn.Sequential(nn.Linear(d, d), nn.Dropout(drop))
        self.ad = nn.Dropout(attn_drop)
        self.scale = self.dk ** -0.5

    def forward(self, x, prev):
        B, N, D = x.shape
        q = self.q(x).view(B, N, self.h, self.dk).transpose(1, 2)
        k = self.k(x).view(B, N, self.h, self.dk).permute(0, 2, 3, 1)
        v = self.v(x).view(B, N, self.h, self.dk).transpose(1, 2)
        s = q @ k * self.scale
        if prev is not None:
            s = s + prev  # residual attention, as in the official implementation
        a = self.ad(F.softmax(s, -1))
        out = (a @ v).transpose(1, 2).reshape(B, N, D)
        return self.o(out), s


class _BN(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.bn = nn.BatchNorm1d(d)

    def forward(self, x):
        return self.bn(x.transpose(1, 2)).transpose(1, 2)


class _TSTLayer(nn.Module):
    def __init__(self, d, h, dff, drop):
        super().__init__()
        self.attn = _ResAttn(d, h, 0.0, drop)
        self.d1, self.n1 = nn.Dropout(drop), _BN(d)
        self.ff = nn.Sequential(nn.Linear(d, dff), nn.GELU(), nn.Dropout(drop), nn.Linear(dff, d))
        self.d2, self.n2 = nn.Dropout(drop), _BN(d)

    def forward(self, x, prev):
        a, s = self.attn(x, prev)
        x = self.n1(x + self.d1(a))
        x = self.n2(x + self.d2(self.ff(x)))
        return x, s


class PatchTST(nn.Module):
    def __init__(self, L, H, C, e_layers=3, n_heads=4, d_model=16, d_ff=128, dropout=0.3,
                 head_dropout=0.0, patch_len=16, stride=8, **_):
        super().__init__()
        self.rev = RevIN(C)
        self.pl, self.st = patch_len, stride
        n = (L - patch_len) // stride + 2  # +1 for padding_patch='end'
        self.wp = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.empty(n, d_model).uniform_(-0.02, 0.02))
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([_TSTLayer(d_model, n_heads, d_ff, dropout) for _ in range(e_layers)])
        self.head = nn.Sequential(nn.Flatten(-2), nn.Linear(n * d_model, H), nn.Dropout(head_dropout))

    def forward(self, x):
        B, L, C = x.shape
        z = self.rev.norm(x).transpose(1, 2)  # B C L
        z = F.pad(z, (0, self.st), mode="replicate")
        z = z.unfold(-1, self.pl, self.st)  # B C N P
        N = z.shape[2]
        u = self.drop(self.wp(z).reshape(B * C, N, -1) + self.pos)
        prev = None
        for lyr in self.layers:
            u, prev = lyr(u, prev)
        y = self.head(u.reshape(B, C, N, -1))  # flatten order is a permutation of head weights
        return self.rev.denorm(y.transpose(1, 2))


# ---------------------------------------------------------------- iTransformer (Liu et al. 2024), variate tokens
class ITransformer(nn.Module):
    def __init__(self, L, H, C, e_layers=2, n_heads=8, d_model=256, d_ff=256, dropout=0.1, **_):
        super().__init__()
        self.rev = RevIN(C, affine=False)
        self.emb = nn.Sequential(nn.Linear(L, d_model), nn.Dropout(dropout))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, activation="gelu", batch_first=True)
        self.enc = nn.TransformerEncoder(layer, e_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)
        self.proj = nn.Linear(d_model, H)

    def forward(self, x):
        z = self.rev.norm(x).transpose(1, 2)  # B C L
        y = self.proj(self.enc(self.emb(z))).transpose(1, 2)
        return self.rev.denorm(y)


REGISTRY = dict(Linear=Linear, NLinear=NLinear, DLinear=DLinear, RLinear=RLinear, RMLP=RMLP,
                PatchTST=PatchTST, iTransformer=ITransformer)
