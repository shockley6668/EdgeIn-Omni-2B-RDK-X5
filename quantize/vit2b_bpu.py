import json, math, os
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from safetensors import safe_open

OUTLIERS = [201, 62, 781, 857, 48, 255, 1020, 431, 321, 307, 976, 490, 151, 511, 43, 231]

def load_vision_state(hf_dir):
    out = {}
    pre = "thinker.model.visual."
    with safe_open(os.path.join(hf_dir, "model-lm-0.safetensors"), framework="pt") as f:
        for k in f.keys():
            if k.startswith(pre):
                out[k[len(pre):]] = f.get_tensor(k).float()
    return out

def narrow(x, lo, hi):
    return torch.clamp(x, lo, hi) * 0.9999

def gelu(x, c=5.0):
    return F.gelu(narrow(x, -c, c)) + F.relu(x - c)

def rsqrt(x):
    return 1.0 / torch.sqrt(x)

class SplitLayerNorm(nn.Module):
    def __init__(self, cm, co, eps=1e-6, t=None):
        super().__init__()
        self.fm, self.fo, self.eps, self.t = cm / (cm + co), co / (cm + co), eps, t
        self.clip = None if t is None else math.sqrt((cm + co) * t)
        self.wm = nn.Parameter(torch.ones(1, cm, 1, 1)); self.bm = nn.Parameter(torch.zeros(1, cm, 1, 1))
        self.wo = nn.Parameter(torch.ones(1, co, 1, 1)); self.bo = nn.Parameter(torch.zeros(1, co, 1, 1))

    def forward(self, xm, xo):
        mean = xm.mean(1, keepdim=True) * self.fm + xo.mean(1, keepdim=True) * self.fo
        dm, do = xm - mean, xo - mean
        vm = (dm * dm).mean(1, keepdim=True) * self.fm
        var = vm + (do * do).mean(1, keepdim=True) * self.fo
        if self.t is None:
            r = rsqrt(var + self.eps)
        else:
            dc = torch.clamp(do, -self.clip, self.clip)
            low = narrow(vm + (dc * dc).mean(1, keepdim=True) * self.fo, 0.0, self.t)
            high = torch.clamp(var, self.t, 1e9)
            r = rsqrt(low + self.eps) + (rsqrt(high) - self.t ** -0.5)
        return dm * r * self.wm + self.bm, do * r * self.wo + self.bo

class SplitConv(nn.Module):
    def __init__(self, ci, co, k=1, split_in=0, split_out=0):
        super().__init__()
        self.si, self.so = split_in, split_out
        if split_in:
            self.a = nn.Conv2d(ci - split_in, co, k, k); self.b = nn.Conv2d(split_in, co, k, k, bias=False)
        else:
            self.a = nn.Conv2d(ci, co - split_out, k, k); self.b = nn.Conv2d(ci, split_out, k, k)

    def forward(self, *x):
        if self.si:
            return self.a(x[0]) + self.b(x[1])
        return self.a(x[0]), self.b(x[0])

    def load(self, w, b):
        if self.si:
            self.a.weight.copy_(w[:, :-self.si]); self.b.weight.copy_(w[:, -self.si:]); self.a.bias.copy_(b)
        else:
            self.a.weight.copy_(w[:-self.so]); self.b.weight.copy_(w[-self.so:])
            self.a.bias.copy_(b[:-self.so]); self.b.bias.copy_(b[-self.so:])

class Attention(nn.Module):
    T = 1.0 / 16
    def __init__(self, dim, heads, n, k):
        super().__init__()
        self.h, self.d, self.n = heads, dim // heads, n
        self.q, self.k, self.v = (SplitConv(dim, dim, split_in=k) for _ in range(3))
        self.proj = SplitConv(dim, dim, split_out=k)
        for t in ("qcos", "qsin", "kcos", "ksin"):
            self.register_buffer(t, torch.zeros(1, 1, self.d, n))

    def rope(self, x, cos, sin):
        x = x.reshape(1, self.h, self.d, self.n)
        a, b = x[:, :, : self.d // 2], x[:, :, self.d // 2:]
        return x * cos + torch.cat((b, a), 2) * sin

    def forward(self, xm, xo):
        _, _, hh, ww = xm.shape
        q = self.rope(self.q(xm, xo), self.qcos, self.qsin)
        k = self.rope(self.k(xm, xo), self.kcos, self.ksin)
        v1 = self.v(xm, xo).reshape(1, self.h, self.d, self.n)
        v2 = v1 * 1.5
        s = torch.matmul(k.permute(0, 1, 3, 2), q)
        e = torch.exp(narrow(s - s.amax(2, keepdim=True), -12.0, 0.0))
        inv = rsqrt(e.sum(2, keepdim=True))
        inv = inv * inv
        hi = F.relu(e - self.T)
        lo = e - hi
        y = torch.matmul(v1, lo) + torch.matmul(v2, hi) * (1.0 / 1.5)
        y = (y * inv).reshape(1, self.h * self.d, hh, ww)
        return self.proj(y)

class Block(nn.Module):
    def __init__(self, dim, heads, ff, n, k, t=None):
        super().__init__()
        self.norm1, self.norm2 = SplitLayerNorm(dim - k, k, t=t), SplitLayerNorm(dim - k, k, t=t)
        self.attn = Attention(dim, heads, n, k)
        self.fc1, self.fc2 = SplitConv(dim, ff, split_in=k), SplitConv(ff, dim, split_out=k)

    def forward(self, xm, xo):
        ym, yo = self.attn(*self.norm1(xm, xo))
        xm, xo = xm + ym, xo + yo
        ym, yo = self.fc2(gelu(self.fc1(*self.norm2(xm, xo))))
        return xm + ym, xo + yo

class VisionBPU(nn.Module):
    def __init__(self, cfg, h, w):
        super().__init__()
        p, m, k = cfg["patch_size"], cfg["spatial_merge_size"], len(OUTLIERS)
        assert h % (p * m) == 0 and w % (p * m) == 0
        self.cfg, self.gh, self.gw = cfg, h // p, w // p
        c = cfg["hidden_size"]
        self.patch = SplitConv(3, c, p, split_out=k)
        self.register_buffer("posm", torch.zeros(1, c - k, self.gh, self.gw))
        self.register_buffer("poso", torch.zeros(1, k, self.gh, self.gw))
        self.blocks = nn.ModuleList(
            Block(c, cfg["num_heads"], cfg["intermediate_size"], self.gh * self.gw, k) for _ in range(cfg["depth"])
        )
        self.norm = SplitLayerNorm(c - k, k, t=180.0)
        self.fc1 = SplitConv(c, c * m * m, m, split_in=k)
        self.fc2 = nn.Conv2d(c * m * m, cfg["out_hidden_size"], 1)

    def forward(self, x):
        xm, xo = self.patch(x)
        xm, xo = xm + self.posm, xo + self.poso
        for b in self.blocks:
            xm, xo = b(xm, xo)
        return self.fc2(gelu(self.fc1(*self.norm(xm, xo))))

    @torch.no_grad()
    def load(self, sd):
        c, m, k = self.cfg["hidden_size"], self.cfg["spatial_merge_size"], len(OUTLIERS)
        perm = torch.tensor([i for i in range(c) if i not in set(OUTLIERS)] + OUTLIERS)
        w4 = lambda w: w[:, :, None, None]
        def norm(l, n):
            w, b = sd[n + ".weight"][perm].view(1, -1, 1, 1), sd[n + ".bias"][perm].view(1, -1, 1, 1)
            l.wm.copy_(w[:, :-k]); l.wo.copy_(w[:, -k:]); l.bm.copy_(b[:, :-k]); l.bo.copy_(b[:, -k:])
        self.patch.load(sd["patch_embed.proj.weight"].sum(2)[perm], sd["patch_embed.proj.bias"][perm])
        g = int(math.isqrt(self.cfg["num_position_embeddings"]))
        grid = sd["pos_embed.weight"].view(g, g, c).permute(2, 0, 1)[None][:, perm]
        pos = F.interpolate(grid, size=(self.gh, self.gw), mode="bilinear", align_corners=True)
        self.posm.copy_(pos[:, :-k]); self.poso.copy_(pos[:, -k:])
        d = c // self.cfg["num_heads"]
        inv = 1.0 / (10000.0 ** (torch.arange(0, d // 2, 2).float() / (d // 2)))
        r, cc = torch.meshgrid(torch.arange(self.gh), torch.arange(self.gw), indexing="ij")
        f = torch.cat((r.reshape(-1, 1).float() * inv, cc.reshape(-1, 1).float() * inv), 1)
        cos = torch.cat((f, f), 1).cos().T[None, None]
        sin = torch.cat((-f.sin(), f.sin()), 1).T[None, None]
        scale = d ** -0.5
        for i, b in enumerate(self.blocks):
            s = f"blocks.{i}."
            norm(b.norm1, s + "norm1"); norm(b.norm2, s + "norm2")
            for l, w, bb in zip((b.attn.q, b.attn.k, b.attn.v), sd[s + "attn.qkv.weight"].chunk(3), sd[s + "attn.qkv.bias"].chunk(3)):
                l.load(w4(w[:, perm]), bb)
            b.attn.proj.load(w4(sd[s + "attn.proj.weight"][perm]), sd[s + "attn.proj.bias"][perm])
            b.fc1.load(w4(sd[s + "mlp.linear_fc1.weight"][:, perm]), sd[s + "mlp.linear_fc1.bias"])
            b.fc2.load(w4(sd[s + "mlp.linear_fc2.weight"][perm]), sd[s + "mlp.linear_fc2.bias"][perm])
            b.attn.qcos.copy_(cos * scale); b.attn.qsin.copy_(sin * scale)
            b.attn.kcos.copy_(cos); b.attn.ksin.copy_(sin)
        norm(self.norm, "merger.norm")
        w = sd["merger.linear_fc1.weight"]
        self.fc1.load(w.view(w.shape[0], m, m, c)[..., perm].permute(0, 3, 1, 2), sd["merger.linear_fc1.bias"])
        self.fc2.weight.copy_(w4(sd["merger.linear_fc2.weight"])); self.fc2.bias.copy_(sd["merger.linear_fc2.bias"])
        return self

def build(hf_dir, h=448, w=448):
    cfg = json.load(open(os.path.join(hf_dir, "config.json")))["thinker_config"]["vision_config"]
    return VisionBPU(cfg, h, w).load(load_vision_state(hf_dir)).eval()
