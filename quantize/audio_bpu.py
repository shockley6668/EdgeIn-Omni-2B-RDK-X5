"""EdgeIn-Omni-2B Audio Encoder (24L Transformer + Projector) rewritten for RDK X5 BPU (Bayes-e).

- Stem (3x Conv2d + conv_out + sinusoidal pos_embed, 45 MB) runs in <3 ms on CPU for exact variable chunk lengths,
  producing permuted (xm [1, 1016, 1, W], xo [1, 8, 1, W]) and valid key gate [1, 1, W, 1] (W = 104 tokens = 8.0 s).
- BPU runs all 24 Transformer layers + ln_post + proj1/proj2 + 2048->16384->2048 AudioProjector (1,422 MB BF16 -> BPU).
- Exact masked attention: s = (K^T @ Q) + (gate - 1)*32; e = exp(narrow(s - max(s), -12, 0)) * gate.
"""
import json, math, os
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from safetensors import safe_open

OUTLIERS = [351, 730, 383, 894, 721, 914, 844, 893]
WINDOW = 104  # n_window_infer=800 frames -> 8 chunks * 13 tokens = 104 tokens


def narrow(x, lo, hi):
    return torch.clamp(x, lo, hi) * 0.9999


def gelu(x, c=5.0):
    return F.gelu(narrow(x, -c, c)) + F.relu(x - c)


def rsqrt(x):
    return 1.0 / torch.sqrt(x)


class SplitLayerNorm(nn.Module):
    def __init__(self, cm, co, eps=1e-5):
        super().__init__()
        self.fm, self.fo, self.eps = cm / (cm + co), co / (cm + co), eps
        self.wm = nn.Parameter(torch.ones(1, cm, 1, 1)); self.bm = nn.Parameter(torch.zeros(1, cm, 1, 1))
        self.wo = nn.Parameter(torch.ones(1, co, 1, 1)); self.bo = nn.Parameter(torch.zeros(1, co, 1, 1))

    def forward(self, xm, xo):
        mean = xm.mean(1, keepdim=True) * self.fm + xo.mean(1, keepdim=True) * self.fo
        dm, do = xm - mean, xo - mean
        var = (dm * dm).mean(1, keepdim=True) * self.fm + (do * do).mean(1, keepdim=True) * self.fo
        r = rsqrt(var + self.eps)
        return dm * r * self.wm + self.bm, do * r * self.wo + self.bo


class FullLayerNorm(nn.Module):
    def __init__(self, c, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.w = nn.Parameter(torch.ones(1, c, 1, 1))
        self.b = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        d = x - x.mean(1, keepdim=True)
        r = rsqrt((d * d).mean(1, keepdim=True) + self.eps)
        return d * r * self.w + self.b


class SplitConv(nn.Module):
    def __init__(self, ci, co, split_in=0, split_out=0):
        super().__init__()
        self.si, self.so = split_in, split_out
        if split_in:
            self.a = nn.Conv2d(ci - split_in, co, 1); self.b = nn.Conv2d(split_in, co, 1, bias=False)
        else:
            self.a = nn.Conv2d(ci, co - split_out, 1); self.b = nn.Conv2d(ci, split_out, 1)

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


class AudioAttention(nn.Module):
    T = 1.0 / 16

    def __init__(self, dim, heads, n, k):
        super().__init__()
        self.h, self.d, self.n = heads, dim // heads, n
        self.scale = self.d ** -0.5
        self.q, self.k, self.v = (SplitConv(dim, dim, split_in=k) for _ in range(3))
        self.proj = SplitConv(dim, dim, split_out=k)

    def forward(self, xm, xo, gate):
        # gate: [1, 1, N, 1] with 1.0 on valid keys and 0.0 on padded keys
        q = self.q(xm, xo).reshape(1, self.h, self.d, self.n)
        k = self.k(xm, xo).reshape(1, self.h, self.d, self.n)
        v1 = self.v(xm, xo).reshape(1, self.h, self.d, self.n)
        v2 = v1 * 1.5
        s = torch.matmul(k.permute(0, 1, 3, 2), q) + (gate - 1.0) * 32.0
        e = torch.exp(narrow(s - s.amax(2, keepdim=True), -12.0, 0.0)) * gate
        inv = rsqrt(e.sum(2, keepdim=True) + 1e-12)
        inv = inv * inv
        hi = F.relu(e - self.T)
        lo = e - hi
        y = torch.matmul(v1, lo) + torch.matmul(v2, hi) * (1.0 / 1.5)
        y = (y * inv).reshape(1, self.h * self.d, 1, self.n)
        return self.proj(y)


class AudioBlock(nn.Module):
    def __init__(self, dim, heads, ff, n, k):
        super().__init__()
        self.norm1, self.norm2 = SplitLayerNorm(dim - k, k), SplitLayerNorm(dim - k, k)
        self.attn = AudioAttention(dim, heads, n, k)
        self.fc1, self.fc2 = SplitConv(dim, ff, split_in=k), SplitConv(ff, dim, split_out=k)

    def forward(self, xm, xo, gate):
        ym, yo = self.attn(*self.norm1(xm, xo), gate)
        xm, xo = xm + ym, xo + yo
        ym, yo = self.fc2(gelu(self.fc1(*self.norm2(xm, xo))))
        return xm + ym, xo + yo


class AudioEncoderBPU(nn.Module):
    def __init__(self, acfg, pcfg, n=WINDOW):
        super().__init__()
        c, k = acfg["d_model"], len(OUTLIERS)
        self.c, self.k, self.n = c, k, n
        self.blocks = nn.ModuleList(
            AudioBlock(c, acfg["encoder_attention_heads"], acfg["encoder_ffn_dim"], n, k)
            for _ in range(acfg["encoder_layers"])
        )
        self.ln_post = SplitLayerNorm(c - k, k)
        self.proj1 = SplitConv(c, c, split_in=k)
        self.proj2 = nn.Conv2d(c, acfg["output_dim"], 1)
        # Align AudioProjector: 2048 -> 16384 -> 2048 split into 4 x 4096 chunks
        od, mid = pcfg["output_size"], pcfg["intermediate_size"]
        assert mid % 4 == 0
        ch = mid // 4
        self.anorm = FullLayerNorm(pcfg["norm_size"])
        self.ap1 = nn.ModuleList(nn.Conv2d(pcfg["input_size"], ch, 1) for _ in range(4))
        self.ap2 = nn.ModuleList(nn.Conv2d(ch, od, 1, bias=(i == 0)) for i in range(4))

    def forward(self, xm, xo, gate):
        for b in self.blocks:
            xm, xo = b(xm, xo, gate)
        h = self.proj2(gelu(self.proj1(*self.ln_post(xm, xo))))
        h = self.anorm(h)
        out = self.ap2[0](gelu(self.ap1[0](h)))
        for i in range(1, 4):
            out = out + self.ap2[i](gelu(self.ap1[i](h)))
        return out

    @torch.no_grad()
    def load(self, hf_dir):
        c, k = self.c, self.k
        perm = torch.tensor([i for i in range(c) if i not in set(OUTLIERS)] + OUTLIERS)
        w4 = lambda w: w[:, :, None, None]
        sd = {}
        with safe_open(os.path.join(hf_dir, "model-v2m-audio.safetensors"), framework="pt") as f:
            for key in f.keys():
                sd[key] = f.get_tensor(key).float()

        def norm(l, pre):
            w, b = sd[pre + ".weight"][perm].view(1, -1, 1, 1), sd[pre + ".bias"][perm].view(1, -1, 1, 1)
            l.wm.copy_(w[:, :-k]); l.wo.copy_(w[:, -k:]); l.bm.copy_(b[:, :-k]); l.bo.copy_(b[:, -k:])

        for i, blk in enumerate(self.blocks):
            p = f"audio_tower.layers.{i}."
            norm(blk.norm1, p + "self_attn_layer_norm")
            norm(blk.norm2, p + "final_layer_norm")
            scale = blk.attn.scale
            blk.attn.q.load(w4(sd[p + "self_attn.q_proj.weight"][:, perm] * scale), sd[p + "self_attn.q_proj.bias"] * scale)
            blk.attn.k.load(w4(sd[p + "self_attn.k_proj.weight"][:, perm]), sd[p + "self_attn.k_proj.bias"])
            blk.attn.v.load(w4(sd[p + "self_attn.v_proj.weight"][:, perm]), sd[p + "self_attn.v_proj.bias"])
            blk.attn.proj.load(w4(sd[p + "self_attn.out_proj.weight"][perm]), sd[p + "self_attn.out_proj.bias"][perm])
            blk.fc1.load(w4(sd[p + "fc1.weight"][:, perm]), sd[p + "fc1.bias"])
            blk.fc2.load(w4(sd[p + "fc2.weight"][perm]), sd[p + "fc2.bias"][perm])

        norm(self.ln_post, "audio_tower.ln_post")
        self.proj1.load(w4(sd["audio_tower.proj1.weight"][:, perm]), sd["audio_tower.proj1.bias"])
        self.proj2.weight.copy_(w4(sd["audio_tower.proj2.weight"]))
        self.proj2.bias.copy_(sd["audio_tower.proj2.bias"])

        self.anorm.w.copy_(sd["align.norm.weight"].view(1, -1, 1, 1))
        self.anorm.b.copy_(sd["align.norm.bias"].view(1, -1, 1, 1))
        oscale = float(sd["align.out_scale"].item())
        w1_chunks = sd["align.proj.weight"].chunk(4, dim=0)
        b1_chunks = sd["align.proj.bias"].chunk(4, dim=0)
        w2_chunks = (sd["align.proj2.weight"] * oscale).chunk(4, dim=1)
        for i in range(4):
            self.ap1[i].weight.copy_(w4(w1_chunks[i]))
            self.ap1[i].bias.copy_(b1_chunks[i])
            self.ap2[i].weight.copy_(w4(w2_chunks[i]))
        self.ap2[0].bias.copy_(sd["align.proj2.bias"] * oscale)
        return self


class AudioStemCPU(nn.Module):
    """Exact 3-Conv2d + conv_out + sinusoidal pos_embed stem (45 MB), emitting permuted (xm, xo, gate) windows."""
    def __init__(self, hf_dir):
        super().__init__()
        cfg = json.load(open(os.path.join(hf_dir, "config.json")))["audio_config"]
        from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            SinusoidsPositionEmbedding, chunk_and_pad_features, get_valid_indices,
        )
        ac = Qwen3OmniMoeAudioEncoderConfig(**cfg)
        self.n_window = ac.n_window
        self.chunk_and_pad = chunk_and_pad_features
        self.get_valid = get_valid_indices
        d = ac.downsample_hidden_size
        self.conv2d1 = nn.Conv2d(1, d, 3, 2, padding=1)
        self.conv2d2 = nn.Conv2d(d, d, 3, 2, padding=1)
        self.conv2d3 = nn.Conv2d(d, d, 3, 2, padding=1)
        in_f = d * ((((ac.num_mel_bins + 1) // 2 + 1) // 2 + 1) // 2)
        self.conv_out = nn.Linear(in_f, ac.d_model, bias=False)
        self.pos = SinusoidsPositionEmbedding(ac.max_source_positions, ac.d_model)
        c, k = ac.d_model, len(OUTLIERS)
        self.k = k
        perm = torch.tensor([i for i in range(c) if i not in set(OUTLIERS)] + OUTLIERS)
        with safe_open(os.path.join(hf_dir, "model-v2m-audio.safetensors"), framework="pt") as f:
            for name in ("conv2d1", "conv2d2", "conv2d3"):
                getattr(self, name).weight.data.copy_(f.get_tensor(f"audio_tower.{name}.weight").float())
                getattr(self, name).bias.data.copy_(f.get_tensor(f"audio_tower.{name}.bias").float())
            # permute output channels of conv_out and pos_embed once so runtime needs zero permutation
            self.conv_out.weight.data.copy_(f.get_tensor("audio_tower.conv_out.weight").float()[perm])
        self.register_buffer("pos_perm", self.pos.positional_embedding[:, perm].float(), persistent=False)

    @torch.no_grad()
    def extract_windows(self, mel, window=WINDOW):
        # mel: [128, T] float32 tensor
        padded, chunks = self.chunk_and_pad(mel, torch.tensor([mel.shape[1]], dtype=torch.long), self.n_window)
        valid = self.get_valid(chunks, self.n_window)
        x = F.gelu(self.conv2d1(padded.unsqueeze(1)))
        x = F.gelu(self.conv2d2(x))
        x = F.gelu(self.conv2d3(x))
        b, c, f, t = x.size()
        x = self.conv_out(x.permute(0, 3, 1, 2).contiguous().view(b, t, c * f))
        x = x + self.pos_perm[:t].unsqueeze(0)
        tokens = torch.index_select(x.reshape(-1, x.shape[-1]), 0, valid)  # [N, 1024]
        windows = []
        for s in range(0, len(tokens), window):
            seg = tokens[s : s + window]
            L = len(seg)
            if L < window:
                # repeat token 0 in padded slots so dummy activations stay in normal range; gate masks them to 0
                pad = seg[:1].expand(window - L, -1)
                seg_pad = torch.cat([seg, pad], dim=0)
            else:
                seg_pad = seg
            seg4 = seg_pad.T.view(1, -1, 1, window)
            xm = seg4[:, :-self.k].contiguous()
            xo = seg4[:, -self.k:].contiguous()
            gate = torch.zeros(1, 1, window, 1, dtype=torch.float32)
            gate[:, :, :L, :] = 1.0
            windows.append((xm, xo, gate, L))
        return windows
