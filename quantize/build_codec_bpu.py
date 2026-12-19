import os, sys, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.expanduser('~/edgein-omni-x5/hf'))
from codec_edgeinstant import EdgeInstantCodecDecoder
from safetensors import safe_open

class CausalConv2d1D(nn.Module):
    def __init__(self, m):
        super().__init__()
        c = m.conv
        self.pad = m.padding
        self.conv = nn.Conv2d(c.in_channels, c.out_channels, (1, c.kernel_size[0]),
                              stride=(1, c.stride[0]), dilation=(1, c.dilation[0]),
                              groups=c.groups, bias=(c.bias is not None))
        with torch.no_grad():
            self.conv.weight.copy_(c.weight.unsqueeze(2))
            if c.bias is not None:
                self.conv.bias.copy_(c.bias)
    def forward(self, x):
        if self.pad:
            x = F.pad(x, (self.pad, 0, 0, 0))
        return self.conv(x)

class CausalTransConv2d1D_Polyphase(nn.Module):
    """Exact algebraic rewrite of CausalTransConv1d(in_c, out_c, k=2*s, s=s, right_pad=s)
    into pure BPU-native Conv2d(k=(1,2)) + Reshape/Transpose (0 CPU fallback!)."""
    def __init__(self, m):
        super().__init__()
        c = m.conv
        in_c, out_c, k = c.weight.shape
        s = c.stride[0]
        assert k == 2 * s and m.right_pad == s
        self.out_c = out_c
        self.s = s
        # ConvTranspose1d output at t*s + r (0 <= r < s):
        #   sum_i W[i, o, r] * x[i, t] + W[i, o, r+s] * x[i, t-1] + b[o]
        # Equivalent to Causal Conv1d(k=2, left_pad=1) with weight[o*s + r, i, 0] = W[i, o, r+s] (for x[t-1])
        #                                              and weight[o*s + r, i, 1] = W[i, o, r]   (for x[t])
        w_t = c.weight.detach().float()  # [in_c, out_c, 2*s]
        b_t = c.bias.detach().float() if c.bias is not None else torch.zeros(out_c)
        # Split into chunks of out_c so each Conv2d has out_channels <= 2048
        w_full = torch.zeros(out_c, s, in_c, 1, 2)
        for r in range(s):
            w_full[:, r, :, 0, 0] = w_t[:, :, r + s].T  # x[t-1]
            w_full[:, r, :, 0, 1] = w_t[:, :, r].T      # x[t]
        w_full = w_full.reshape(out_c * s, in_c, 1, 2)
        b_full = b_t.unsqueeze(1).expand(out_c, s).reshape(out_c * s)
        # Split into 2 convs if out_c*s > 3072
        if out_c * s > 3072:
            half = out_c // 2
            self.c1 = nn.Conv2d(in_c, half * s, (1, 2), bias=True)
            self.c2 = nn.Conv2d(in_c, (out_c - half) * s, (1, 2), bias=True)
            with torch.no_grad():
                self.c1.weight.copy_(w_full[:half * s]); self.c1.bias.copy_(b_full[:half * s])
                self.c2.weight.copy_(w_full[half * s:]); self.c2.bias.copy_(b_full[half * s:])
            self.split = True
        else:
            self.c1 = nn.Conv2d(in_c, out_c * s, (1, 2), bias=True)
            with torch.no_grad():
                self.c1.weight.copy_(w_full); self.c1.bias.copy_(b_full)
            self.split = False

    def forward(self, x):
        # x: [1, in_c, 1, W]
        xp = F.pad(x, (1, 0, 0, 0))
        W = x.shape[3]
        if self.split:
            y1 = self.c1(xp)
            y2 = self.c2(xp)
            y = torch.cat([y1, y2], dim=1)
        else:
            y = self.c1(xp)
        # y: [1, out_c * s, 1, W] -> [1, out_c, s, W] -> [1, out_c, W, s] -> [1, out_c, 1, W*s]
        y = y.reshape(1, self.out_c, self.s, W).permute(0, 1, 3, 2).reshape(1, self.out_c, 1, W * self.s)
        return y

class CausalTransConv2d1D(nn.Module):
    def __init__(self, m):
        super().__init__()
        c = m.conv
        self.right_pad = m.right_pad
        self.conv = nn.ConvTranspose2d(c.in_channels, c.out_channels, (1, c.kernel_size[0]),
                                       stride=(1, c.stride[0]), bias=(c.bias is not None))
        with torch.no_grad():
            self.conv.weight.copy_(c.weight.unsqueeze(2))
            if c.bias is not None:
                self.conv.bias.copy_(c.bias)
    def forward(self, x):
        y = self.conv(x)
        if self.right_pad:
            y = y[:, :, :, :-self.right_pad]
        return y

class Snake2d(nn.Module):
    def __init__(self, m):
        super().__init__()
        a = torch.exp(m.alpha.float()).view(1, -1, 1, 1)
        b = (1.0 / (torch.exp(m.beta.float()) + 1e-9)).view(1, -1, 1, 1)
        self.register_buffer('a', a)
        self.register_buffer('b', b)
    def forward(self, x):
        s = torch.sin(x * self.a)
        return x + (s * s) * self.b

class ResUnit2d(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.act1 = Snake2d(m.act1)
        self.conv1 = CausalConv2d1D(m.conv1)
        self.act2 = Snake2d(m.act2)
        self.conv2 = CausalConv2d1D(m.conv2)
    def forward(self, x):
        return x + self.conv2(self.act2(self.conv1(self.act1(x))))

class CodecDecoderBPU(nn.Module):
    def __init__(self, codec):
        super().__init__()
        layers = [CausalConv2d1D(codec.decoder[0])]
        for stage in codec.decoder[1:-2]:
            for blk in stage.block:
                cls = type(blk).__name__
                if 'Snake' in cls: layers.append(Snake2d(blk))
                elif 'TransConv' in cls:
                    if True:
                        layers.append(CausalTransConv2d1D_Polyphase(blk))
                    else:
                        layers.append(CausalTransConv2d1D(blk))
                else: layers.append(ResUnit2d(blk))
        layers.append(Snake2d(codec.decoder[-2]))
        layers.append(CausalConv2d1D(codec.decoder[-1]))
        self.layers = nn.ModuleList(layers)
    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return torch.clamp(x, -1.0, 1.0)

hf = os.path.expanduser('~/edgein-omni-x5/hf')
cfg = json.load(open(hf + '/config.json'))['codec_config']
codec = EdgeInstantCodecDecoder(cfg).eval()
sd = {}
with safe_open(hf + '/model-duplex.safetensors', framework='pt') as f:
    for k in f.keys():
        if k.startswith('codec.'):
            sd[k[len('codec.'):]] = f.get_tensor(k).float()
codec.load_state_dict(sd, strict=False)
bpu_dec = CodecDecoderBPU(codec).eval()

T = 8
x = torch.randn(1, 1024, 1, 4 * T)
with torch.no_grad():
    y_bpu = bpu_dec(x)
    h = x.squeeze(2)
    for blk in codec.decoder:
        h = blk(h)
    y_ref = h.clamp(-1, 1)
    diff = (y_bpu.squeeze(2) - y_ref).abs().max().item()
out_onnx = os.path.expanduser(f'~/edgein-omni-x5/codec_bpu/codec_dec_T{T}_poly.onnx')
torch.onnx.export(bpu_dec, (x,), out_onnx, input_names=['dec_in'], output_names=['pcm'], opset_version=11)
print(f'T={T}: W_in={4*T} -> W_out={y_bpu.shape[-1]} | max_diff={diff:.2e} | saved {out_onnx}')
