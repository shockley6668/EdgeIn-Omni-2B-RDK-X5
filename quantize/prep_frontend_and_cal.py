import os, sys, json, ctypes, subprocess, tempfile, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, onnx
from onnxruntime.quantization import quantize_dynamic, QuantType
sys.path.insert(0, os.path.expanduser('~/edgein-omni-x5/hf'))
from codec_edgeinstant import EdgeInstantCodecDecoder
from safetensors import safe_open

hf = os.path.expanduser('~/edgein-omni-x5/hf')
out_dir = os.path.expanduser('~/edgein-omni-x5/codec_bpu')
cal_dir = os.path.join(out_dir, 'cal_T8')
os.makedirs(cal_dir, exist_ok=True)

cfg = json.load(open(hf + '/config.json'))['codec_config']
codec = EdgeInstantCodecDecoder(cfg).eval()
sd = {}
with safe_open(hf + '/model-duplex.safetensors', framework='pt') as f:
    for k in f.keys():
        if k.startswith('codec.'):
            sd[k[len('codec.'):]] = f.get_tensor(k).float()
codec.load_state_dict(sd, strict=False)

class CleanCausalConv1d(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.pad = m.padding
        self.conv = m.conv
    def forward(self, x):
        if self.pad:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)

class CodecFrontend(nn.Module):
    def __init__(self, codec):
        super().__init__()
        self.quantizer = codec.quantizer
        self.pre_conv = CleanCausalConv1d(codec.pre_conv)
        self.pre_transformer = codec.pre_transformer
        self.upsample = codec.upsample
        for blocks in self.upsample:
            blocks[1].dwconv = CleanCausalConv1d(blocks[1].dwconv)
        for rvq in (self.quantizer.rvq_first, self.quantizer.rvq_rest):
            for layer in rvq.vq.layers:
                cb = layer._codebook
                with torch.no_grad():
                    cb.embedding_sum.div_(cb.cluster_usage.clamp(min=1e-5)[:, None])
                    cb.cluster_usage.fill_(1.0)
    def forward(self, codes):
        h = self.quantizer(codes.transpose(1, 2))
        h = self.pre_conv(h).transpose(1, 2)
        h = self.pre_transformer(h).transpose(1, 2)
        for blocks in self.upsample:
            for b in blocks:
                h = b(h)
        return h

frontend = CodecFrontend(codec).eval()
dummy_codes = torch.randint(0, 2048, (1, 20, 16), dtype=torch.long)
fe_fp32 = os.path.join(out_dir, 'edgein_codec_frontend_fp32.onnx')
fe_fp16 = os.path.join(out_dir, 'edgein_codec_frontend_fp16.onnx')
torch.onnx.export(
    frontend, (dummy_codes,), fe_fp32,
    input_names=['codes'], output_names=['dec_in'],
    dynamic_axes={'codes': {1: 'n_frames'}, 'dec_in': {2: 'n_4frames'}},
    opset_version=14,
)
fe_int8 = os.path.join(out_dir, 'edgein_codec_frontend_int8.onnx')
quantize_dynamic(fe_fp32, fe_int8, weight_type=QuantType.QInt8, op_types_to_quantize=['MatMul'])
fe_fp16 = fe_int8

# Verify dynamic shapes in ORT
import onnxruntime as ort
sess = ort.InferenceSession(fe_int8, providers=['CPUExecutionProvider'])
for nf in (8, 17, 35):
    c = torch.randint(0, 2048, (1, nf, 16), dtype=torch.long)
    with torch.no_grad(): ref = frontend(c).numpy()
    got = sess.run(None, {'codes': c.numpy()})[0]
    diff = np.abs(ref - got).max()
    print(f'  frontend dynamic test nf={nf}: out={got.shape} max_diff={diff:.4f}')
print(f'Exported frontend FP16: {os.path.getsize(fe_fp16)/1e6:.1f} MB')

# Generate real speech Talker codes
prompts = [
    'Introduce yourself in two friendly sentences.',
    '用中文简短介绍一下你自己和天气。',
    'Explain how a rocket launches into space in two sentences.',
    '你好，请问今天北京天气怎么样？请用两句话回答。',
    'Tell me a short cheerful joke about a robot.',
    '请用轻松的语气给我讲一个简短的笑话。',
]
cli = os.path.expanduser('~/edgein-omni-x5/duplex/llama-omni-cli-host')
gguf = os.path.expanduser('~/edgein-omni-x5/gguf/edgein-omni-2b-thinker-x5-s8.gguf')
talk_so = ctypes.CDLL(os.path.expanduser('~/edgein-omni-x5/duplex/libtalker_host.so'))
talk_so.talker_load.argtypes = [ctypes.c_char_p]; talk_so.talker_load.restype = ctypes.c_void_p
talk_so.talker_free.argtypes = [ctypes.c_void_p]
talk_so.talker_generate.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
    ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
]
talk_so.talker_generate.restype = ctypes.c_int
eng = talk_so.talker_load(os.path.expanduser('~/edgein-omni-x5/duplex/edgein_talker_int8.bin').encode())

p = subprocess.Popen([cli, '-m', gguf, '-t', '16', '-c', '512', '--server'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
assert p.stdout.readline().strip() == 'READY'

all_codes = []
for idx, q in enumerate(prompts):
    with tempfile.TemporaryDirectory() as d:
        open(f'{d}/pre.txt', 'w').write(f'<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
        open(f'{d}/params.txt', 'w').write('48 0.3\n')
        p.stdin.write(f'RUN {d}\n'); p.stdin.flush()
        p.stdout.readline()
        feats = np.fromfile(f'{d}/feats.f32', dtype=np.float32)
        n_tok = len(feats) // 6144
        feats = np.ascontiguousarray(feats.reshape(n_tok, 6144))
        codes = np.zeros((200, 16), dtype=np.int32)
        nf = talk_so.talker_generate(eng, feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n_tok, 200, ctypes.c_float(0.7), 50, ctypes.c_float(1.05), 42 + idx, codes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
        c = codes[:nf].copy()
        all_codes.append(c)
        print(f'  prompt[{idx}]: {n_tok} tok -> {nf} frames ({nf*0.08:.2f}s)')
p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait()
talk_so.talker_free(eng)

cal_idx = 0
with torch.no_grad():
    for i, c in enumerate(all_codes[:4]):
        h = frontend(torch.from_numpy(c[None].astype(np.int64)))
        nf = len(c)
        for s in range(0, nf - 8 + 1, 3):
            win = h[:, :, 4*s:4*(s+8)].unsqueeze(2).numpy().astype(np.float32)
            np.save(os.path.join(cal_dir, f'cal_{cal_idx:03d}.npy'), win)
            cal_idx += 1
np.savez(os.path.join(out_dir, 'eval_codes.npz'), **{f'c{i}': c for i, c in enumerate(all_codes[4:])})
print(f'Saved {cal_idx} calibration windows in {cal_dir} + 2 held-out eval utterances')
