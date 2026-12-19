import os, glob, json, wave, numpy as np, torch, onnx
from audio_bpu import AudioEncoderBPU, AudioStemCPU, WINDOW
from safetensors.torch import save_file
from transformers import WhisperFeatureExtractor

hf = "/home/dji/edgein-omni-x5/hf"
out_dir = "/home/dji/edgein-omni-x5/audio"
cfg = json.load(open(f"{hf}/config.json"))
m = AudioEncoderBPU(cfg["audio_config"], cfg["projector_config"]).load(hf).eval()
stem = AudioStemCPU(hf).eval()

# 1. Save compact stem weights (FP16, ~22.5 MB) for board CPU preprocessing
stem_tensors = {
    "conv2d1.weight": stem.conv2d1.weight.detach().half(),
    "conv2d1.bias": stem.conv2d1.bias.detach().half(),
    "conv2d2.weight": stem.conv2d2.weight.detach().half(),
    "conv2d2.bias": stem.conv2d2.bias.detach().half(),
    "conv2d3.weight": stem.conv2d3.weight.detach().half(),
    "conv2d3.bias": stem.conv2d3.bias.detach().half(),
    "conv_out.weight": stem.conv_out.weight.detach().half(),
    "pos_perm": stem.pos_perm.detach().half(),
}
save_file(stem_tensors, f"{out_dir}/edgein_audio_stem_fp16.safetensors")
print("Saved stem:", os.path.getsize(f"{out_dir}/edgein_audio_stem_fp16.safetensors") / 1e6, "MB")

# 2. Build calibration & eval windows from real speech wavs across varied durations (0.48s .. 8.0s)
fe = WhisperFeatureExtractor.from_pretrained(hf)
wavs = sorted(glob.glob("/home/dji/qwen35-x5/tts/*.wav"))
all_pcms = []
for w in wavs:
    with wave.open(w, "rb") as wf:
        sr, nch = wf.getframerate(), wf.getnchannels()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        if nch > 1: pcm = pcm.reshape(-1, nch).mean(1)
    if sr != 16000:
        idx = np.linspace(0, len(pcm) - 1, int(len(pcm) * 16000 / sr))
        pcm = np.interp(idx, np.arange(len(pcm)), pcm).astype(np.float32)
    all_pcms.append(pcm)

big_pcm = np.concatenate(all_pcms)
rng = np.random.RandomState(42)
durs = [0.48, 0.96, 1.5, 2.2, 3.0, 4.0, 5.2, 6.5, 8.0]
samples = []
for idx_s in range(28):
    dur = durs[idx_s % len(durs)]
    ns = int(dur * 16000)
    st = rng.randint(0, max(1, len(big_pcm) - ns))
    clip = big_pcm[st : st + ns] * rng.uniform(0.4, 1.1)
    mel = fe(clip, sampling_rate=16000, padding="do_not_pad", return_tensors="pt")["input_features"][0]
    xm, xo, gate, L = stem.extract_windows(mel)[0]
    with torch.no_grad():
        ref = m(xm, xo, gate).numpy()
    samples.append((xm.numpy(), xo.numpy(), gate.numpy(), ref, L))

cal_samples, eval_samples = samples[:20], samples[20:]
for sub in ("xm", "xo", "gate"):
    os.makedirs(f"{out_dir}/calib/{sub}", exist_ok=True)
os.makedirs(f"{out_dir}/eval", exist_ok=True)

for i, (xm, xo, gate, ref, L) in enumerate(cal_samples):
    xm.astype(np.float32).tofile(f"{out_dir}/calib/xm/{i:03d}.bin")
    xo.astype(np.float32).tofile(f"{out_dir}/calib/xo/{i:03d}.bin")
    gate.astype(np.float32).tofile(f"{out_dir}/calib/gate/{i:03d}.bin")

for i, (xm, xo, gate, ref, L) in enumerate(eval_samples):
    np.savez(f"{out_dir}/eval/{i:03d}.npz", xm=xm, xo=xo, gate=gate, ref=ref, L=L)
print(f"Prepared {len(cal_samples)} calib and {len(eval_samples)} eval windows")

# 3. Export ONNX opset 11
onnx_path = f"{out_dir}/edgein_audio_x5_104.onnx"
xm0, xo0, g0 = [torch.from_numpy(x) for x in cal_samples[0][:3]]
torch.onnx.export(
    m, (xm0, xo0, g0), onnx_path, opset_version=11,
    input_names=["xm", "xo", "gate"], output_names=["audio_embeds"],
    do_constant_folding=True, dynamo=False,
)
print("Exported ONNX:", os.path.getsize(onnx_path) / 1e6, "MB")

# 4. Write hb_mapper config.yaml (int16 ops + int8 MatMul inputs)
g = onnx.load(onnx_path, load_external_data=False).graph
I16 = {"Conv", "Add", "Sub", "Mul", "Div", "ReduceMean", "Sqrt", "Erf", "MatMul", "Softmax", "Concat", "Slice",
       "Transpose", "Reshape", "Exp", "Relu", "Clip", "ReduceMax", "ReduceSum", "Reciprocal"}
info = {}
for n in g.node:
    if n.op_type in I16:
        info[n.name] = {"ON": "BPU", "InputType": "int16", "OutputType": "int16"}
feeds = {}
for n in g.node:
    for inp in n.input:
        feeds.setdefault(inp, []).append(n.op_type)
for n in g.node:
    if n.name in info and n.op_type != "MatMul" and all(t == "MatMul" for t in feeds.get(n.output[0], ["-"])):
        info[n.name]["OutputType"] = "int8"
        if n.op_type in ("Transpose", "Reshape"):
            info[n.name]["InputType"] = "int8"

work_dir = f"{out_dir}/bpu_out"
os.makedirs(work_dir, exist_ok=True)
yaml = f"""model_parameters:
  onnx_model: '{onnx_path}'
  march: 'bayes-e'
  layer_out_dump: False
  working_dir: '{work_dir}'
  output_model_file_prefix: 'edgein_audio_x5_104'
  node_info: {json.dumps(info)}
input_parameters:
  input_name: 'xm; xo; gate'
  input_type_rt: 'featuremap; featuremap; featuremap'
  input_layout_rt: 'NCHW; NCHW; NCHW'
  input_type_train: 'featuremap; featuremap; featuremap'
  input_layout_train: 'NCHW; NCHW; NCHW'
  input_shape: '1x1016x1x104; 1x8x1x104; 1x1x104x1'
  norm_type: 'no_preprocess; no_preprocess; no_preprocess'
calibration_parameters:
  cal_data_dir: '{out_dir}/calib/xm; {out_dir}/calib/xo; {out_dir}/calib/gate'
  cal_data_type: 'float32; float32; float32'
  calibration_type: 'max'
  max_percentile: 1.0
  per_channel: False
compiler_parameters:
  compile_mode: 'latency'
  debug: False
  optimize_level: 'O2'
  jobs: 32
"""
open(f"{work_dir}/config.yaml", "w").write(yaml)
print("Wrote config.yaml with", len(info), "node overrides")
