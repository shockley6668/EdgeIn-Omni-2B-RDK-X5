#!/usr/bin/env python3
"""Unified EdgeIn-Omni-2B Multimodal Runner for D-Robotics RDK X5 (Zero PyTorch/Transformers dependencies).

Supports:
  1. Text -> Text (+ Speech WAV via INT8 Talker + FP16 12.5Hz Codec)
  2. Audio WAV -> BPU 24L Audio Encoder -> Thinker-2B s8 -> Text (+ Speech WAV: Full Speech-to-Speech!)
  3. Image -> BPU 24L Vision ViT -> Thinker-2B s8 -> Text (via llama-mtmd-cli & MTMD_BPU_VIT)
"""
import argparse, ctypes, math, os, subprocess, tempfile, time, wave
import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly

WINDOW = 104  # 8.0s BPU audio attention window (8 chunks * 13 tokens)


def load_wav_16k(path):
    with wave.open(path, "rb") as wf:
        sr, nch, sw, nf = wf.getframerate(), wf.getnchannels(), wf.getsampwidth(), wf.getnframes()
        raw = wf.readframes(nf)
    if sw == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw}")
    if nch > 1:
        pcm = pcm.reshape(-1, nch).mean(axis=1)
    if sr != 16000:
        g = math.gcd(sr, 16000)
        pcm = resample_poly(pcm, 16000 // g, sr // g).astype(np.float32)
    return np.ascontiguousarray(pcm, dtype=np.float32)


def save_wav_24k(path, pcm):
    pcm = np.clip(pcm, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm16.tobytes())


def running_whisper_mel(pcm, mel_filters, hann):
    """Exact replica of EdgeInstant RunningWhisper (16 kHz, n_fft=400, hop=160, 128 mel bins)."""
    n_fft, hop = 400, 160
    pad = n_fft // 2
    padded = np.pad(pcm, (pad, pad), mode="reflect")
    n_frames = 1 + (len(padded) - n_fft) // hop
    strides = (padded.strides[0] * hop, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(padded, shape=(n_frames, n_fft), strides=strides)
    spec = np.fft.rfft(frames * hann, axis=-1)
    power = (np.abs(spec[:-1]) ** 2).astype(np.float32)  # [T, 201]
    mel = (power @ mel_filters).T  # [128, T]
    log_spec = np.log10(np.maximum(mel, 1e-10))
    T = log_spec.shape[1]
    block_size = 100
    blocks = (T + block_size - 1) // block_size
    peak = np.pad(log_spec.max(axis=0), (0, blocks * block_size - T), constant_values=-1e9)
    peak = np.maximum.accumulate(peak.reshape(blocks, block_size).max(axis=-1))
    floor = np.repeat(peak, block_size)[None, :T] - 8.0
    return ((np.maximum(log_spec, floor) + 4.0) / 4.0).astype(np.float32)


def feat_out_len(n):
    leave = n % 100
    f1 = (leave - 1) // 2 + 1
    f3 = ((f1 - 1) // 2 + 1 - 1) // 2 + 1
    return f3 + (n // 100) * 13


def encode_audio_x5(wav_path, model_dir, bin_dir, threads=4):
    t0 = time.time()
    meta = np.load(os.path.join(model_dir, "edgein_audio_meta.npz"))
    pcm = load_wav_16k(wav_path)
    mel = running_whisper_mel(pcm, meta["mel_filters"], meta["hann_window"])
    T = mel.shape[1]

    # Split mel [128, T] into 100-frame chunks; full chunks run in batch through edgein_audio_stem_int8.onnx
    n_chunks = (T + 99) // 100
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    stem_sess = ort.InferenceSession(
        os.path.join(model_dir, "edgein_audio_stem_int8.onnx"), sess_options=so, providers=["CPUExecutionProvider"]
    )
    chunk_lens = [100] * (n_chunks - 1) + ([T % 100] if (T % 100) != 0 else [100])
    padded = np.zeros((n_chunks, 1, 128, 100), dtype=np.float32)
    cur = 0
    for i, cl in enumerate(chunk_lens):
        padded[i, 0, :, :cl] = mel[:, cur : cur + cl]
        cur += cl
    tok_grid = stem_sess.run(None, {"mel_chunks": padded})[0]  # [n_chunks, 13, 1024]
    valid_rows = []
    for i, cl in enumerate(chunk_lens):
        vlen = feat_out_len(cl) if cl < 100 else 13
        valid_rows.append(tok_grid[i, :vlen])
    tokens = np.concatenate(valid_rows, axis=0)  # [N_valid, 1024] permuted (main 1016, outliers 8)
    t_stem = time.time()

    bpu_bin = os.path.join(model_dir, "edgein_audio_x5_104.bin")
    bpu_so = os.path.join(bin_dir, "libbpu_audio_x5.so")
    q_onnx = os.path.join(model_dir, "edgein_audio_x5_104_quantized_model.onnx")
    use_bpu = os.path.exists(bpu_bin) and os.path.exists(bpu_so)
    if use_bpu:
        bpu_lib = ctypes.CDLL(bpu_so)
        bpu_lib.bpu_audio_load.argtypes = [ctypes.c_char_p]; bpu_lib.bpu_audio_load.restype = ctypes.c_void_p
        bpu_lib.bpu_audio_free.argtypes = [ctypes.c_void_p]
        bpu_lib.bpu_audio_infer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        bpu_lib.bpu_audio_infer.restype = ctypes.c_int
        bpu_ctx = bpu_lib.bpu_audio_load(bpu_bin.encode())
        assert bpu_ctx, f"Failed to load {bpu_bin}"
        t_bload = time.time()
    else:
        from horizon_tc_ui import HB_ONNXRuntime
        sim_m = HB_ONNXRuntime(model_file=q_onnx)
        t_bload = time.time()

    emb_parts = [meta["audio_start_vec"][None, :]]
    out_buf = np.zeros((1, 2048, 1, WINDOW), dtype=np.float32)
    try:
        for seg_i in range(0, len(tokens), WINDOW):
            seg = tokens[seg_i : seg_i + WINDOW]
            L = len(seg)
            if L < WINDOW:
                seg_pad = np.concatenate([seg, np.repeat(seg[:1], WINDOW - L, axis=0)], axis=0)
            else:
                seg_pad = seg
            seg4 = seg_pad.T.reshape(1, 1024, 1, WINDOW).astype(np.float32)
            xm = np.ascontiguousarray(seg4[:, :1016])
            xo = np.ascontiguousarray(seg4[:, 1016:])
            gate = np.zeros((1, 1, WINDOW, 1), dtype=np.float32)
            gate[:, :, :L, :] = 1.0
            if use_bpu:
                ret = bpu_lib.bpu_audio_infer(bpu_ctx, xm.ctypes.data, xo.ctypes.data, gate.ctypes.data, out_buf.ctypes.data)
                assert ret == 0, f"bpu_audio_infer failed: {ret}"
                out = out_buf
            else:
                out = sim_m.run(None, {"xm": xm, "xo": xo, "gate": gate})[0]
            if out.shape[1] != 2048:
                out = out.transpose(0, 3, 1, 2)
            emb_parts.append(out[0, :, 0, :L].T.astype(np.float32))
    finally:
        if use_bpu:
            bpu_lib.bpu_audio_free(bpu_ctx)
    emb_parts.append(meta["audio_end_vec"][None, :])
    full_emb = np.ascontiguousarray(np.concatenate(emb_parts, axis=0), dtype=np.float32)
    t_end = time.time()
    backend = "BPU" if use_bpu else "SIM"
    print(f"[audio: {len(pcm)/16000:.2f}s -> {len(tokens)} tokens | stem {(t_stem-t0)*1000:.0f} ms + {backend} load {(t_bload-t_stem)*1000:.0f} ms + infer {(t_end-t_bload)*1000:.0f} ms]")
    return full_emb


def synthesize_speech(feat_path, out_wav, bin_dir, model_dir, threads=8, temp=0.7):
    feats = np.fromfile(feat_path, dtype=np.float32)
    n_tok = len(feats) // 6144
    if n_tok == 0:
        print("[talker: 0 spoken tokens, skipping TTS]")
        return
    feats = np.ascontiguousarray(feats.reshape(n_tok, 6144))
    so_name = "libtalker_x5.so" if os.path.exists(os.path.join(bin_dir, "libtalker_x5.so")) else "libtalker_host.so"
    lib = ctypes.CDLL(os.path.join(bin_dir, so_name))
    lib.talker_load.argtypes = [ctypes.c_char_p]; lib.talker_load.restype = ctypes.c_void_p
    lib.talker_free.argtypes = [ctypes.c_void_p]
    lib.talker_generate.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
    ]
    lib.talker_generate.restype = ctypes.c_int

    t0 = time.time()
    eng = lib.talker_load(os.path.join(model_dir, "edgein_talker_int8.bin").encode())
    assert eng, "Failed to load edgein_talker_int8.bin"
    t_load = time.time()
    max_frames = min(600, max(40, n_tok * 10))
    codes = np.zeros((max_frames, 16), dtype=np.int32)
    nf = lib.talker_generate(
        eng, feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n_tok, max_frames,
        ctypes.c_float(temp), 50, ctypes.c_float(1.05), 42,
        codes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    lib.talker_free(eng)
    t_talk = time.time()
    if nf <= 0:
        print("[talker: produced 0 frames]")
        return
    codes64 = codes[:nf][None, :, :].astype(np.int64)
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    codec_sess = ort.InferenceSession(
        os.path.join(model_dir, "edgein_codec_fp16.onnx"), sess_options=so, providers=["CPUExecutionProvider"]
    )
    t_cload = time.time()
    pcm = codec_sess.run(None, {"codes": codes64})[0][0]
    t_codec = time.time()
    save_wav_24k(out_wav, pcm)
    dur = len(pcm) / 24000.0
    print(f"[speech: {nf} frames ({dur:.2f}s @ 24kHz) -> {out_wav} | talker {(t_talk-t_load)*1000:.0f} ms + codec {(t_codec-t_cload)*1000:.0f} ms | RTF={(t_talk-t_load+t_codec-t_cload)/max(dur,1e-3):.2f}]")


def main():
    ap = argparse.ArgumentParser(description="EdgeIn-Omni-2B RDK X5 Multimodal Runner")
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--prompt", default="Listen to the user's speech and answer.")
    ap.add_argument("--audio", help="Input WAV audio file")
    ap.add_argument("--image", help="Input JPG/PNG image file (uses llama-mtmd-cli + BPU ViT)")
    ap.add_argument("--speak", help="Output 24 kHz WAV speech path")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--voice-temp", type=float, default=0.7)
    args = ap.parse_args()

    bin_dir = os.path.join(args.root, "bin")
    model_dir = os.path.join(args.root, "models")
    gguf = os.path.join(model_dir, "edgein-omni-2b-thinker-x5-s8.gguf")

    if args.image:
        env = os.environ.copy()
        vit_bin = os.path.join(model_dir, "edgein_vit_x5_448x448.bin")
        if os.path.exists(vit_bin) and env.get("CPU_VISION") != "1":
            env["MTMD_BPU_VIT"] = vit_bin
        cmd = [
            os.path.join(bin_dir, "llama-mtmd-cli"),
            "-m", gguf,
            "--mmproj", os.path.join(model_dir, "mmproj-edgein-vision-f16.gguf"),
            "-t", str(args.threads), "-c", "4096", "--no-warmup",
            "--jinja", "--temp", str(args.temp), "-n", str(args.max_tokens),
            "--image", args.image, "-p", args.prompt,
        ]
        subprocess.run(cmd, env=env, check=True)
        return

    sys_prompt = (
        "You are EdgeInstant (边缘瞬智), a helpful voice assistant. "
        "Respond concisely in two or three natural spoken sentences without markdown or emoji."
        if args.speak else "You are a helpful multimodal assistant."
    )

    with tempfile.TemporaryDirectory() as tmp:
        cli_bin = os.path.join(bin_dir, "llama-omni-cli")
        if not os.path.exists(cli_bin):
            cli_bin = os.path.join(bin_dir, "llama-omni-cli-host")
        feat_path = os.path.join(tmp, "feats.f32") if args.speak else ""

        if args.audio:
            emb = encode_audio_x5(args.audio, model_dir, bin_dir, threads=min(4, args.threads))
            emb_path = os.path.join(tmp, "audio_emb.f32")
            emb.tofile(emb_path)
            pre = f"<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n"
            ptxt = f"\n{args.prompt}" if args.prompt else ""
            post = f"{ptxt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            cmd = [cli_bin, "-m", gguf, "-t", str(args.threads), "-n", str(args.max_tokens),
                   "--temp", str(args.temp), "--pre", pre, "--embd", emb_path, "--post", post]
        else:
            pre = (
                f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
                f"<|im_start|>user\n{args.prompt}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            cmd = [cli_bin, "-m", gguf, "-t", str(args.threads), "-n", str(args.max_tokens),
                   "--temp", str(args.temp), "--pre", pre]
        if feat_path:
            cmd += ["--feat-out", feat_path]
        subprocess.run(cmd, check=True)
        if feat_path and os.path.exists(feat_path):
            synthesize_speech(feat_path, args.speak, bin_dir, model_dir, threads=args.threads, temp=args.voice_temp)


if __name__ == "__main__":
    main()
