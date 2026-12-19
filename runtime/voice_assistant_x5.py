#!/usr/bin/env python3
"""True End-to-End Streaming Voice Assistant for EdgeIn-Omni-2B on D-Robotics RDK X5.

Features:
  - System Prompt state snapshot (INIT_SYS) -> skips 65% of per-turn prefill!
  - Token-by-token streaming from Thinker -> incremental INT8 Talker -> chunked BPU Codec -> live aplay raw pipe!
  - 250ms silent wake-up lead-in to prevent Jieli USB speaker from eating the first word.
"""
import collections, ctypes, os, queue, signal, subprocess, sys, tempfile, threading, time
import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edgein_omni_x5 import WINDOW, feat_out_len, running_whisper_mel, save_wav_24k

MIC_DEV = os.environ.get("EDGEIN_MIC_DEV", "plughw:0,0")
SPK_DEV = os.environ.get("EDGEIN_SPK_DEV", "plughw:1,0")
ROOT = os.path.dirname(os.path.abspath(__file__))
BIN_DIR = os.path.join(ROOT, "bin")
MODEL_DIR = os.path.join(ROOT, "models")
GGUF = os.path.join(MODEL_DIR, "edgein-omni-2b-thinker-x5-s8.gguf")
CLI_BIN = os.path.join(BIN_DIR, "llama-omni-cli")

SAMPLE_RATE = 16000
CHUNK_MS = 100
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_MS // 1000
CHUNK_BYTES = CHUNK_SAMPLES * 2

CODEC_T = 8
CODEC_OV = 3   # 56.8 dB seamless stitching, 5 fresh frames (0.40s) per BPU call
FE_CTX = 8     # compact causal context for codec frontend (2.5x faster per chunk)
PREBUF_FRAMES = 16  # 1.28s jitter buffer before starting playback -> zero underrun stutter!

SYS_PROMPT = (
    "You are EdgeInstant, a voice assistant on RDK X5. "
    "Reply in the user's language (Chinese or English) in one short spoken sentence."
)


def play_tone(freqs, dur=0.10, vol=0.22):
    sr = 24000
    # 220ms silent lead-in wakes up Jieli USB speaker amp so chime isn't clipped
    lead = np.zeros(int(sr * 0.22), dtype=np.float32)
    parts = [lead]
    for f in freqs:
        t = np.arange(int(sr * dur), dtype=np.float32) / sr
        env = np.minimum(1.0, np.minimum(t / 0.015, (dur - t) / 0.02))
        parts.append((np.sin(2 * np.pi * f * t) * env * vol).astype(np.float32))
    pcm = np.concatenate(parts)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        p = tf.name
    try:
        save_wav_24k(p, pcm)
        subprocess.run(["aplay", "-q", "-D", SPK_DEV, p], check=False)
    finally:
        if os.path.exists(p):
            os.remove(p)


class StreamingEdgeInOmni:
    def __init__(self, thinker_threads=5, audio_threads=4):
        t0 = time.time()
        print("[init] Loading audio metadata & stem INT8 ONNX...", flush=True)
        self.meta = np.load(os.path.join(MODEL_DIR, "edgein_audio_meta.npz"))
        so_stem = ort.SessionOptions()
        so_stem.intra_op_num_threads = 6
        so_stem.log_severity_level = 3
        self.stem_sess = ort.InferenceSession(
            os.path.join(MODEL_DIR, "edgein_audio_stem_int8.onnx"),
            sess_options=so_stem, providers=["CPUExecutionProvider"]
        )

        print("[init] Loading BPU 24L Audio Encoder (~10.4s)...", flush=True)
        self.bpu_lib = ctypes.CDLL(os.path.join(BIN_DIR, "libbpu_audio_x5.so"))
        self.bpu_lib.bpu_audio_load.argtypes = [ctypes.c_char_p]
        self.bpu_lib.bpu_audio_load.restype = ctypes.c_void_p
        self.bpu_lib.bpu_audio_free.argtypes = [ctypes.c_void_p]
        self.bpu_lib.bpu_audio_infer.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        ]
        self.bpu_lib.bpu_audio_infer.restype = ctypes.c_int
        self.bpu_ctx = self.bpu_lib.bpu_audio_load(
            os.path.join(MODEL_DIR, "edgein_audio_x5_104.bin").encode()
        )
        assert self.bpu_ctx, "Failed to load edgein_audio_x5_104.bin"
        self.bpu_out = np.zeros((1, 2048, 1, WINDOW), dtype=np.float32)

        print("[init] Starting Resident Thinker-2B server + System Prompt snapshot...", flush=True)
        self.thinker_proc = subprocess.Popen(
            [CLI_BIN, "-m", GGUF, "-t", str(thinker_threads), "-c", "512", "--server"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        ready_line = self.thinker_proc.stdout.readline().strip()
        assert ready_line == "READY", f"Thinker server failed to start: {ready_line!r}"
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as sf:
            sf.write(f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n<|im_start|>user\n")
            sys_path = sf.name
        try:
            self.thinker_proc.stdin.write(f"INIT_SYS {sys_path}\n")
            self.thinker_proc.stdin.flush()
            sys_resp = self.thinker_proc.stdout.readline().strip()
            print(f"[init] System Prompt cached: {sys_resp}", flush=True)
        finally:
            if os.path.exists(sys_path):
                os.remove(sys_path)

        print("[init] Loading Streaming INT8 Talker...", flush=True)
        self.talk_lib = ctypes.CDLL(os.path.join(BIN_DIR, "libtalker_x5.so"))
        self.talk_lib.talker_load.argtypes = [ctypes.c_char_p]
        self.talk_lib.talker_load.restype = ctypes.c_void_p
        self.talk_lib.talker_free.argtypes = [ctypes.c_void_p]
        self.talk_lib.talker_stream_begin.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_int
        ]
        self.talk_lib.talker_stream_begin.restype = ctypes.c_void_p
        self.talk_lib.talker_stream_push.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        self.talk_lib.talker_stream_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int32)]
        self.talk_lib.talker_stream_step.restype = ctypes.c_int
        self.talk_lib.talker_stream_free.argtypes = [ctypes.c_void_p]
        self.talk_eng = self.talk_lib.talker_load(
            os.path.join(MODEL_DIR, "edgein_talker_int8.bin").encode()
        )
        assert self.talk_eng, "Failed to load edgein_talker_int8.bin"

        print("[init] Loading BPU Codec Decoder (INT16) + Frontend...", flush=True)
        so_c = ort.SessionOptions()
        so_c.intra_op_num_threads = audio_threads
        so_c.log_severity_level = 3
        self.fe_sess = ort.InferenceSession(
            os.path.join(MODEL_DIR, "edgein_codec_frontend_fp32.onnx"),
            sess_options=so_c, providers=["CPUExecutionProvider"]
        )
        self.bpu_codec_lib = ctypes.CDLL(os.path.join(BIN_DIR, "libbpu_codec_x5.so"))
        self.bpu_codec_lib.bpu_codec_load.argtypes = [ctypes.c_char_p]
        self.bpu_codec_lib.bpu_codec_load.restype = ctypes.c_void_p
        self.bpu_codec_lib.bpu_codec_free.argtypes = [ctypes.c_void_p]
        self.bpu_codec_lib.bpu_codec_infer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        self.bpu_codec_lib.bpu_codec_infer.restype = ctypes.c_int
        self.bpu_codec_ctx = self.bpu_codec_lib.bpu_codec_load(
            os.path.join(MODEL_DIR, "edgein_codec_dec_x5_T8.bin").encode()
        )
        assert self.bpu_codec_ctx, "Failed to load edgein_codec_dec_x5_T8.bin"
        self.bpu_pcm_buf = np.zeros((1, 1, 1, CODEC_T * 1920), dtype=np.float32)
        print(f"[init] All streaming models loaded in {time.time() - t0:.1f}s!", flush=True)

    def close(self):
        if getattr(self, "thinker_proc", None):
            try:
                self.thinker_proc.stdin.write("QUIT\n")
                self.thinker_proc.stdin.flush()
                self.thinker_proc.wait(timeout=2)
            except Exception:
                self.thinker_proc.kill()
            self.thinker_proc = None
        if getattr(self, "bpu_ctx", None):
            self.bpu_lib.bpu_audio_free(self.bpu_ctx)
            self.bpu_ctx = None
        if getattr(self, "bpu_codec_ctx", None):
            self.bpu_codec_lib.bpu_codec_free(self.bpu_codec_ctx)
            self.bpu_codec_ctx = None
        if getattr(self, "talk_eng", None):
            self.talk_lib.talker_free(self.talk_eng)
            self.talk_eng = None

    def encode_pcm(self, pcm_f32):
        t0 = time.time()
        mel = running_whisper_mel(pcm_f32, self.meta["mel_filters"], self.meta["hann_window"])
        T = mel.shape[1]
        n_chunks = (T + 99) // 100
        chunk_lens = [100] * (n_chunks - 1) + ([T % 100] if (T % 100) != 0 else [100])
        padded = np.zeros((n_chunks, 1, 128, 100), dtype=np.float32)
        cur = 0
        for i, cl in enumerate(chunk_lens):
            padded[i, 0, :, :cl] = mel[:, cur : cur + cl]
            cur += cl
        tok_grid = self.stem_sess.run(None, {"mel_chunks": padded})[0]
        valid_rows = [tok_grid[i, :(feat_out_len(cl) if cl < 100 else 13)] for i, cl in enumerate(chunk_lens)]
        tokens = np.concatenate(valid_rows, axis=0)
        t_stem = time.time()

        emb_parts = [self.meta["audio_start_vec"][None, :]]
        for seg_i in range(0, len(tokens), WINDOW):
            seg = tokens[seg_i : seg_i + WINDOW]
            L = len(seg)
            seg_pad = np.concatenate([seg, np.repeat(seg[:1], WINDOW - L, axis=0)], axis=0) if L < WINDOW else seg
            seg4 = seg_pad.T.reshape(1, 1024, 1, WINDOW).astype(np.float32)
            xm = np.ascontiguousarray(seg4[:, :1016])
            xo = np.ascontiguousarray(seg4[:, 1016:])
            gate = np.zeros((1, 1, WINDOW, 1), dtype=np.float32)
            gate[:, :, :L, :] = 1.0
            ret = self.bpu_lib.bpu_audio_infer(
                self.bpu_ctx, xm.ctypes.data, xo.ctypes.data, gate.ctypes.data, self.bpu_out.ctypes.data
            )
            assert ret == 0, f"bpu_audio_infer failed: {ret}"
            emb_parts.append(self.bpu_out[0, :, 0, :L].T.astype(np.float32))
        emb_parts.append(self.meta["audio_end_vec"][None, :])
        full_emb = np.ascontiguousarray(np.concatenate(emb_parts, axis=0), dtype=np.float32)
        t_bpu = time.time()
        print(f"[audio] {len(pcm_f32)/SAMPLE_RATE:.2f}s -> {len(tokens)} tok | stem {(t_stem-t0)*1000:.0f}ms + BPU {(t_bpu-t_stem)*1000:.0f}ms", flush=True)
        return full_emb

    def _decode_chunk(self, codes_list, start_f, end_f):
        """Decode frames [start_f : end_f) using causal frontend context + T=8 BPU Codec."""
        s = max(0, end_f - CODEC_T) if (end_f - start_f) < CODEC_T else start_f
        fe_s = max(0, s - FE_CTX)
        sub_codes = np.asarray(codes_list[fe_s:end_f], dtype=np.int64)[None, :, :]
        h = self.fe_sess.run(None, {"codes": sub_codes})[0]  # [1, 1024, 4*(end_f - fe_s)]
        rel_s = s - fe_s
        avail = end_f - s
        if avail < CODEC_T:
            seg = np.zeros((1, 1024, 1, 4 * CODEC_T), dtype=np.float32)
            seg[:, :, 0, : 4 * avail] = h[:, :, 4 * rel_s : 4 * (rel_s + avail)]
        else:
            seg = np.ascontiguousarray(h[:, :, 4 * rel_s : 4 * (rel_s + CODEC_T)][:, :, None, :], dtype=np.float32)
        ret = self.bpu_codec_lib.bpu_codec_infer(self.bpu_codec_ctx, seg.ctypes.data, self.bpu_pcm_buf.ctypes.data)
        assert ret == 0, f"bpu_codec_infer failed: {ret}"
        y = self.bpu_pcm_buf.reshape(-1)
        take_s = (start_f - s) * 1920
        take_e = (end_f - s) * 1920
        pcm = np.clip(y[take_s:take_e], -1.0, 1.0)
        return (pcm * 32767.0).astype(np.int16).tobytes()

    def think_and_speak(self, pcm_f32):
        t_all = time.time()
        emb = self.encode_pcm(pcm_f32)
        with tempfile.TemporaryDirectory() as tmp:
            emb.tofile(os.path.join(tmp, "embd.f32"))
            open(os.path.join(tmp, "use_sys"), "w").write("1")
            open(os.path.join(tmp, "post.txt"), "w").write(
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            open(os.path.join(tmp, "params.txt"), "w").write("36 0.2\n")
            feat_path = os.path.join(tmp, "feats.f32")

            # Launch Thinker streaming
            self.thinker_proc.stdin.write(f"STREAM {tmp}\n")
            self.thinker_proc.stdin.flush()

            # Pre-open raw aplay pipe lazily once jitter buffer is full so USB amp wakes cleanly right before speech
            aplay = None
            pcm_buf = bytearray()

            def start_playback():
                nonlocal aplay, first_audio_logged
                if aplay is None:
                    aplay = subprocess.Popen(
                        ["aplay", "-q", "-D", SPK_DEV, "-f", "S16_LE", "-r", "24000", "-c", "1", "-t", "raw"],
                        stdin=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    )
                    # 250ms silent wake-up lead-in so Jieli USB speaker amp never clips the first syllable
                    aplay.stdin.write(np.zeros(int(24000 * 0.25), dtype=np.int16).tobytes())
                if pcm_buf:
                    if not first_audio_logged:
                        print(f"[TTFA] First audio playing in {time.time() - t_all:.2f}s (prebuf {len(pcm_buf)/48000:.2f}s)!", flush=True)
                        first_audio_logged = True
                    aplay.stdin.write(pcm_buf)
                    aplay.stdin.flush()
                    pcm_buf.clear()

            feat_q = queue.Queue()
            done_info = {"line": ""}

            def reader_thread():
                rows_read = 0
                while True:
                    ln = self.thinker_proc.stdout.readline()
                    if not ln:
                        break
                    ln = ln.strip()
                    if ln.startswith("TOK "):
                        n_avail = int(ln.split()[1])
                        if n_avail > rows_read and os.path.exists(feat_path):
                            with open(feat_path, "rb") as fp:
                                fp.seek(rows_read * 6144 * 4)
                                raw = fp.read((n_avail - rows_read) * 6144 * 4)
                            arr = np.frombuffer(raw, dtype=np.float32).reshape(-1, 6144)
                            for r in arr:
                                feat_q.put(np.ascontiguousarray(r))
                            rows_read += len(arr)
                    elif ln.startswith("DONE "):
                        done_info["line"] = ln
                        break
                feat_q.put(None)

            rt = threading.Thread(target=reader_thread, daemon=True)
            rt.start()

            tstream = self.talk_lib.talker_stream_begin(
                self.talk_eng, 180, ctypes.c_float(0.7), 50, ctypes.c_float(1.05),
                int(time.time()) & 0x7FFFFFFF,
            )
            codec_q = queue.Queue()
            codes_list = []
            emitted_frames = 0
            text_done = False
            first_audio_logged = False
            code_buf = np.zeros(16, dtype=np.int32)

            def codec_worker():
                nonlocal aplay, first_audio_logged
                decoded_frames = 0
                try:
                    while True:
                        task = codec_q.get()
                        if task is None:
                            break
                        snap_codes, sf, ef = task
                        pcm_buf.extend(self._decode_chunk(snap_codes, sf, ef))
                        decoded_frames = ef
                        if aplay is not None or decoded_frames >= PREBUF_FRAMES:
                            start_playback()
                    if pcm_buf or aplay is not None:
                        start_playback()
                        # 150ms trailing silence so USB speaker doesn't clip the last syllable
                        aplay.stdin.write(np.zeros(int(24000 * 0.15), dtype=np.int16).tobytes())
                        aplay.stdin.flush()
                finally:
                    if aplay is not None:
                        aplay.stdin.close()
                        aplay.wait()

            ct = threading.Thread(target=codec_worker, daemon=True)
            ct.start()

            try:
                while True:
                    # Drain all immediately available Thinker token features
                    while not text_done:
                        try:
                            item = feat_q.get_nowait()
                        except queue.Empty:
                            break
                        if item is None:
                            text_done = True
                        else:
                            self.talk_lib.talker_stream_push(
                                tstream, item.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                            )

                    rc = self.talk_lib.talker_stream_step(
                        tstream, 1 if text_done else 0, code_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                    )
                    if rc == -1:
                        item = feat_q.get()
                        if item is None:
                            text_done = True
                        else:
                            self.talk_lib.talker_stream_push(
                                tstream, item.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                            )
                        continue
                    elif rc == 1:
                        codes_list.append(code_buf.copy())
                        nf = len(codes_list)
                        need = CODEC_T if emitted_frames == 0 else (emitted_frames + (CODEC_T - CODEC_OV))
                        if nf >= need:
                            codec_q.put((list(codes_list), emitted_frames, nf))
                            emitted_frames = nf
                    else:
                        break

                nf = len(codes_list)
                if nf > emitted_frames:
                    codec_q.put((list(codes_list), emitted_frames, nf))
                    emitted_frames = nf
            finally:
                self.talk_lib.talker_stream_free(tstream)
                codec_q.put(None)
                rt.join(timeout=5)
                ct.join(timeout=60)

            reply = open(os.path.join(tmp, "reply.txt")).read().strip() if os.path.exists(os.path.join(tmp, "reply.txt")) else ""
            print(f"[done] total={time.time()-t_all:.2f}s | {len(codes_list)}f ({len(codes_list)*0.08:.2f}s) | {done_info['line']} | {reply}", flush=True)


def record_utterance(base_thresh):
    proc = subprocess.Popen(
        ["arecord", "-q", "-D", MIC_DEV, "-f", "S16_LE", "-r", str(SAMPLE_RATE), "-c", "1", "-t", "raw"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    pre_buf = collections.deque(maxlen=4)
    frames = []
    speaking = False
    speech_hits = 0
    silence_chunks = 0
    end_thresh = max(120.0, base_thresh * 0.55)
    try:
        for _ in range(3):
            proc.stdout.read(CHUNK_BYTES)
        while True:
            raw = proc.stdout.read(CHUNK_BYTES)
            if not raw or len(raw) < CHUNK_BYTES:
                break
            samples = np.frombuffer(raw, dtype=np.int16)
            rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))
            if not speaking:
                pre_buf.append(samples)
                if rms >= base_thresh:
                    speech_hits += 1
                    if speech_hits >= 2:
                        speaking = True
                        frames.extend(pre_buf)
                        silence_chunks = 0
                        print(f"[vad] Speech detected (rms={rms:.0f} >= {base_thresh:.0f}), listening...", flush=True)
                else:
                    speech_hits = 0
            else:
                frames.append(samples)
                if rms < end_thresh:
                    silence_chunks += 1
                else:
                    silence_chunks = 0
                if silence_chunks >= 6 or len(frames) >= 75:  # 0.6s end-of-speech!
                    break
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=1)
        except Exception:
            proc.kill()
    if len(frames) < 6:
        return None
    pcm = np.concatenate(frames).astype(np.float32) / 32768.0
    peak = float(np.max(np.abs(pcm)))
    if 0.01 < peak < 0.35:
        pcm = np.clip(pcm * (0.65 / peak), -1.0, 1.0)
    return pcm


def calibrate_noise():
    proc = subprocess.Popen(
        ["arecord", "-q", "-D", MIC_DEV, "-f", "S16_LE", "-r", str(SAMPLE_RATE), "-c", "1", "-t", "raw"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    vals = []
    try:
        for _ in range(3):
            proc.stdout.read(CHUNK_BYTES)
        for _ in range(8):
            raw = proc.stdout.read(CHUNK_BYTES)
            if raw and len(raw) == CHUNK_BYTES:
                s = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
                vals.append(float(np.sqrt(np.mean(s ** 2))))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=1)
        except Exception:
            proc.kill()
    noise = float(np.median(vals)) if vals else 80.0
    thresh = min(2000.0, max(220.0, noise * 3.0))
    print(f"[vad] Ambient noise RMS={noise:.0f}, speech trigger threshold={thresh:.0f}", flush=True)
    return thresh


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    engine = StreamingEdgeInOmni(thinker_threads=4, audio_threads=4)

    def handle_sig(sig, frame):
        print("\n[exit] Shutting down EdgeIn-Omni streaming assistant...", flush=True)
        engine.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    thresh = calibrate_noise()
    play_tone([587.33, 880.0], dur=0.10, vol=0.22)
    print(f"[READY] EdgeIn-Omni-2B STREAMING assistant listening (mic={MIC_DEV}, spk={SPK_DEV})!", flush=True)

    while True:
        pcm = record_utterance(thresh)
        if pcm is None:
            continue
        play_tone([660.0], dur=0.06, vol=0.15)
        try:
            engine.think_and_speak(pcm)
        except Exception as e:
            print(f"[error] {e}", flush=True)
        time.sleep(0.30)


if __name__ == "__main__":
    main()
