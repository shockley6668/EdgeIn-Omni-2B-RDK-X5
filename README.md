# EdgeIn-Omni-2B on D-Robotics RDK X5

End-to-end multimodal (**Text + Vision BPU + Audio BPU + Streaming Speech-to-Speech**) quantization, BPU compilation, and zero-PyTorch deployment of **`EdgeInstant/EdgeIn-Omni-2B`** on **D-Robotics RDK X5** (8×Cortex-A55 + 10 TOPS Bayes-e BPU + 8GB RAM).

- **Pre-quantized Models & Binaries (Hugging Face)**: https://huggingface.co/ShockleyWong/EdgeIn-Omni-2B-RDK-X5
- **Zero PyTorch / Transformers dependency on board** (uses only `numpy`, `scipy`, `onnxruntime`, `libdnn.so`, and compiled C++ binaries)

---

## Architecture & RDK X5 Benchmarks

| Module | Quantization & Runtime | Size | Accuracy | RDK X5 Measured Speed |
| :--- | :--- | ---: | :--- | :--- |
| **Thinker-2B LLM** | `s8` mixed Q4_0/Q8_0 GGUF (`llama.cpp` + `--server` + `INIT_SYS` state snapshot + token streaming) | 1.1 GB | Mixed Q4/Q8 | `pp128`: **35.7 tok/s** · `tg32`: **7.88 tok/s** (4-thread concurrent `5.2 tok/s`) |
| **Vision ViT (24L)** | **X5 BPU** Bayes-e single-subgraph INT8/INT16 (`edgein_vit_x5_448x448.bin`) | 423 MB | COCO avg cos `0.9233` | 448×448 encode: **2.38 s** |
| **Audio Encoder (24L + Projector)** | Stem INT8 ONNX + **X5 BPU** single-subgraph (`edgein_audio_x5_104.bin` + `libbpu_audio_x5.so`) | 24 MB + 408 MB | 8 speech eval cos `0.9994` | 8.0s window pure BPU: **362–390 ms** |
| **Talker (12L + 2L RVQ)** | Per-row INT8 ARMv8.2 `asimddp` (`libtalker_x5.so` incremental streaming) | 369 MB | FP32-aligned | **RTF = 0.74** (faster than real-time) |
| **12.5Hz → 24kHz Codec** | 4-stage polyphase `Conv2d` rewrite + **X5 BPU INT16 single-subgraph** (`edgein_codec_dec_x5_T8.bin` + `libbpu_codec_x5.so`) | 52 MB (+236 MB frontend) | `corr = 0.992`, SNR `18.2 dB` | **RTF = 0.52** (10.8× faster than CPU FP16!) |

### End-to-End Speech-to-Speech Optimization (3.0s input → 24kHz speech output)

| Version | Time-to-First-Audio (TTFA) | Key Optimization |
| :--- | ---: | :--- |
| V1 Baseline | ~35.2 s | CPU FP16 Codec (18.1s) + per-turn LLM reload (12.6s) |
| V2 Resident + BPU Codec | 11.22 s | Resident Thinker `--server` + BPU INT16 Codec (10.8× faster) |
| **V3 True Streaming** | **5.13 s (6.9× faster)** | `INIT_SYS` state snapshot + token-by-token streaming + parallel Talker & BPU Codec threads + 250ms USB amp wake-up |

---

## Repository Structure

```text
├── download_models.sh              # Pull all quantized models & A55 binaries from Hugging Face
├── runtime/
│   ├── edgein_omni_x5.py           # Single-shot multimodal CLI (Text / Vision BPU / Audio BPU / S2S)
│   ├── voice_assistant_x5.py       # Real-time streaming voice assistant (ALSA mic + speaker)
│   ├── start_voice.sh              # One-click board launcher (sets performance governor)
│   ├── stop_voice.sh               # Cleanly stop voice assistant
│   └── src/
│       ├── llama_omni_cli.cpp      # llama.cpp Thinker with 4-plane M-RoPE, INIT_SYS snapshot & STREAM mode
│       ├── talker_x5.cpp           # ARMv8.2 asimddp INT8 Talker + incremental streaming C API
│       ├── bpu_audio_x5.cpp        # Direct libdnn.so C++ wrapper for 3-input BPU Audio Encoder
│       └── bpu_codec_x5.cpp        # Direct libdnn.so C++ wrapper for BPU Codec Decoder (T=8)
└── quantize/
    ├── vit2b_bpu.py                # 24L Vision ViT BPU export (SplitLayerNorm for ch-201 outlier)
    ├── audio_bpu.py                # 24L Audio Encoder + 4-way split Projector BPU module
    ├── build_audio_bpu.py          # Audio calibration & BPU export pipeline
    ├── build_codec_bpu.py          # Polyphase Conv2d rewrite of all 4 ConvTranspose1d stages for 100% BPU
    └── prep_frontend_and_cal.py    # Dynamic Codec frontend ONNX export & real-speech calibration generator
```

---

## Quick Start on RDK X5

### 1. Configure ION BPU Memory (once, requires reboot)
```bash
sudo srpi-config nonint do_config_ion_memory_x5 "512MB+1024MB+1024MB"
sudo reboot
```

### 2. Download Models & Prebuilt A55 Binaries from Hugging Face
```bash
git clone https://github.com/shockley6668/EdgeIn-Omni-2B-RDK-X5.git /root/edgein-omni-repo
cd /root/edgein-omni-repo
./download_models.sh /root/edgein-omni
cp runtime/*.py runtime/*.sh /root/edgein-omni/
chmod +x /root/edgein-omni/*.sh /root/edgein-omni/*.py
```

### 3. Run Real-Time Streaming Voice Assistant
```bash
# Default: 3.5mm mic (plughw:0,0) + USB speaker (plughw:1,0)
/root/edgein-omni/start_voice.sh
tail -f /root/edgein-omni/voice_assistant.log

# Stop
/root/edgein-omni/stop_voice.sh
```

### 4. Single-Shot Multimodal CLI
```bash
cd /root/edgein-omni
# Vision (BPU ViT + Thinker-2B)
python3 edgein_omni_x5.py --image samples/test.jpg --prompt "Describe this image."
# Audio ASR (BPU Audio + Thinker-2B)
python3 edgein_omni_x5.py --audio samples/af_heart.wav --prompt "Transcribe word for word."
# Speech-to-Speech
python3 edgein_omni_x5.py --audio samples/af_heart.wav --prompt "Answer briefly." --speak out.wav
```

---

## License
- Code in this repository: Apache-2.0
- Base model weights (`EdgeInstant/EdgeIn-Omni-2B`): CC BY-NC-SA 4.0
