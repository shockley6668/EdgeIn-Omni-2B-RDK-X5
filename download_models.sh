#!/bin/bash
set -e
DEST="${1:-/root/edgein-omni}"
BASE="https://huggingface.co/ShockleyWong/EdgeIn-Omni-2B-RDK-X5/resolve/main"

mkdir -p "$DEST/bin" "$DEST/models" "$DEST/samples"

echo "[1/3] Downloading prebuilt A55 binaries..."
for f in llama-omni-cli llama-mtmd-cli llama-cli llama-bench llama-server libtalker_x5.so libbpu_audio_x5.so libbpu_codec_x5.so; do
  curl -fL --retry 3 "$BASE/bin/$f" -o "$DEST/bin/$f"
  chmod +x "$DEST/bin/$f"
done

echo "[2/3] Downloading quantized models (GGUF + BPU .bin + ONNX)..."
for f in \
  edgein-omni-2b-thinker-x5-s8.gguf \
  edgein_audio_x5_104.bin \
  edgein_audio_stem_int8.onnx \
  edgein_audio_meta.npz \
  edgein_talker_int8.bin \
  edgein_codec_dec_x5_T8.bin \
  edgein_codec_frontend_fp32.onnx \
  edgein_vit_x5_448x448.bin \
  mmproj-edgein-vision-f16.gguf \
  chat_template.jinja; do
  curl -fL --retry 3 "$BASE/$f" -o "$DEST/models/$f"
done

echo "[3/3] Downloading sample test files..."
for f in test.jpg af_heart.wav; do
  curl -fL --retry 3 "$BASE/samples/$f" -o "$DEST/samples/$f"
done

echo "Done! All models and binaries installed in $DEST"
