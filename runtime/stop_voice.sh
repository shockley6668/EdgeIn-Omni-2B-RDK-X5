#!/bin/bash
pkill -9 -f 'python3 -u /root/edgein-omni/voice_assistant_x5.py' 2>/dev/null || true
pkill -9 arecord 2>/dev/null || true
pkill -9 llama-omni-cli 2>/dev/null || true
echo "Stopped EdgeIn-Omni voice assistant."
