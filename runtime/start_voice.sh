#!/bin/bash
pkill -9 -x llama-omni-cli 2>/dev/null || true
pkill -9 -x arecord 2>/dev/null || true
pkill -9 -f 'voice_assistant_x5.py' 2>/dev/null || true
sleep 0.3
for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
  echo performance > "$g" 2>/dev/null || true
done
export EDGEIN_MIC_DEV=${EDGEIN_MIC_DEV:-plughw:0,0}
export EDGEIN_SPK_DEV=${EDGEIN_SPK_DEV:-plughw:1,0}
export OMP_NUM_THREADS=4
setsid python3 -u /root/edgein-omni/voice_assistant_x5.py </dev/null >/root/edgein-omni/voice_assistant.log 2>&1 &
echo "Started EdgeIn-Omni STREAMING voice assistant (mic=$EDGEIN_MIC_DEV, spk=$EDGEIN_SPK_DEV)."
echo "Logs: tail -f /root/edgein-omni/voice_assistant.log"
