#!/bin/sh
# Phase 0: get the UNO Q ready for the benchmark. Run from the repo root on the Mac:
#   HOST=arduino@192.168.29.17 live_bench/setup_board.sh [model_bundle_dir [name]]
# Default bundle: model A's FP32 ONNX export. For model B: pass B's bundle dir and "B".
# Steps: survey (read-only) -> install ultralytics (CPU torch) into ~/laya-env -> copy code, YOLO, bundle
# -> YOLO+track speed on the camera (20 frames) -> replay the 30 board states (check 3).
set -eu
HOST=${HOST:-arduino@192.168.29.17}
BUNDLE=${1:-state_genetation/compression/runs/tracker-dec02/fp32_onnx}
NAME=${2:-A}
HANDOFF=state_genetation/tracker_handoff/tracker-dec02_handoff/tracker-dec02/handoff
PY='~/laya-env/bin/python'
run() { ssh -o ConnectTimeout=10 "$HOST" "$@"; }

echo "== survey"
run 'hostname; uname -m; ~/laya-env/bin/python --version; free -m; df -h ~ | tail -1; nproc;
     echo hwmon:; for d in /sys/class/hwmon/hwmon*; do echo " $d $(cat $d/name 2>/dev/null): $(ls $d | grep -E "^(power|curr|in|energy)[0-9]+_input" | tr "\n" " ")"; done;
     echo power_supply: $(ls /sys/class/power_supply 2>/dev/null); echo temp $(cat /sys/class/thermal/thermal_zone0/temp);
     v4l2-ctl --list-devices 2>/dev/null | head -8;
     ~/laya-env/bin/pip list 2>/dev/null | grep -i -E "^(torch|ultralytics|onnxruntime|laya|opencv|numpy) "' | tee live_bench/board_survey.txt

echo "== install ultralytics (CPU-only torch first, so pip doesn't pull a CUDA build)"
run "$PY -c 'import ultralytics' 2>/dev/null && echo already installed || \
     (~/laya-env/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision && \
      ~/laya-env/bin/pip install ultralytics lap)"

echo "== copy code, YOLO, bundle ($NAME), board states"
run "mkdir -p ~/laya/live_bench ~/laya/models/$NAME"
scp -q live_bench/live_bench.py live_bench/clipstate.py live_bench/scenes.json \
    state_genetation/video_to_states.py state_genetation/compression/runs/yolo/yolo11n.onnx \
    "$HANDOFF/board_sample.jsonl" "$HOST:laya/live_bench/"
scp -r "$BUNDLE"/* "$HOST:laya/models/$NAME/"   # the board has no rsync
run "cd ~/laya/models/$NAME && sha256sum laya.onnx* | head -2; cat sha256.txt"

echo "== YOLO + tracker speed on the camera (20 frames, nothing saved)"
run "cd ~/laya/live_bench && $PY -u live_bench.py frame --ticks 20 2>&1 | grep -E '^\[|Error|error' | tail -6"

echo "== check 3: replay the 30 board states on $NAME (power baseline 30 s)"
run "cd ~/laya/live_bench && $PY -u live_bench.py replay --model ~/laya/models/$NAME --name $NAME \
     --states board_sample.jsonl --idle-s 30 2>&1 | grep -v '^VIEW' | tail -12"
mkdir -p live_bench/results
scp -rq "$HOST:laya/live_bench/results/*_replay_${NAME}_*" live_bench/results/
echo "done; compare with: python live_bench/report.py live_bench/results/*_replay_${NAME}_* --pc-ref <PC answers for this file>"
