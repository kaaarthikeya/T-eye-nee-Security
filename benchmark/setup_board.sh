#!/bin/sh
# Phase 0: get the UNO Q ready for the benchmark. Run from the repo root on the Mac:
#   HOST=arduino@board.local benchmark/setup_board.sh [model_bundle_dir [name]]
# Default bundle: model A's FP32 ONNX export. For model B: pass B's bundle dir and "B".
# Steps: survey (read-only) -> install ultralytics (CPU torch) into ~/laya-env -> copy code, YOLO, bundle
# -> YOLO+track speed on the camera (20 frames) -> replay the 30 board states (check 3).
set -eu
: "${HOST:?Set HOST to the board SSH address, e.g. arduino@board.local}"
HERE=$(CDPATH= cd "$(dirname "$0")" && pwd)
TRAIN="$HERE/../tracker_training"
mkdir -p "$HERE/runs"
BUNDLE=${1:-$TRAIN/compression/runs/tracker-dec02/fp32_onnx}
NAME=${2:-A}
case "$NAME" in *[!a-zA-Z0-9_.-]*|.|..) echo "Invalid model name" >&2; exit 1 ;; esac
HANDOFF=$TRAIN/tracker_handoff/tracker-dec02_handoff/tracker-dec02/handoff
PY='~/laya-env/bin/python'
run() { ssh -o ConnectTimeout=10 "$HOST" "$@"; }

echo "== survey"
run 'hostname; uname -m; ~/laya-env/bin/python --version; free -m; df -h ~ | tail -1; nproc;
     echo temp $(cat /sys/class/thermal/thermal_zone0/temp);
     v4l2-ctl --list-devices 2>/dev/null | head -8;
     ~/laya-env/bin/pip list 2>/dev/null | grep -i -E "^(torch|ultralytics|onnxruntime|laya|opencv|numpy) "' | tee "$HERE/runs/board_survey.txt"

echo "== install ultralytics (CPU-only torch first, so pip doesn't pull a CUDA build)"
run "$PY -c 'import ultralytics' 2>/dev/null && echo already installed || \
     (~/laya-env/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision && \
      ~/laya-env/bin/pip install ultralytics lap)"

echo "== copy code, YOLO, bundle ($NAME), board states"
run "mkdir -p ~/laya/live_bench ~/laya/models/$NAME"
scp -q "$HERE/run_benchmark.py" "$HERE/clipstate.py" "$HERE/scenes.json" \
    "$TRAIN/video_to_states.py" "$TRAIN/compression/runs/yolo/yolo11n.onnx" \
    "$HANDOFF/board_sample.jsonl" "$HOST:laya/live_bench/"
scp -r "$BUNDLE"/* "$HOST:laya/models/$NAME/"   # the board has no rsync
run "cd ~/laya/models/$NAME && sha256sum laya.onnx* | head -2; cat sha256.txt"

echo "== YOLO + tracker speed on the camera (20 frames, nothing saved)"
run "cd ~/laya/live_bench && $PY -u run_benchmark.py frame --out results --ticks 20 2>&1 | grep -E '^\[|Error|error' | tail -6"

echo "== check 3: replay the 30 board states on $NAME"
replay=$(run "cd ~/laya/live_bench && $PY -u run_benchmark.py replay --out results --model ~/laya/models/$NAME --name $NAME \
     --states board_sample.jsonl")
printf '%s\n' "$replay" | grep -v '^VIEW' | tail -12
id=$(printf '%s\n' "$replay" | sed -n 's|^results: results/||p')
case "$id" in
    *[!a-zA-Z0-9_.-]*) echo "Invalid replay result" >&2; exit 1 ;;
    ????????T??????Z_replay_"${NAME}"_t4) ;;
    *) echo "No completed replay for $NAME" >&2; exit 1 ;;
esac
dest="$HERE/runs/$id"
[ ! -e "$dest" ] || { echo "Already downloaded $dest" >&2; exit 1; }
scp -rq "$HOST:laya/live_bench/results/$id" "$HERE/runs/"
case "$NAME" in
    A) set -- --pc-ref "$HERE/results/pc/tracker-dec02/check2a_board_sample.jsonl" ;;
    B) set -- --pc-ref "$HERE/results/pc/B_check2_board_sample.jsonl" ;;
    *) set -- ;;
esac
python3 "$HERE/report.py" "$dest" "$@"
