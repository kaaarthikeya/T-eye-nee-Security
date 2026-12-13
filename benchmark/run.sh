#!/bin/sh
# Run on the board, speak prompts on the Mac and open the live preview (NOVIEW=1 skips the browser).
#   benchmark/run.sh frame
#   benchmark/run.sh live --model /home/arduino/laya/models/A --scenes scenes.json --repeat 2
#   benchmark/run.sh replay --model /home/arduino/laya/models/A --states board_sample.jsonl results/<live run>/ticks.jsonl
#   BOARD="ssh arduino@board.local" benchmark/run.sh ...    # over WiFi instead of adb (USB)
# Afterwards: adb pull /home/arduino/laya/live_bench/results/. benchmark/runs/
#             python3 benchmark/report.py benchmark/runs/*_live_* benchmark/runs/*_replay_*
HERE=$(CDPATH= cd "$(dirname "$0")" && pwd) || exit 1
mkdir -p "$HERE/runs" || exit 1
PORT=${PORT:-8000}
[ "$NOVIEW" = 1 ] || (sleep 1; open "http://localhost:$PORT") &   # after preview.py has bound the port
${BOARD:-adb shell} "cd ~/laya/live_bench && ~/laya-env/bin/python -u run_benchmark.py --out results $*" 2>&1 |
python3 "$HERE/preview.py" --port "$PORT" | tee -a "$HERE/runs/run.log" |
while IFS= read -r line; do
  printf '%s\n' "$line"
  case "$line" in
    "SAY: "*) say -r 165 "${line#SAY: }" ;;                  # a bit slower than default, clearer from across a room
    CAPTURE) afplay /System/Library/Sounds/Tink.aiff & ;;   # click each time a frame is taken
  esac
done
