#!/bin/sh
# Run live_bench.py on the board, speak its "SAY: " prompts out loud on this Mac, and show a live
# preview in the browser (view.py; PORT=8000 by default, NOVIEW=1 to not open the browser).
#   ./run.sh frame
#   ./run.sh live --model /home/arduino/laya/models/A --scenes scenes.json --repeat 2
#   ./run.sh replay --model /home/arduino/laya/models/A --states board_sample.jsonl results/<live run>/ticks.jsonl
#   BOARD="ssh arduino@192.168.29.17" ./run.sh ...    # over WiFi instead of adb (USB)
# Afterwards: adb pull /home/arduino/laya/live_bench/results .   (or scp -r) && python3 report.py results/*/
PORT=${PORT:-8000}
[ "$NOVIEW" = 1 ] || (sleep 1; open "http://localhost:$PORT") &   # after view.py has bound the port
${BOARD:-adb shell} "cd ~/laya/live_bench && ~/laya-env/bin/python -u live_bench.py $*" 2>&1 |
python3 "$(dirname "$0")/view.py" --port "$PORT" | tee -a run.log |  # view.py eats VIEW lines (~100 KB each), echoes the rest
while IFS= read -r line; do
  printf '%s\n' "$line"
  case "$line" in
    "SAY: "*) say -r 165 "${line#SAY: }" ;;                  # a bit slower than default, clearer from across a room
    CAPTURE) afplay /System/Library/Sounds/Tink.aiff & ;;   # click each time a frame is taken
  esac
done
