#!/bin/sh
# Run live_bench.py on the board and speak its "SAY: " prompts out loud on this Mac.
#   ./run.sh --scenes scenes.json --repeat 2
#   ./run.sh --threads 1 --ticks 20
#   BOARD="ssh arduino@192.168.29.17" ./run.sh ...    # over WiFi instead of adb (USB)
# Afterwards: adb pull /home/arduino/laya/live_bench/results .   (or scp -r) && python3 report.py results/*/
${BOARD:-adb shell} "cd ~/laya/live_bench && ~/laya-env/bin/python -u live_bench.py $*" 2>&1 | tee -a run.log |
while IFS= read -r line; do
  printf '%s\n' "$line"
  case "$line" in
    "SAY: "*) say -r 165 "${line#SAY: }" ;;                  # a bit slower than default, clearer from across a room
    CAPTURE) afplay /System/Library/Sounds/Tink.aiff & ;;   # click each time a frame is taken
  esac
done
