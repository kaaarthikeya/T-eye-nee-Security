#!/usr/bin/env python3
"""
captions_to_csv.py
Convert lines like:
  Abuse001_x264 00:00.0 00:05.3 ##A woman with short hair ... opened it to read
into a CSV with columns: video, start_s, end_s, caption

Usage:
  python captions_to_csv.py captions.txt captions.csv
"""
import csv
import sys


def to_seconds(t):
    """'00:05.3' -> 5.3,  '01:02:03.5' -> 3723.5"""
    secs = 0.0
    for part in t.split(":"):
        secs = secs * 60 + float(part)
    return round(secs, 2)


def main():
    if len(sys.argv) != 3:
        print("Usage: python captions_to_csv.py captions.txt captions.csv")
        sys.exit(1)
    src, dst = sys.argv[1], sys.argv[2]

    written, skipped = 0, 0
    with open(src, encoding="utf-8", errors="replace") as fin, \
         open(dst, "w", newline="", encoding="utf-8") as fout:
        w = csv.writer(fout)
        w.writerow(["video", "start_s", "end_s", "caption"])
        for line in fin:
            line = line.strip()
            if not line:
                continue
            if "##" not in line:
                skipped += 1
                continue
            left, caption = line.split("##", 1)
            parts = left.split()
            try:
                video, start, end = parts[0], parts[1], parts[2]
                w.writerow([video, to_seconds(start), to_seconds(end), caption.strip()])
                written += 1
            except (IndexError, ValueError):
                skipped += 1
                print(f"Skipped (could not parse): {line[:80]}")
    print(f"Wrote {written} rows to {dst} ({skipped} lines skipped).")


if __name__ == "__main__":
    main()