#!/usr/bin/env python3
"""Create a first-pass Laya label CSV from UCF event categories.

The binary targets use the project's current definitions. Labels are inferred
from the source event class because many generated state strings omit the event.
Inspect representative source videos before treating this as verified ground truth.
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

EMERGENCY_TRUE = {
    "abuse", "assault", "arson", "explosion", "fighting",
    "roadaccidents", "robbery", "shooting",
}
EMERGENCY_FALSE = {
    "arrest", "burglary", "shoplifting", "stealing", "vandalism",
}
ALL_EVENT_LABELS = EMERGENCY_TRUE | EMERGENCY_FALSE


def targets(source_label: str) -> tuple[str, str, str]:
    label = source_label.strip().casefold()
    if label == "normal":
        return "false", "true", "false"
    if label in EMERGENCY_TRUE:
        emergency = "true"
    elif label in EMERGENCY_FALSE:
        emergency = "false"
    else:
        raise ValueError(f"No agreed draft mapping for source label: {source_label!r}")
    return emergency, "false", "true"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    with args.input.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = list(reader.fieldnames or [])
    if not rows:
        raise SystemExit("Input has no data rows")
    if "source_label" not in fields:
        raise SystemExit("Input must contain a source_label column")

    annotation_fields = [
        "is_emergency", "is_expected_activity", "requires_employee_intervention",
        "label_origin",
    ]
    output_fields = [field for field in fields if field not in annotation_fields]
    output_fields += annotation_fields
    counts = Counter()
    for row in rows:
        emergency, expected, employee = targets(row["source_label"])
        row["is_emergency"] = emergency
        row["is_expected_activity"] = expected
        row["requires_employee_intervention"] = employee
        row["label_origin"] = "draft_from_source_event_class"
        counts[(emergency, expected, employee)] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} labeled rows to {args.output}")
    print("Target combinations (emergency, expected, employee):")
    for labels, count in sorted(counts.items()):
        print(f"  {labels}: {count}")
    print("Labels are first-pass category-based drafts, not visual ground truth.")


if __name__ == "__main__":
    main()
