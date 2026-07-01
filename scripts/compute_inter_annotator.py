#!/usr/bin/env python3
"""Compute agreement only after an independent human completes second_label."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

LABELS = {"analysis", "hot_take", "reaction", "news"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("completed_annotations", type=Path)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/rnba_master_200_complete.csv"),
    )
    args = parser.parse_args()

    with args.source.open("r", encoding="utf-8-sig", newline="") as handle:
        source = list(csv.DictReader(handle))
    with args.completed_annotations.open("r", encoding="utf-8-sig", newline="") as handle:
        annotations = list(csv.DictReader(handle))
    if len(annotations) < 30:
        raise SystemExit("At least 30 independently annotated examples are required")

    first_labels, second_labels = [], []
    for row_number, row in enumerate(annotations, start=2):
        second = row.get("second_label", "").strip()
        if not second:
            raise SystemExit(
                f"second_label is blank on line {row_number}; no reliability claim can be made"
            )
        if second not in LABELS:
            raise SystemExit(f"Unknown second_label {second!r} on line {row_number}")
        try:
            dataset_index = int(row["dataset_index"])
            first = source[dataset_index]["label"]
        except (KeyError, ValueError, IndexError) as exc:
            raise SystemExit(f"Invalid dataset_index on line {row_number}") from exc
        first_labels.append(first)
        second_labels.append(second)

    n = len(first_labels)
    observed = sum(a == b for a, b in zip(first_labels, second_labels)) / n
    first_counts, second_counts = Counter(first_labels), Counter(second_labels)
    expected = sum(
        (first_counts[label] / n) * (second_counts[label] / n) for label in LABELS
    )
    kappa = (observed - expected) / (1 - expected) if expected != 1 else 1.0
    print(f"Examples: {n}")
    print(f"Percent agreement: {observed:.3%}")
    print(f"Cohen's kappa: {kappa:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

