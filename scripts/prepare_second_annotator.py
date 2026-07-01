#!/usr/bin/env python3
"""Create a reproducible, label-blinded stratified annotation sample."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

LABELS = ["analysis", "hot_take", "reaction", "news"]


def build_sample(source: Path, output: Path, per_label: int, seed: int) -> None:
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    groups: dict[str, list[tuple[int, dict[str, str]]]] = defaultdict(list)
    for dataset_index, row in enumerate(rows):
        groups[row["label"]].append((dataset_index, row))
    for label in LABELS:
        if len(groups[label]) < per_label:
            raise ValueError(f"Not enough {label} examples for a sample of {per_label}")

    rng = random.Random(seed)
    selected = []
    for label in LABELS:
        selected.extend(rng.sample(groups[label], per_label))
    rng.shuffle(selected)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_id", "dataset_index", "text", "second_label"],
        )
        writer.writeheader()
        for sample_number, (dataset_index, row) in enumerate(selected, start=1):
            writer.writerow(
                {
                    "sample_id": f"iaa_{sample_number:03d}",
                    "dataset_index": dataset_index,
                    "text": row["text"],
                    "second_label": "",
                }
            )
    print(
        f"Wrote {len(selected)} label-blinded examples "
        f"({per_label} per class, seed={seed}) to {output}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/rnba_master_200_complete.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/second_annotator_template.csv"),
    )
    parser.add_argument("--per-label", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.per_label * len(LABELS) < 30:
        raise SystemExit("Sample must contain at least 30 examples")
    build_sample(args.source, args.output, args.per_label, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

