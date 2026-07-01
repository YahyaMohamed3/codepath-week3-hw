#!/usr/bin/env python3
"""Validate the TakeMeter CSV and print an auditable summary."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

EXPECTED_COLUMNS = ["text", "label", "notes"]
EXPECTED_LABELS = {"analysis", "hot_take", "reaction", "news"}


def load_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def validate(path: Path, max_label_share: float = 0.70) -> dict:
    columns, rows = load_rows(path)
    missing_text = [i for i, row in enumerate(rows, start=2) if not row.get("text", "").strip()]
    missing_labels = [i for i, row in enumerate(rows, start=2) if not row.get("label", "").strip()]
    labels = Counter(row.get("label", "").strip() for row in rows if row.get("label", "").strip())

    text_rows: dict[str, list[int]] = {}
    for line_number, row in enumerate(rows, start=2):
        normalized = " ".join(row.get("text", "").split()).casefold()
        if normalized:
            text_rows.setdefault(normalized, []).append(line_number)
    duplicate_groups = [line_numbers for line_numbers in text_rows.values() if len(line_numbers) > 1]

    unknown_labels = sorted(set(labels) - EXPECTED_LABELS)
    missing_expected_labels = sorted(EXPECTED_LABELS - set(labels))
    shares = {label: count / len(rows) for label, count in labels.items()} if rows else {}
    over_limit = {label: share for label, share in shares.items() if share > max_label_share}

    errors = []
    if columns != EXPECTED_COLUMNS:
        errors.append(f"Expected columns {EXPECTED_COLUMNS}, found {columns}")
    if not rows:
        errors.append("Dataset has no examples")
    if missing_text:
        errors.append(f"Missing text on CSV lines: {missing_text}")
    if missing_labels:
        errors.append(f"Missing labels on CSV lines: {missing_labels}")
    if unknown_labels:
        errors.append(f"Unknown labels: {unknown_labels}")
    if missing_expected_labels:
        errors.append(f"Expected labels absent: {missing_expected_labels}")
    if duplicate_groups:
        errors.append(f"Duplicate normalized text groups on CSV lines: {duplicate_groups}")
    if over_limit:
        errors.append(
            "Labels exceeding "
            f"{max_label_share:.0%}: "
            + ", ".join(f"{label}={share:.1%}" for label, share in sorted(over_limit.items()))
        )

    return {
        "path": str(path),
        "row_count": len(rows),
        "columns": columns,
        "missing_text_count": len(missing_text),
        "missing_label_count": len(missing_labels),
        "duplicate_group_count": len(duplicate_groups),
        "duplicate_row_count": sum(len(group) for group in duplicate_groups),
        "labels": dict(sorted(labels.items())),
        "shares": dict(sorted(shares.items())),
        "max_label_share": max_label_share,
        "errors": errors,
    }


def print_report(report: dict) -> None:
    print(f"Dataset: {report['path']}")
    print(f"Rows: {report['row_count']}")
    print(f"Columns: {', '.join(report['columns'])}")
    print(f"Missing text: {report['missing_text_count']}")
    print(f"Missing labels: {report['missing_label_count']}")
    print(
        "Duplicate examples: "
        f"{report['duplicate_group_count']} groups / {report['duplicate_row_count']} rows"
    )
    print("Label distribution:")
    for label, count in report["labels"].items():
        print(f"  {label}: {count} ({report['shares'][label]:.1%})")
    limit = report["max_label_share"]
    print(f"No label exceeds {limit:.0%}: {'PASS' if not any(s > limit for s in report['shares'].values()) else 'FAIL'}")
    if report["errors"]:
        print("Validation: FAIL")
        for error in report["errors"]:
            print(f"  - {error}")
    else:
        print("Validation: PASS")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        default=Path("data/rnba_master_200_complete.csv"),
    )
    parser.add_argument("--max-label-share", type=float, default=0.70)
    args = parser.parse_args()
    report = validate(args.csv_path, args.max_label_share)
    print_report(report)
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())

