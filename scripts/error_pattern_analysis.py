#!/usr/bin/env python3
"""Summarize genuine error patterns from exported test predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

LABELS = {"analysis", "hot_take", "reaction", "news"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    df = pd.read_csv(args.predictions)
    required = {"text", "true_label", "predicted_label", "confidence"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise SystemExit(f"Missing required columns: {missing}")
    if df.empty:
        raise SystemExit("Predictions file is empty")
    if not set(df["true_label"]).issubset(LABELS) or not set(df["predicted_label"]).issubset(LABELS):
        raise SystemExit("Prediction file contains unknown labels")

    df["correct"] = df["true_label"] == df["predicted_label"]
    errors = df.loc[~df["correct"]].copy()
    confusion_pairs = (
        errors.groupby(["true_label", "predicted_label"])
        .size()
        .sort_values(ascending=False)
        .rename("count")
        .reset_index()
    )
    predicted_distribution = {
        str(label): int(count)
        for label, count in df["predicted_label"].value_counts().sort_index().items()
    }
    true_distribution = {
        str(label): int(count)
        for label, count in df["true_label"].value_counts().sort_index().items()
    }
    confusion_records = confusion_pairs.to_dict(orient="records")
    strongest_count = int(confusion_pairs.iloc[0]["count"]) if len(confusion_pairs) else 0
    strongest_pairs = [
        record
        for record in confusion_records
        if int(record["count"]) == strongest_count
    ]

    probability_columns = [
        column for column in df.columns if column.startswith("prob_")
    ]
    error_columns = [
        "example_id",
        "text",
        "true_label",
        "predicted_label",
        "confidence",
        *probability_columns,
    ]
    error_examples = errors[error_columns].sort_values(
        "confidence", ascending=False
    ).to_dict(orient="records")

    summary = {
        "example_count": int(len(df)),
        "error_count": int(len(errors)),
        "error_rate": float(len(errors) / len(df)),
        "mean_confidence_correct": (
            float(df.loc[df["correct"], "confidence"].mean()) if df["correct"].any() else None
        ),
        "mean_confidence_incorrect": (
            float(errors["confidence"].mean()) if len(errors) else None
        ),
        "true_label_distribution": true_distribution,
        "predicted_label_distribution": predicted_distribution,
        "confusion_pairs": confusion_records,
        "strongest_directional_confusion": strongest_pairs,
        "hot_take_to_reaction_count": int(
            len(
                errors[
                    (errors["true_label"] == "hot_take")
                    & (errors["predicted_label"] == "reaction")
                ]
            )
        ),
        "hot_take_to_reaction_is_strongest": bool(
            strongest_count > 0
            and any(
                record["true_label"] == "hot_take"
                and record["predicted_label"] == "reaction"
                for record in strongest_pairs
            )
        ),
        "errors": error_examples,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "error_analysis.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    errors.sort_values("confidence", ascending=False).to_csv(
        args.output_dir / "misclassified_examples.csv", index=False
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
