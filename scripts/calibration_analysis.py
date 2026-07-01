#!/usr/bin/env python3
"""Compute calibration metrics from real per-example model predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = ["analysis", "hot_take", "reaction", "news"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path, help="CSV with true_label and prob_<label> columns")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args()

    df = pd.read_csv(args.predictions)
    required = {"true_label", *(f"prob_{label}" for label in LABELS)}
    missing = sorted(required - set(df.columns))
    if missing:
        raise SystemExit(f"Missing required columns: {missing}")
    if df.empty:
        raise SystemExit("Predictions file is empty")
    if not set(df["true_label"]).issubset(LABELS):
        raise SystemExit("true_label contains unknown labels")

    probs = df[[f"prob_{label}" for label in LABELS]].to_numpy(dtype=float)
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-4):
        raise SystemExit("Probability rows must sum to 1")
    if ((probs < 0) | (probs > 1)).any():
        raise SystemExit("Probabilities must be within [0, 1]")

    true_ids = np.array([LABELS.index(label) for label in df["true_label"]])
    pred_ids = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    correct = pred_ids == true_ids

    edges = np.linspace(0.0, 1.0, args.bins + 1)
    bin_ids = np.minimum(np.digitize(confidence, edges[1:], right=True), args.bins - 1)
    bins = []
    ece = 0.0
    for bin_id in range(args.bins):
        mask = bin_ids == bin_id
        count = int(mask.sum())
        mean_confidence = float(confidence[mask].mean()) if count else None
        accuracy = float(correct[mask].mean()) if count else None
        calibration_gap = (
            float(abs(accuracy - mean_confidence)) if count else None
        )
        if count:
            ece += (count / len(df)) * calibration_gap
        bins.append(
            {
                "bin": f"[{edges[bin_id]:.1f}, {edges[bin_id + 1]:.1f}"
                + ("]" if bin_id == args.bins - 1 else ")"),
                "lower_bound": round(float(edges[bin_id]), 1),
                "upper_bound": round(float(edges[bin_id + 1]), 1),
                "count": count,
                "average_confidence": (
                    round(mean_confidence, 6) if mean_confidence is not None else None
                ),
                "empirical_accuracy": (
                    round(accuracy, 6) if accuracy is not None else None
                ),
                "calibration_gap": (
                    round(calibration_gap, 6) if calibration_gap is not None else None
                ),
            }
        )

    one_hot = np.eye(len(LABELS))[true_ids]
    results = {
        "example_count": len(df),
        "bins": args.bins,
        "expected_calibration_error": float(ece),
        "multiclass_brier_score": float(np.mean(np.sum((probs - one_hot) ** 2, axis=1))),
        "bin_results": bins,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(bins).to_csv(
        args.output_dir / "calibration_results.csv", index=False
    )
    (args.output_dir / "calibration_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    populated_bins = [entry for entry in bins if entry["count"]]
    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    plt.plot(
        [entry["average_confidence"] for entry in populated_bins],
        [entry["empirical_accuracy"] for entry in populated_bins],
        marker="o",
        label="Model",
    )
    plt.xlabel("Mean confidence")
    plt.ylabel("Observed accuracy")
    plt.title(f"TakeMeter reliability diagram (ECE={ece:.3f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output_dir / "calibration_curve.png", dpi=150)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
