#!/usr/bin/env python3
"""Independently recompute exported TakeMeter evaluation metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

LABELS = ["analysis", "hot_take", "reaction", "news"]


def compute_metrics(frame: pd.DataFrame) -> tuple[dict, dict, list[list[int]]]:
    true = frame["true_label"]
    predicted = frame["predicted_label"]
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        true, predicted, labels=LABELS, average="macro", zero_division=0
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        true, predicted, labels=LABELS, average="weighted", zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(true, predicted)),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
    }
    report = classification_report(
        true,
        predicted,
        labels=LABELS,
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(true, predicted, labels=LABELS).tolist()
    return metrics, report, matrix


def assert_close(actual: float, expected: float, name: str) -> None:
    if not np.isclose(actual, expected, rtol=0, atol=1e-12):
        raise AssertionError(f"{name}: recomputed {actual}, exported {expected}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    test = pd.read_csv(args.artifacts / "test_predictions.csv")
    baseline = pd.read_csv(args.artifacts / "baseline_predictions.csv")
    exported_results = json.loads(
        (args.artifacts / "evaluation_results.json").read_text(encoding="utf-8")
    )
    exported_reports = json.loads(
        (args.artifacts / "classification_report.json").read_text(encoding="utf-8")
    )

    if len(test) != 30 or len(baseline) != 30:
        raise AssertionError("Both prediction files must contain the locked 30 examples")
    if test["example_id"].tolist() != baseline["example_id"].tolist():
        raise AssertionError("Baseline and fine-tuned example ordering differs")
    if test["text"].tolist() != baseline["text"].tolist():
        raise AssertionError("Baseline and fine-tuned text ordering differs")
    if test["true_label"].tolist() != baseline["true_label"].tolist():
        raise AssertionError("Baseline and fine-tuned true-label ordering differs")
    if not baseline["parseable"].astype(bool).all():
        raise AssertionError("Baseline contains an unparseable response")

    probability_columns = [f"prob_{label}" for label in LABELS]
    probability_sums = test[probability_columns].sum(axis=1).to_numpy()
    if not np.allclose(probability_sums, 1.0, rtol=0, atol=1e-6):
        raise AssertionError("Fine-tuned probabilities do not sum to one")
    if not np.allclose(
        test["confidence"].to_numpy(),
        test[probability_columns].max(axis=1).to_numpy(),
        rtol=0,
        atol=1e-7,
    ):
        raise AssertionError("Confidence does not equal the maximum class probability")

    test_metrics, test_report, matrix = compute_metrics(test)
    baseline_metrics, baseline_report, _ = compute_metrics(baseline)

    for name, value in test_metrics.items():
        assert_close(
            value,
            exported_results["corrected_finetuned"][name],
            f"corrected.{name}",
        )
    for name in ["accuracy", "macro_f1", "weighted_f1"]:
        assert_close(
            baseline_metrics[name],
            exported_results["groq_baseline"][name],
            f"baseline.{name}",
        )
    for model_name, recomputed_report in [
        ("corrected_finetuned", test_report),
        ("groq_baseline", baseline_report),
    ]:
        for label in LABELS:
            for metric in ["precision", "recall", "f1-score", "support"]:
                assert_close(
                    float(recomputed_report[label][metric]),
                    float(exported_reports[model_name][label][metric]),
                    f"{model_name}.{label}.{metric}",
                )

    print("Artifact verification: PASS")
    print("Baseline and fine-tuned examples/order: identical")
    print("Corrected metrics:", json.dumps(test_metrics, sort_keys=True))
    print("Baseline metrics:", json.dumps(baseline_metrics, sort_keys=True))
    print("Corrected confusion matrix (rows=true, columns=predicted):")
    print(json.dumps({"labels": LABELS, "matrix": matrix}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

