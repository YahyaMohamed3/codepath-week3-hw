from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

from scripts.validate_dataset import EXPECTED_COLUMNS, EXPECTED_LABELS, validate

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "rnba_master_200_complete.csv"
TEMPLATE = ROOT / "data" / "second_annotator_template.csv"


def test_dataset_validation_passes():
    report = validate(DATASET)
    assert report["errors"] == []
    assert report["row_count"] == 200
    assert report["columns"] == EXPECTED_COLUMNS
    assert set(report["labels"]) == EXPECTED_LABELS
    assert max(report["shares"].values()) <= 0.70


def test_clean_copy_matches_source_bytes():
    source = ROOT / "rnba_master_200_complete (1).csv"
    assert DATASET.read_bytes() == source.read_bytes()


def test_annotation_template_is_blinded_stratified_and_blank():
    with TEMPLATE.open("r", encoding="utf-8", newline="") as handle:
        sample = list(csv.DictReader(handle))
    with DATASET.open("r", encoding="utf-8-sig", newline="") as handle:
        source = list(csv.DictReader(handle))

    assert len(sample) >= 30
    assert "label" not in sample[0]
    assert "original_label" not in sample[0]
    assert all(not row["second_label"].strip() for row in sample)
    selected_labels = [source[int(row["dataset_index"])]["label"] for row in sample]
    assert {label: selected_labels.count(label) for label in EXPECTED_LABELS} == {
        label: 8 for label in EXPECTED_LABELS
    }


def test_annotator_script_refuses_blank_template():
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "compute_inter_annotator.py"),
            str(TEMPLATE),
            "--source",
            str(DATASET),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "blank" in (result.stdout + result.stderr).lower()


def test_required_project_files_exist():
    required = [
        ".gitignore",
        "requirements.txt",
        "planning.md",
        "README.md",
        "demo_script.md",
        "app.py",
        "scripts/validate_dataset.py",
        "scripts/calibration_analysis.py",
        "scripts/error_pattern_analysis.py",
        "scripts/prepare_second_annotator.py",
        "scripts/compute_inter_annotator.py",
        "scripts/verify_evaluation.py",
        "rubric_checklist.md",
        "artifacts/test_predictions.csv",
        "artifacts/baseline_predictions.csv",
        "artifacts/evaluation_results.json",
        "artifacts/classification_report.json",
        "artifacts/confusion_matrix.png",
        "artifacts/split_manifest.csv",
        "artifacts/calibration_results.csv",
        "artifacts/calibration_curve.png",
        "artifacts/error_analysis.json",
        "model/config.json",
        "model/model.safetensors",
    ]
    assert all((ROOT / path).is_file() for path in required)


def test_readme_uses_final_results_and_preserves_incomplete_work():
    readme = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    assert "pending colab execution" not in readme
    assert "0.597" in readme
    assert "0.642" in readme
    assert "video has not been recorded" in readme
    assert "inter-annotator reliability is **incomplete**" in readme


def test_app_has_missing_model_message_and_probability_output():
    app_source = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "The trained model is not available yet" in app_source
    assert "All class probabilities" in app_source
    assert "MODEL_DIR" in app_source


def test_corrected_notebook_training_and_exports_are_structurally_present():
    notebook = json.loads(
        (ROOT / "TakeMeter_starter_completed.ipynb").read_text(encoding="utf-8")
    )
    sources = ["".join(cell.get("source", [])) for cell in notebook["cells"]]
    training = sources[11]
    metrics = sources[10]
    evaluation = sources[12]
    exports = sources[20]

    assert "warmup_steps=50" not in training
    assert "warmup_ratio=0.1" in training
    assert 'metric_for_best_model="macro_f1"' in training
    assert "greater_is_better=True" in training
    assert "EarlyStoppingCallback(early_stopping_patience=2)" in training
    assert '"eval_strategy" in training_arg_parameters' in training
    assert '"evaluation_strategy" in training_arg_parameters' in training
    assert "fp16=torch.cuda.is_available()" in training
    for metric in [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
    ]:
        assert f'"{metric}"' in metrics
    assert "test_dataset" in evaluation
    assert "train_test_split" not in evaluation
    for artifact in [
        "test_predictions.csv",
        "baseline_predictions.csv",
        "evaluation_results.json",
        "classification_report.json",
        "split_manifest.csv",
    ]:
        assert artifact in exports


def test_notebook_does_not_store_a_groq_key():
    notebook_text = (ROOT / "TakeMeter_starter_completed.ipynb").read_text(
        encoding="utf-8"
    )
    assert ("gsk" + "_") not in notebook_text


def test_prediction_artifacts_and_derived_analyses_are_consistent():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_evaluation.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Artifact verification: PASS" in result.stdout

    error_analysis = json.loads(
        (ROOT / "artifacts" / "error_analysis.json").read_text(encoding="utf-8")
    )
    assert error_analysis["error_count"] == 10
    assert error_analysis["hot_take_to_reaction_count"] == 3
    assert error_analysis["hot_take_to_reaction_is_strongest"] is True

    with (ROOT / "artifacts" / "calibration_results.csv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        calibration = list(csv.DictReader(handle))
    assert len(calibration) == 10
    assert sum(int(row["count"]) for row in calibration) == 30
