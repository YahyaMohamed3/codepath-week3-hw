"""Gradio interface for a locally exported TakeMeter model."""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path(__file__).resolve().parent / "model"
EXPECTED_LABELS = ["analysis", "hot_take", "reaction", "news"]

tokenizer = None
model = None
model_error = ""

try:
    if not (MODEL_DIR / "config.json").exists():
        raise FileNotFoundError(
            "The trained model is not available yet. Export the completed Colab model "
            "directory to model/ and restart the app."
        )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
except Exception as exc:  # Keep the interface usable while training artifacts are pending.
    model_error = str(exc)


def classify_post(text: str):
    if model is None or tokenizer is None:
        return model_error, None, []
    if not text or not text.strip():
        return "Enter an NBA post to classify.", None, []

    inputs = tokenizer(text.strip(), return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        probabilities = torch.softmax(model(**inputs).logits, dim=-1)[0].cpu().tolist()

    id2label = {int(key): value for key, value in model.config.id2label.items()}
    labels = [id2label.get(index, f"class_{index}") for index in range(len(probabilities))]
    best_index = max(range(len(probabilities)), key=probabilities.__getitem__)
    rows = sorted(
        [[label, float(probability)] for label, probability in zip(labels, probabilities)],
        key=lambda row: row[1],
        reverse=True,
    )
    return labels[best_index], float(probabilities[best_index]), rows


status = (
    "Model loaded from model/."
    if not model_error
    else f"Model unavailable: {model_error}"
)

with gr.Blocks(title="TakeMeter") as demo:
    gr.Markdown("# TakeMeter\nClassify an r/nba post by discourse style.")
    gr.Markdown(status)
    post = gr.Textbox(label="NBA post", lines=8)
    submit = gr.Button("Classify", variant="primary")
    predicted_label = gr.Textbox(label="Predicted label")
    confidence = gr.Number(label="Confidence")
    probabilities = gr.Dataframe(
        headers=["Class", "Probability"],
        datatype=["str", "number"],
        label="All class probabilities",
        interactive=False,
    )
    submit.click(
        classify_post,
        inputs=post,
        outputs=[predicted_label, confidence, probabilities],
    )


if __name__ == "__main__":
    demo.launch()
