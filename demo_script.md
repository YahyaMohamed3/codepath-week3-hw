# TakeMeter Demo Script

Target length: 4–6 minutes. This is a recording plan; the video has not been
recorded.

## 0:00–0:35 — Problem and labels

- Explain that r/nba mixes reporting, evidence-based analysis, unsupported
  judgments, and emotional reactions.
- State that TakeMeter predicts discourse function, not factual truth.
- Name the four labels: `analysis`, `hot_take`, `reaction`, and `news`.

## 0:35–1:10 — Dataset

- Show `data/rnba_master_200_complete.csv`.
- State the validated distribution:
  - analysis: 47 (23.5%)
  - hot_take: 46 (23.0%)
  - reaction: 47 (23.5%)
  - news: 60 (30.0%)
- Explain the stratified 140/30/30 train/validation/test split.
- State that Groq and DistilBERT used the identical locked test examples and
  ordering.

## 1:10–1:50 — Training correction

- Base model: `distilbert-base-uncased`, trained on a Colab T4.
- Explain that the initial run used 50 warmup steps despite having only about
  27 optimizer steps.
- Initial result: accuracy 0.500, macro F1 0.410, weighted F1 0.420, and
  `hot_take` F1 0.000.
- Show the correction: fresh model, warmup ratio 0.1, up to five epochs,
  macro-F1 checkpoint selection, and early stopping patience 2.

## 1:50–2:35 — Final comparison

| System | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Groq | 0.667 | 0.642 | 0.656 |
| Corrected DistilBERT | 0.667 | 0.597 | 0.612 |

Say explicitly: accuracy tied, but Groq performed better overall. DistilBERT
improved analysis F1 from the baseline's 0.615 to 0.750, but was worse on
hot_take (0.250 vs 0.429), reaction (0.571 vs 0.667), and news (0.818 vs
0.857).

Clarify the hot-take result: precision was 1.0 because the model made only one
hot-take prediction and it was correct; recall was 0.143 because it found only
1 of 7 true hot takes.

## 2:35–3:05 — Confusion matrix

Show `artifacts/confusion_matrix.png`.

| True \ Predicted | analysis | hot_take | reaction | news |
|---|---:|---:|---:|---:|
| analysis | 6 | 0 | 0 | 1 |
| hot_take | 2 | 1 | 3 | 1 |
| reaction | 1 | 0 | 4 | 2 |
| news | 0 | 0 | 0 | 9 |

Explain that `hot_take → reaction` is the largest directional confusion with
three errors. It was counted across the complete prediction file rather than
assumed.

## 3:05–4:05 — Live app with real examples

Start `python app.py` and demonstrate these exported examples:

1. Correct analysis, ID 67: “Miles Bridges shot 40% from 3… career 3 point
   average… 33.8%.” Prediction `analysis`, confidence 0.388. Explain that the
   statistical comparisons support the claim.
2. Correct hot take, ID 156: “And the Heat still won’t move the end of season
   result needle.” Prediction `hot_take`, confidence 0.295.
3. Correct reaction, ID 181: “As a bicyclist in Minneapolis, I am now even more
   terrified…” Prediction `reaction`, confidence 0.375.
4. Correct news, ID 108: “Bucks owner Jimmy Haslam reportedly pushed
   Milwaukee…” Prediction `news`, confidence 0.514.
5. Incorrect example, ID 149: “That's a good haul for Milwaukee.” True
   `hot_take`, predicted `reaction`, confidence 0.322. Explain that short
   conversational evaluations resemble immediate reactions.

Show all four probabilities for at least one example.

## 4:05–4:35 — Calibration and error patterns

- Show `artifacts/calibration_curve.png`.
- Report expected calibration error 0.267 and multiclass Brier score 0.586.
- Explain that observed accuracy exceeded confidence in every populated bin,
  indicating underconfidence, but the 30-example test set makes this estimate
  noisy.
- Mention two other boundary failures:
  - ID 39: reaction predicted as news because attribution, quotation style, and
    a statistic resemble reporting.
  - ID 35: hot take predicted as analysis because the subjective contract
    judgment contains extensive evidence.

## 4:35–5:10 — Limitations and next steps

- Dataset and test set are small and temporally concentrated.
- Collect more short hot takes and quoted reactions.
- Add event/thread metadata and use group-aware splitting.
- Obtain a real second annotator and report agreement only afterward.
- State that the blinded 32-item reliability template exists but remains
  incomplete.

## Recording safety checklist

- [x] Actual artifacts and metrics are incorporated
- [x] Real correct and incorrect examples are selected
- [x] No API key appears in the script
- [x] No human reliability claim is made
- [ ] Record and upload the video

