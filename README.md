# TakeMeter

TakeMeter classifies public r/nba posts and comments by discourse style:
`analysis`, `hot_take`, `reaction`, or `news`. It does not judge whether a
basketball claim is factually correct. The final model is a fine-tuned
DistilBERT served through Gradio.

## Project and community reasoning

r/nba mixes breaking reports, statistical arguments, unsupported judgments,
and event-driven jokes in one feed. Separating these functions can help readers,
moderators, and researchers understand how discussion is framed. The task is
hard because the same post can contain a quotation, statistics, emotion, and an
opinion; annotation therefore follows the text's primary communicative purpose.

## Labels and real examples

### `analysis`

Uses statistics, comparisons, history, roster or contract context, examples, or
structured reasoning to support or interpret a claim.

- “Edwards is 24 and his contract runs another 3 years. LaMelo is 24 and his
  contract runs another 3 years. Summer 2029 could be a very interesting
  off-season.”
- “Miles Bridges shot 40% from 3 in the 2020-21 season and hasnt been remotely
  close to that since. In 2020-21 he had a 50/40/86 season and has never been
  remotely close to that since. His career 3 point average over 7 seasons is
  only 33.8% and his career fg % is 46%.”

### `hot_take`

Makes a strong subjective judgment, ranking, prediction, or sweeping claim with
little meaningful support. A concise evaluation is a hot take even when it
sounds emotional.

- “Which teams improved their rosters most in 2026 Draft? The Memphis
  Grizzlies, Washington Wizards, Oklahoma City Thunder, and Sacramento Kings.”
- “Heat now upgrading to a first round exit 👀👀👀.”

### `reaction`

Centers an immediate emotional, humorous, celebratory, shocked, or personal
response to an event, without developing a broader evaluation.

- “WHY THE FUCK ARE THEY DOING THIS.”
- “No way they traded Naz 😭.”

### `news`

Reports a factual update, transaction, quotation, injury status, draft
selection, or sourced development without adding an original argument.

- “[Charania] Sources: New York is trading No. 24 to the Los Angeles Lakers for
  No. 25.”
- “[2026 NBA Draft] #1 Pick: AJ Dybantsa (BYU)”

The complete annotation guide is in [planning.md](planning.md).

## Dataset and annotation

The source is a curated CSV of 200 public r/nba posts and comments at
`data/rnba_master_200_complete.csv`. Columns are `text`, `label`, and `notes`;
many notes retain a Reddit post or comment identifier and the annotation
rationale. The text was labeled by primary discourse function using the rules
above. Validation found no missing text, no missing labels, and no exact or
normalized duplicate rows. A curator-noted near-duplicate pair reports the same
Jokic extension story with different wording and was retained.

| Label | Count | Share |
|---|---:|---:|
| analysis | 47 | 23.5% |
| hot_take | 46 | 23.0% |
| reaction | 47 | 23.5% |
| news | 60 | 30.0% |

No class exceeds the required 70% ceiling.

### Difficult annotation examples

- Example 24 is `hot_take` despite mentioning ages: the ages frame speculation
  about remaining prime seasons rather than support a conclusion.
- Example 39 is `reaction` despite citing wins: Jaylen Brown is responding
  directly to media criticism, so the response is the primary function.
- Example 95 is `analysis` despite reporter attribution: “a big statement of
  belief” interprets what the roster move means.
- Example 123 is `reaction` despite containing a quotation: the Reddit post
  centers its speculative response to Giannis's message.

### Locked split

The notebook uses a stratified split with `random_state=42`. Both evaluated
systems used the exact same 30 examples in the exact same order, verified by
matching IDs, text, true labels, and the exported test signature.

| Split | analysis | hot_take | reaction | news | Total |
|---|---:|---:|---:|---:|---:|
| Train | 33 | 32 | 33 | 42 | 140 |
| Validation | 7 | 7 | 7 | 9 | 30 |
| Test | 7 | 7 | 7 | 9 | 30 |

## Model and training platform

- Base model: `distilbert-base-uncased`
- Platform: Google Colab with an NVIDIA T4 GPU
- Maximum sequence length: 256 tokens
- Maximum epochs: 5
- Training/evaluation batch size: 16/32
- Learning rate: `2e-5`
- Weight decay: `0.01`
- Warmup ratio: `0.1`
- Evaluation and checkpointing: every epoch
- Checkpoint selection: validation macro F1, greater is better
- Early stopping: patience 2
- Seed and data seed: 42
- FP16: enabled only when CUDA was available

Macro F1 was used for checkpoint selection because performance on every
discourse class matters. The corrected run loaded a fresh base model rather
than continuing from the failed model.

## Exact Groq baseline prompt

The zero-shot baseline used this prompt verbatim and required one exact label:

```text
You are classifying public posts and comments from the r/nba community.
Assign each post or comment to exactly one of the following categories.

analysis:
The text uses statistics, comparisons, examples, historical evidence,
roster context, or structured reasoning to support or interpret a claim.
Example: "Since the 2022-23 season, LaMelo Ball has played 177 of 328 possible games, while Zion Williamson has played 191."

hot_take:
The text makes a strong subjective judgment, prediction, or sweeping claim
with little meaningful supporting evidence.
Example: "The Heat just upgraded to a first-round exit."

reaction:
The text expresses an immediate emotional, humorous, celebratory, or personal
response to a specific event, with little broader argument.
Example: "WHY THE FUCK ARE THEY DOING THIS?"

news:
The text reports a factual update, transaction, quotation, injury update,
or sourced development without adding an original argument.
Example: "[Charania] The Lakers have agreed to a four-year contract extension with Austin Reaves."

Decision rules:
- Provocative wording can still be analysis if the text contains meaningful evidence and reasoning.
- A sourced explanation remains news when the reasoning is attributed to a reporter or source.
- A short emotional or humorous response is reaction.
- A short judgment, evaluation, or prediction is hot_take.

Respond with ONLY one exact label name.
Do not explain your reasoning.

Valid labels:
analysis
hot_take
reaction
news
```

All 30 Groq responses parsed. The API key is loaded from Colab Secrets and is
not stored in this repository.

## Experiments and verified results

### Initial failed fine-tuned run

The first configuration used `warmup_steps=50`. With about 140 training
examples, batch size 16, and three epochs, training had only approximately 27
optimizer steps. Warmup therefore exceeded the full schedule and prevented
effective learning.

| Accuracy | Macro F1 | Weighted F1 | hot_take F1 |
|---:|---:|---:|---:|
| 0.500 | 0.410 | 0.420 | 0.000 |

The initial model never predicted `hot_take`.

### Corrected model versus Groq

Metrics were independently recomputed from both prediction CSVs and match the
exported JSON reports.

| System | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| Groq zero-shot | 0.667 | 0.661 | 0.643 | **0.642** | **0.656** |
| Corrected DistilBERT | 0.667 | **0.733** | 0.643 | 0.597 | 0.612 |

The systems tied on accuracy. Groq performed better overall on macro and
weighted F1. Correcting training improved DistilBERT accuracy from 0.500 to
0.667 and macro F1 from 0.410 to 0.597, but did not make it outperform Groq.

| Label | Groq P | Groq R | Groq F1 | DistilBERT P | DistilBERT R | DistilBERT F1 | Support |
|---|---:|---:|---:|---:|---:|---:|---:|
| analysis | 0.667 | 0.571 | 0.615 | 0.667 | 0.857 | **0.750** | 7 |
| hot_take | 0.429 | 0.429 | **0.429** | 1.000 | 0.143 | 0.250 | 7 |
| reaction | 0.800 | 0.571 | **0.667** | 0.571 | 0.571 | 0.571 | 7 |
| news | 0.750 | 1.000 | **0.857** | 0.692 | 1.000 | 0.818 | 9 |

DistilBERT improved `analysis`, but was worse on the other three classes.
Its `hot_take` precision of 1.0 is not evidence of broad success: it predicted
that class only once, correctly capturing just 1 of 7 real hot takes.

### Fine-tuned confusion matrix

Rows are true labels and columns are predicted labels.

| True \ Predicted | analysis | hot_take | reaction | news |
|---|---:|---:|---:|---:|
| analysis | 6 | 0 | 0 | 1 |
| hot_take | 2 | 1 | 3 | 1 |
| reaction | 1 | 0 | 4 | 2 |
| news | 0 | 0 | 0 | 9 |

## Real sample classifications

| ID | Shortened post | True | Predicted | Confidence | Correct |
|---:|---|---|---|---:|---|
| 67 | “Miles Bridges shot 40% from 3… career 3 point average… 33.8%” | analysis | analysis | 0.388 | yes |
| 156 | “And the Heat still won’t move the end of season result needle.” | hot_take | hot_take | 0.295 | yes |
| 181 | “As a bicyclist in Minneapolis, I am now even more terrified…” | reaction | reaction | 0.375 | yes |
| 108 | “Bucks owner Jimmy Haslam reportedly pushed Milwaukee…” | news | news | 0.514 | yes |
| 149 | “That's a good haul for Milwaukee.” | hot_take | reaction | 0.322 | no |

Example 67 is correctly classified because multiple season and career
percentages directly support a comparison; this matches the intended
`analysis` definition rather than merely containing an opinion.

## Actual error analysis

There were 10 errors. The strongest directional confusion was verified across
the complete file: `hot_take → reaction` occurred 3 times. Other directions
were `hot_take → analysis` (2), `reaction → news` (2), and three directions
with one error each. The model predicted `hot_take` only once, versus 7 true
examples, while predicting `news` 13 times, versus 9 true examples.

### Three representative errors

1. **ID 149 — true `hot_take`, predicted `reaction`, confidence 0.322.**
   “That's a good haul for Milwaukee.” is extremely short and conversational.
   “That's” sounds responsive, but “good haul” evaluates the transaction, so
   the guide treats it as a hot take. More short, minimally paired examples
   contrasting evaluation with emotion would improve this boundary.
2. **ID 39 — true `reaction`, predicted `news`, confidence 0.309.** The
   `[Jaylen Brown]` attribution, quotation-like wording, and wins statistic look
   like reporting. The post is annotated as a player's direct reaction to
   media criticism. More attributed player reactions and explicit training
   contrasts between quoted news and quoted responses would help.
3. **ID 35 — true `hot_take`, predicted `analysis`, confidence 0.303.** The
   Duren contract post contains salary figures, season results, and playoff
   evidence, but its primary function is a subjective contract judgment with
   emotional and hypothetical language. This is a genuine evidence-versus-
   judgment edge case. More adjudicated long-form boundary examples and a
   larger training set could reduce the failure.

These errors involve short wording, emotion, quotation formatting, and evidence
inside subjective judgments. Low confidence on all three also indicates weak
class separation rather than isolated high-confidence mistakes.

## What the model learned versus the intended specification

The model learned strong `news` cues and evidence-heavy `analysis`: it recalled
all 9 news items and 6 of 7 analyses. It also learned some personal/emotional
reaction cues. It did not reliably learn the intended distinction between a
concise evaluation (`hot_take`) and an immediate response (`reaction`), and it
overweighted attribution and quotation formatting as news signals. The model
therefore partially learned the specification but not its most subtle boundary.

## Confidence calibration

Ten fixed-width confidence bins were computed from the 30 real predictions.
Only four bins were populated.

| Confidence bin | Count | Average confidence | Empirical accuracy | Gap |
|---|---:|---:|---:|---:|
| [0.2, 0.3) | 3 | 0.274 | 0.667 | 0.392 |
| [0.3, 0.4) | 15 | 0.356 | 0.533 | 0.178 |
| [0.4, 0.5) | 6 | 0.438 | 0.667 | 0.229 |
| [0.5, 0.6) | 6 | 0.534 | 1.000 | 0.466 |

- Expected calibration error: **0.267**
- Multiclass Brier score: **0.586**
- Mean confidence: 0.427 for correct predictions and 0.344 for errors

Observed accuracy exceeded average confidence in every populated bin, so the
model was underconfident on this test set. With only 30 observations, these
bins are noisy and should not be used to fit a calibration transform.

Generated files:

- `artifacts/calibration_results.csv`
- `artifacts/calibration_curve.png`
- `artifacts/error_analysis.json`

## Gradio interface

Install dependencies and run:

```bash
python -m pip install -r requirements.txt
python app.py
```

The app loads `model/`, accepts an NBA post, and displays the predicted label,
confidence, and all four class probabilities. The prediction function was
tested directly against exported example 67 without launching a server; it
reproduced `analysis` with confidence 0.388 and four probabilities summing to
one. No public hosting URL is claimed.

## Inter-annotator reliability

`data/second_annotator_template.csv` contains a reproducible, blinded,
stratified sample of 32 items, eight per class. Every `second_label` remains
blank. Inter-annotator reliability is **incomplete** until a genuine independent
person labels at least 30 examples. AI labels are not independent human labels,
so no agreement or Cohen's kappa is reported.

## Limitations and future improvements

- The dataset has only 200 English-language examples and the test set has 30.
- Topics and writing styles are concentrated in a limited r/nba time window.
- Several examples from the same event can introduce topic leakage even though
  exact examples do not cross splits.
- Primary-purpose labels are subjective, especially for evidence-bearing takes,
  quoted reactions, and sarcastic one-liners.
- Confidence findings are unstable with only 30 test observations.
- Future work should collect more independently annotated boundary cases,
  record thread/event groups for group-aware splitting, target short hot takes,
  adjudicate disagreements, and compare additional compact encoders.

## Specification reflection

The project meets the functional goal: a reproducible four-class dataset,
locked evaluation, honest baseline comparison, exported per-example
probabilities, systematic errors, calibration, and a working local interface.
It does not meet a stronger goal of beating the baseline: Groq retains higher
macro F1. The failed initial experiment is retained because it demonstrates why
training-step-aware hyperparameters matter on small datasets.

## AI usage disclosure

AI tools assisted with code structure, notebook repair, executable checks,
documentation drafting, and summarizing computed artifacts. Metrics in this
README were independently recomputed from the exported CSVs; no metric,
prediction, confidence, or confusion count was invented. AI output was not
treated as independent human annotation. A human must complete the reliability
sample before any inter-annotator claim is made.

## Reproduce checks

```bash
python scripts/validate_dataset.py
python scripts/verify_evaluation.py
python scripts/calibration_analysis.py artifacts/test_predictions.csv
python scripts/error_pattern_analysis.py artifacts/test_predictions.csv
pytest -q
```

See [rubric_checklist.md](rubric_checklist.md) for the final 25-point status.
The demo script is ready, but **the video has not been recorded**.

