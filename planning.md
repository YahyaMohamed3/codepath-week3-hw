# TakeMeter Project Plan

## Community and task reasoning

r/nba mixes sourced transactions, statistical arguments, unsupported judgments, and event-driven jokes in the same feed. TakeMeter classifies the *discourse function* of a post or comment rather than whether its basketball claim is correct. This is useful because readers, moderators, and researchers often need to separate reporting from interpretation and emotional response. The current dataset contains 200 r/nba examples with four intentionally balanced labels.

## Label definitions and decision rules

### `analysis`

The author supports or interprets a claim using statistics, comparisons, historical evidence, roster or contract context, examples, or a multi-step argument. A provocative conclusion remains `analysis` when evidence does real argumentative work. A sourced passage can also be analysis when its central function is interpretation rather than merely reporting an update.

Actual examples:

- “[Jeremias Engelmann] No player in the NBA lowers the points that his teammates score more than Jaylen Brown. No player in the NBA lowers the points that his teammates score, while on the court with him, more than Jaylen Brown. He lops off 4 points, per 100, from each of the 4 teammates that share the court with him.”
- “Edwards is 24 and his contract runs another 3 years. LaMelo is 24 and his contract runs another 3 years. Summer 2029 could be a very interesting off-season.”

### `hot_take`

The author makes a strong subjective judgment, ranking, prediction, or sweeping claim with little meaningful support. Questions count when they mainly solicit or imply an opinion. A short evaluative claim is a `hot_take`, not a `reaction`, when its primary function is assessing a player, team, decision, or likely outcome.

Actual examples:

- “Which teams improved their rosters most in 2026 Draft? The Memphis Grizzlies, Washington Wizards, Oklahoma City Thunder, and Sacramento Kings.”
- “Heat now upgrading to a first round exit 👀👀👀.”

### `reaction`

The text centers an immediate emotional, humorous, celebratory, shocked, or personal response to an event. It may mention facts, but it does not develop a broader evaluation or evidence-based case.

Actual examples:

- “WHY THE FUCK ARE THEY DOING THIS.”
- “No way they traded Naz 😭.”

### `news`

The text reports a factual update, transaction, quotation, injury status, draft selection, or sourced development without adding an original argument. Attribution markers such as reporter names and “sources” are strong signals, but attribution alone does not override a passage whose main purpose is analysis.

Actual examples:

- “[Charania] Sources: New York is trading No. 24 to the Los Angeles Lakers for No. 25.”
- “[2026 NBA Draft] #1 Pick: AJ Dybantsa (BYU)”

Decision order for ambiguous items:

1. Identify the text’s primary communicative purpose, not its tone.
2. If it mainly reports a sourced development or quotation, choose `news`.
3. If evidence or structured reasoning supports a conclusion, choose `analysis`.
4. If it evaluates or predicts with limited support, choose `hot_take`.
5. If it mainly expresses emotion, humor, celebration, or personal response, choose `reaction`.

## Genuine edge cases in this CSV

- Dataset index 24 is labeled `hot_take`: the post gives ages and asks how many prime seasons remain. The notes call it borderline analysis, but the facts frame speculative questions rather than support a conclusion.
- Dataset index 35 is labeled `hot_take`: the Jalen Duren contract post includes regular-season and playoff context and emotional language. The notes identify the reaction/hot-take boundary; its primary purpose is a subjective roster judgment.
- Dataset index 39 is labeled `reaction`: Jaylen Brown cites a wins claim while responding to media criticism. Despite a statistic, the annotated function is the player’s immediate reaction.
- Dataset index 95 is labeled `analysis`: a reporter-attributed statement about Naz Reid could look like news, but “a big statement of belief” interprets what the move means.
- Dataset index 123 is labeled `reaction`: it contains a player quotation and therefore resembles news, but the Reddit poster’s speculative interpretation makes the response its center.

These cases should be retained in error analysis because they expose boundaries that keyword-only models will miss.

## Data collection and balancing

The current validated distribution is 47 `analysis`, 46 `hot_take`, 47 `reaction`, and 60 `news`. Future collection will:

1. Sample both posts and comments across game threads, transaction threads, injury updates, analysis posts, and offseason discussion.
2. Record source URL or Reddit identifier, collection date, post/comment type, and event thread when permitted.
3. De-duplicate normalized text before annotation and keep related comments grouped to prevent train/test leakage.
4. Target the minority class first and keep every class below 40% during expansion; the hard validation ceiling remains 70%.
5. Add boundary cases deliberately, especially `analysis` vs `hot_take`, `hot_take` vs `reaction`, and attributed `news` vs attributed `analysis`.
6. Use a written guide, blinded independent annotation on a stratified subset, and adjudication after agreement is measured.
7. Split by source thread or event group when metadata is available, not merely by row, to reduce topical leakage.

## Evaluation metrics and reasoning

- Macro F1 is the primary metric because each class matters and per-class failure should not be hidden by aggregate performance.
- Accuracy is retained for direct comparison with the notebook baseline and because the current test split is near-balanced.
- Per-class precision, recall, and F1 identify which discourse categories fail.
- A confusion matrix identifies boundary pairs such as `analysis`→`hot_take`.
- Expected calibration error and multiclass Brier score evaluate whether confidence values are trustworthy, not only whether the top class is correct.
- Cohen’s kappa and raw agreement quantify independent human label reliability on the stratified sample.

All final metrics must come from the untouched held-out test set. No test examples may be used to revise labels, prompts, or hyperparameters.

## Concrete definition of success

TakeMeter succeeds when all of the following are true:

- Dataset validation passes with no missing text/labels, no duplicate normalized examples, only the four defined labels, and no label above 70%.
- The trained model’s held-out macro F1 and accuracy are reported from exported predictions, with per-class metrics and a confusion matrix.
- The fine-tuned model is compared with the actual zero-shot baseline on the same test examples; the direction and size of the difference are reported without a predeclared claim of improvement.
- Every class has nonzero recall, and no single class is silently ignored.
- The Gradio app loads the exported model and returns a label, confidence, and all four probabilities.
- A second human independently labels at least 30 blinded, stratified examples; agreement is reported only after that occurs.
- Calibration and error analyses are generated from real per-example predictions.

## AI Tool Plan

AI tools may help draft code, tests, documentation structure, and candidate annotation rules. They must not be treated as an independent human annotator. Every generated change is reviewed against the CSV and executable tests. Secrets must use environment variables and must never appear in repository files or reports. Model metrics, sample predictions, and demo claims will be copied only from saved notebook artifacts. The project will disclose where AI assisted and where human judgment or execution was required.

## Four stretch features

1. **Interactive Gradio demo:** `app.py` will load `model/`, accept an NBA post, and show the predicted label, confidence, and full probability distribution. It currently presents a clear pending-model message.
2. **Calibration analysis:** `scripts/calibration_analysis.py` will consume exported test probabilities, calculate expected calibration error and multiclass Brier score, and save a reliability diagram.
3. **Error-pattern analysis:** `scripts/error_pattern_analysis.py` will rank real confusion pairs and export high-confidence mistakes for qualitative review.
4. **Inter-annotator reliability:** a reproducible 32-item stratified, label-blinded template is prepared. `scripts/compute_inter_annotator.py` will calculate raw agreement and Cohen’s kappa only after an independent second human fills every `second_label`.

