# Final Rubric Checklist

1. [x] Project overview and task are stated.
2. [x] r/nba community reasoning is explained.
3. [x] Four precise label definitions are provided.
4. [x] Two real dataset examples are provided per label.
5. [x] Dataset source and schema are documented.
6. [x] Annotation process and primary-purpose rule are documented.
7. [x] Row count, validation, and label distribution are reported.
8. [x] At least three genuine annotation edge cases are discussed.
9. [x] Stratified train/validation/test counts are documented.
10. [x] Base model and Google Colab T4 platform are documented.
11. [x] Corrected hyperparameters and their reasoning are documented.
12. [x] Exact Groq baseline prompt is included.
13. [x] Initial failed experiment is retained honestly.
14. [x] Corrected experiment metrics are reported from real artifacts.
15. [x] Groq baseline metrics and 30/30 parse coverage are reported.
16. [x] Baseline and fine-tuned per-class metrics are compared.
17. [x] Fine-tuned confusion matrix is provided as image and Markdown.
18. [x] At least three real errors include confidence and boundary analysis.
19. [x] Five real sample classifications include confidence.
20. [x] One correct classification is explained.
21. [x] Learned behavior is compared with the intended specification.
22. [x] Systematic directional errors are counted from all predictions.
23. [x] Confidence calibration includes bins, gaps, ECE, and a curve.
24. [x] Gradio interface instructions, limitations, and future work are present.
25. [x] Specification reflection, reproducibility, and truthful AI disclosure are present.

## Stretch and completion status

- **Confidence calibration:** Complete. `calibration_results.csv` and
  `calibration_curve.png` were generated from 30 real predictions; ECE is
  0.267.
- **Error pattern analysis:** Complete. `error_analysis.json` confirms
  `hot_take → reaction` is the strongest directional error with 3 cases.
- **Deployed interface:** The Gradio interface is implemented and locally
  tested with the real model. No public hosting deployment or URL is claimed.
- **Inter-annotator reliability:** Incomplete by design. The 32-item blinded
  template is ready, but all `second_label` cells are blank and no independent
  human agreement statistic is claimed.
- **Demo video:** Not recorded.

