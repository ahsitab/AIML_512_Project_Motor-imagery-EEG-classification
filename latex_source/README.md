# EEG Motor-Execution Manuscript — Final Layout Revision

## Deliverables
- `main.pdf` — final 16-page IEEE Access-style report.
- `main.tex` — complete editable LaTeX source.
- `ieeeaccess.cls` — local IEEEtran-based compatibility wrapper.
- `figures/` — all figures embedded in the manuscript, including the updated methodology and SPGT architecture diagrams, the all-model comparison, the four-panel model-family chart, confusion matrices, bootstrap intervals, and robustness results.
- `figures/traditional_models_results.png`, `figures/graph_models_results.png`, `figures/transformer_models_results.png`, and `figures/proposed_model_results.png` — original individual charts retained as source assets; the paper presents them together in a four-panel figure.
- `methodology_flowchart.drawio` and `spgt_architecture.drawio` — editable diagrams.net source diagrams.
- `source_notebook/eeg-spgt-robust-updated(1).ipynb` — updated notebook supplied as the source for the reported metrics.
- `generate_result_charts.py` — script to regenerate the model-family charts and the composite panel.
- `RESULTS_SOURCE_NOTE.md` — model-family results and interpretation notes.
- `VALIDATION_NOTES.txt` — final build and layout checks.

## Layout changes in this revision
1. Removed the former Figure 9 ROC/PR graphic. Numerical ROC-AUC and PR-AUC results remain in the text and tables.
2. Merged the former Table V (five-fold development results) and Table VI (reserved-subject holdout results) into one combined Table V. Development and holdout values now appear side by side.
3. Consolidated the traditional, graph, Transformer-related, and proposed-model result charts into one four-panel figure, keeping each model family separately identifiable.
4. Reflowed the surrounding text and figures, tightened float spacing, and removed unnecessary float barriers to reduce sparse pages.
5. Recompiled the manuscript to 16 pages.

## Compile
From this folder:
```bash
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

## Author information
- Asfar Hossain Sitab — Student ID: 2026-2-74-008 — ahsitab111@gmail.com
- Parmita Hossain Simia — Student ID: 2026-2-74-009 — simiahossain31@gmail.com
- Department of Computer Science and Engineering, East West University, Dhaka, Bangladesh

## Appendix structure
- Appendix A — Corruption Protocol and Stress-Test Definitions
- Appendix B — Model Configurations and Reproducibility Notes
- Appendix C — Locked Inference Procedure

## Template and research notes
The included `ieeeaccess.cls` is a local IEEEtran-based compatibility wrapper, not the official IEEE-distributed IEEE Access class. Replace it with the current official IEEE Access template before journal submission.

The updated notebook's saved execution outputs and its final markdown validation note contain a provenance conflict. The report explicitly flags this issue and treats the saved results as requiring a clean Restart & Run All and independent confirmation. The 17-participant holdout was also inspected in an earlier project iteration, so it is retrospective rather than a pristine confirmatory test set.
