# Model-family results extracted from the updated EEG notebook

Evaluation set: 704 trials from 17 reserved participants. Development results are five-fold GroupKFold participant-grouped mean ± sample standard deviation. The ensemble's pooled OOF accuracy is a development selection statistic, not a mean fold estimate.

## Traditional machine-learning models

| Model | Development accuracy (%) | Holdout accuracy (%) | Macro-F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| XGBoost spectral + covariance | 68.45 ± 3.18 | 70.88 | 0.7082 | 0.7844 |
| Tangent-space logistic regression | 65.09 ± 1.00 | 67.90 | 0.6789 | 0.7374 |
| Handcrafted logistic regression | 66.91 ± 1.52 | 66.05 | 0.6605 | 0.7081 |

## Graph-based baselines

| Model | Development accuracy (%) | Holdout accuracy (%) | Macro-F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Legacy Residual GNN (retrained) | 68.09 ± 3.68 | 66.05 | 0.6584 | 0.7083 |
| Electrode GCN | 63.90 ± 1.73 | 61.22 | 0.6122 | 0.6737 |
| Electrode GAT | 60.02 ± 2.49 | 59.23 | 0.5896 | 0.6542 |

## Transformer-related results

| Model / configuration | Development accuracy (%) | Holdout accuracy (%) | Macro-F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Standalone EEG Transformer | 59.86 ± 2.01 | 59.38 | 0.5864 | 0.6280 |
| SPGT without Transformer branch | 75.10 ± 2.50 | 72.02 | 0.7202 | 0.7991 |
| Complete SPGT neural model | 75.60 ± 1.88 | 73.72 | 0.7368 | 0.8103 |

## Proposed model and ablations

| Model | Development accuracy (%) | Holdout accuracy (%) | Macro-F1 | ROC-AUC | Correct / 704 |
|---|---:|---:|---:|---:|---:|
| Proposed SPGT robust ensemble | 76.77* | 77.70 | 0.7764 | 0.8505 | 547 |
| Shallow Power CNN | 75.29 ± 1.56 | 75.28 | 0.7523 | 0.8307 | 530 |
| SPGT without graph | 75.37 ± 2.09 | 74.15 | 0.7389 | 0.8002 | 522 |
| Complete SPGT neural model | 75.60 ± 1.88 | 73.72 | 0.7368 | 0.8103 | 519 |
| SPGT without Transformer | 75.10 ± 2.50 | 72.02 | 0.7202 | 0.7991 | 507 |

`*` The 76.77% ensemble development score is pooled OOF selection performance because fusion weights were optimized on those OOF labels.

## Interpretation cautions
- XGBoost is the strongest standalone traditional model.
- The legacy residual GNN is the strongest standalone graph baseline.
- The standalone EEG Transformer is weak in this run; this must not be confused with the internal Transformer branch in SPGT.
- SPGT without graph scored 74.15%, slightly above the complete SPGT neural model at 73.72%; the graph branch did not improve clean holdout accuracy in this particular comparison.
- The ensemble scored 77.70%, 2.41 percentage points above the shallow CNN, with 17 additional correct trials. The paired participant-cluster bootstrap interval for the accuracy difference was -0.71 to +5.29 percentage points and crossed zero, so superiority is not statistically conclusive.
- The final fusion weights were SPGT 0.3924, shallow CNN 0.4192, XGBoost 0.0609, tangent-space LR 0.1275, and standalone Transformer approximately zero.
- The 17-participant holdout had been inspected in an earlier project iteration, so it is retrospective rather than a pristine confirmatory cohort.
- The notebook execution output reports `quick_check: false` and saved full EEG metrics, while its final markdown cell says actual EEG accuracy was not measured and only a reduced synthetic run was validated. This provenance conflict remains unresolved and must be checked by a clean Restart & Run All before journal submission.


## Final manuscript layout note
The former development Table V and holdout Table VI are consolidated into one combined Table V in the final PDF. The four model-family result charts are presented as panels (a)–(d) in a single composite figure. The former Figure 9 graphic has been removed; numerical ROC-AUC and PR-AUC results remain in the report.
