# Robust Subject-Independent EEG Motor-Execution Decoding With Shallow Power–Graph–Transformer Fusion and Covariance-Aware Ensembling

*(Repository: `AIML_512_Project_Motor-imagery-EEG-classification`)*

- **Authors:** Asfar Hossain Sitab (`2026-2-74-008`) & Parmita Hossain Simia (`2026-2-74-009`)
- **Affiliation:** Department of Computer Science and Engineering, East West University, Dhaka, Bangladesh
- **Kaggle Notebooks:**
  - **Updated (SPGT Robust):** [EEG SPGT Robust Updated on Kaggle](https://www.kaggle.com/code/asfarhossainsitab/eeg-spgt-robust-updated)
  - **Previous (Residual Graph Fusion):** [AIML-512 Project on Kaggle](https://www.kaggle.com/code/asfarhossainsitab/aiml-512-project)
- **GitHub Repository:** [ahsitab/AIML_512_Project_Motor-imagery-EEG-classification](https://github.com/ahsitab/AIML_512_Project_Motor-imagery-EEG-classification)
- **Expanded IEEE Access Report (PDF):** [EEG_Motor_Execution_Expanded_IEEE_Access_Report.pdf](EEG_Motor_Execution_Expanded_IEEE_Access_Report.pdf)
- **LaTeX Source & Assets:** [`latex_source/`](latex_source/) (including [main.pdf](latex_source/main.pdf) and [main.tex](latex_source/main.tex))

---

## Project Overview

This project investigates **subject-independent binary EEG motor-execution decoding** (**Left fist** vs. **Right fist**) on **4,548 accepted trials** from **108 participants** in the 64-channel **PhysioNet EEG Motor Movement/Imagery Database (EEGMMIDB)**.

We introduce a **Shallow Power–Graph–Transformer (SPGT)** neural architecture that combines:
1. **Multi-Scale Square–Log-Power Temporal Filtering:** Three temporal filter scales with full-channel spatial projections, squaring, and compression into 16 log-power tokens.
2. **Compact Temporal Transformer:** A two-layer Transformer operating over the 16 learned log-power tokens.
3. **Geometry-Constrained Electrode Graph Attention:** Masked graph attention over the 64-channel montage graph with **13 homologous left–right electrode pairs** and explicit signed interhemispheric contrasts.

A development-only **Covariance-Aware Probability Ensemble (`Proposed SPGT Robust Ensemble`)** further blends **SPGT** (`0.3924`), **Shallow Power CNN** (`0.4192`), **XGBoost spectral + covariance** (`0.0609`), **Tangent-space logistic regression** (`0.1275`), and a standalone **EEG Transformer** (`~0.0`).

### Key Highlights
- **Ensemble Holdout Performance:** Achieves **77.70%** accuracy (`547 / 704` correct), **0.7764** macro-F1, **0.8505** ROC-AUC, and **0.8388** PR-AUC on the reserved 17-participant set (and **76.77%** pooled OOF accuracy in development).
- **Baseline & Ablation Findings:**
  - `Proposed SPGT Robust Ensemble` exceeds the strongest newly retrained standalone baseline (`Shallow Power CNN`, **75.28%**) by **+2.41 percentage points** (`17` trials), though the paired participant-cluster bootstrap interval (`[-0.71, +5.29] pp`, 3,000 draws) crosses zero.
  - Standalone `Proposed SPGT` achieves **75.60% ± 1.88%** mean 5-fold development accuracy and **73.72%** holdout accuracy (`0.8103` ROC-AUC).
  - Removing the Transformer branch drops holdout accuracy to **72.02%** (`-1.70 pp`), while removing the graph branch yields **74.15%** clean holdout accuracy (`+0.43 pp`).
- **Simulated Corruption Robustness:** Under synthetic noise, channel loss, temporal shift, gain drift, and temporal masking stress tests, the ensemble maintains **74.35%** mean corrupted accuracy (`69.18%` worst-condition, `-3.35 pp` mean drop) compared to **71.99%** for `Shallow Power CNN` and **71.88%** for standalone `SPGT`.
- **Probability Quality:** The ensemble achieves the lowest holdout log-loss (**0.4849**) and Brier score (**0.1573**).
- **Provenance & Protocol Note:** As documented in the report, the 17-participant holdout was previously inspected in an earlier project iteration, and the saved notebook contains a provenance conflict between its logged metrics and final markdown note; results are reported transparently as saved outputs pending a clean external rerun.

---

## Repository Structure

```text
.
├── Base_Paper_presentation/
│   ├── 2506.21338v1.pdf
│   └── AGTCNet_Base_Paper_Presentation.pptx
├── Notebook/
│   ├── AIML-512_physionet-eeg-mmi-Final-ipynb.ipynb
│   ├── AIML-512_physionet-eeg-mmi-Updated.ipynb
│   └── EEG_SPGT_Architecture.drawio
├── Project Proposal/
│   ├── PhysioNet_EEG_Project_Idea_Presentation_6th November.pptx
│   └── PhysioNet_STGNN_Research_Proposal_6th November.pdf
├── latex_source/
│   ├── main.tex
│   ├── main.pdf
│   ├── ieeeaccess.cls
│   ├── generate_result_charts.py
│   ├── methodology_flowchart.drawio
│   ├── spgt_architecture.drawio
│   ├── README.md
│   ├── RESULTS_SOURCE_NOTE.md
│   ├── VALIDATION_NOTES.txt
│   ├── data/
│   ├── figures/
│   └── source_notebook/
├── EEG_Motor_Execution_Expanded_IEEE_Access_Report.pdf
└── README.md
```

---

## Dataset & Preprocessing

| Item | Specification |
| :--- | :--- |
| **Dataset** | PhysioNet EEGMMIDB v1.0.0 (`109` requested / `108` retained subjects) |
| **Task & Runs** | Binary Motor Execution: Left fist (`T1`) vs. Right fist (`T2`), runs `3, 7, 11` |
| **Channels / Sampling** | `64` EEG channels (`standard_1005` montage) / `100 Hz` (Fourier resampled from `160 Hz`) |
| **Preprocessing** | Common-average reference (CAR), `8–30 Hz` IIR band-pass filter, full-epoch demeaning |
| **Epoch / Model Window** | `[-1, 4)` s extracted; `[0, 4)` s (`400` samples) used for modeling |
| **Artifact Rejection** | Peak-to-peak `> 350 µV` or non-finite values rejected (`0` non-finite, `0` exact duplicates) |
| **Dataset Counts** | `4,548` trials (`2,276` Left fist / `2,272` Right fist) |
| **Participant Split** | **Development:** `91` subjects (`3,844` trials; 5-fold `GroupKFold`, `0` overlap)<br>**Reserved Holdout:** `17` subjects (`704` trials: `358` Left / `346` Right) |

---

## Results

### 1. Reserved-Subject Holdout Results (`17` participants, `n = 704` trials)

| Model | Acc. (%) | Bal. Acc. (%) | Macro-F1 | ROC-AUC | PR-AUC | Correct / 704 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Proposed SPGT robust ensemble** | **77.70** | **77.64** | **0.7764** | **0.8505** | **0.8388** | **547** |
| Shallow Power CNN | 75.28 | 75.22 | 0.7523 | 0.8307 | 0.8306 | 530 |
| SPGT without graph | 74.15 | 74.00 | 0.7389 | 0.8002 | 0.7936 | 522 |
| **Proposed SPGT neural** | **73.72** | **73.67** | **0.7368** | **0.8103** | **0.7758** | **519** |
| SPGT without Transformer | 72.02 | 72.03 | 0.7202 | 0.7991 | 0.7746 | 507 |
| XGBoost spectral + covariance | 70.88 | 70.83 | 0.7082 | 0.7844 | 0.7849 | 499 |
| Tangent-space logistic regression | 67.90 | 67.89 | 0.6789 | 0.7374 | 0.7221 | 478 |
| Compact EEG CNN | 67.76 | 67.84 | 0.6771 | 0.7324 | 0.7205 | 477 |
| Multi-scale CNN | 67.22 | 67.22 | 0.6714 | 0.7237 | 0.7069 | 473 |
| Deep Temporal CNN | 67.19 | 67.28 | 0.6713 | 0.7390 | 0.7184 | 473 |
| BiLSTM Attention | 67.19 | 67.08 | 0.6701 | 0.7249 | 0.7009 | 473 |
| LSTM | 66.48 | 66.62 | 0.6631 | 0.7066 | 0.6764 | 468 |
| Handcrafted logistic regression | 66.05 | 66.05 | 0.6605 | 0.7081 | 0.6782 | 465 |
| Legacy Residual GNN (retrained) | 66.05 | 65.94 | 0.6584 | 0.7083 | 0.6817 | 465 |
| Reference 1D-CNN | 62.64 | 62.34 | 0.6130 | 0.6874 | 0.6732 | 441 |
| Electrode GCN | 61.22 | 61.24 | 0.6122 | 0.6737 | 0.6525 | 431 |
| EEG Transformer | 59.38 | 59.16 | 0.5864 | 0.6280 | 0.6079 | 418 |
| Electrode GAT | 59.23 | 59.11 | 0.5896 | 0.6542 | 0.6454 | 417 |

### 2. Five-Fold Participant-Grouped Development Results (`91` subjects, Mean ± SD)

| Model | Accuracy (%) | Macro-F1 | ROC-AUC |
| :--- | :---: | :---: | :---: |
| **Proposed SPGT neural** (`268,668` params) | **75.60 ± 1.88** | **0.7551 ± 0.0186** | 0.8345 ± 0.0168 |
| SPGT without graph | 75.37 ± 2.09 | 0.7535 ± 0.0209 | 0.8299 ± 0.0277 |
| Shallow Power CNN (`66,914` params) | 75.29 ± 1.56 | 0.7522 ± 0.0162 | **0.8404 ± 0.0120** |
| SPGT without Transformer | 75.10 ± 2.50 | 0.7505 ± 0.0253 | 0.8282 ± 0.0250 |
| XGBoost spectral + covariance | 68.45 ± 3.18 | 0.6841 ± 0.0319 | 0.7594 ± 0.0338 |
| Reference 1D-CNN | 68.12 ± 3.34 | 0.6771 ± 0.0353 | 0.7412 ± 0.0426 |
| Legacy Residual GNN (retrained) | 68.09 ± 3.68 | 0.6762 ± 0.0383 | 0.7372 ± 0.0405 |
| Compact EEG CNN | 67.85 ± 2.26 | 0.6772 ± 0.0241 | 0.7313 ± 0.0268 |
| Multi-scale CNN | 67.80 ± 2.74 | 0.6750 ± 0.0279 | 0.7340 ± 0.0316 |
| Deep Temporal CNN | 67.67 ± 3.46 | 0.6752 ± 0.0361 | 0.7358 ± 0.0497 |
| LSTM | 67.66 ± 1.10 | 0.6743 ± 0.0108 | 0.7462 ± 0.0301 |
| BiLSTM Attention | 67.00 ± 2.08 | 0.6680 ± 0.0223 | 0.7345 ± 0.0219 |
| Handcrafted logistic regression | 66.91 ± 1.52 | 0.6687 ± 0.0156 | 0.7296 ± 0.0191 |
| Tangent-space logistic regression | 65.09 ± 1.00 | 0.6495 ± 0.0108 | 0.7074 ± 0.0204 |
| Electrode GCN | 63.90 ± 1.73 | 0.6371 ± 0.0165 | 0.6897 ± 0.0247 |
| Electrode GAT | 60.02 ± 2.49 | 0.5884 ± 0.0389 | 0.6437 ± 0.0238 |
| EEG Transformer | 59.86 ± 2.01 | 0.5962 ± 0.0207 | 0.6352 ± 0.0247 |

*(Pooled development OOF accuracy for `Proposed SPGT robust ensemble`: **76.77%**, ROC-AUC **0.8574**.)*

### 3. Model-Family Breakdown

#### Traditional Machine-Learning Models
| Model | Dev. Accuracy (%) | Holdout Accuracy (%) | Macro-F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost spectral + covariance** | **68.45 ± 3.18** | **70.88** | **0.7082** | **0.7844** |
| Tangent-space logistic regression | 65.09 ± 1.00 | 67.90 | 0.6789 | 0.7374 |
| Handcrafted logistic regression | 66.91 ± 1.52 | 66.05 | 0.6605 | 0.7081 |

#### Standalone Graph-Based Baselines
| Graph Model | Dev. Accuracy (%) | Holdout Accuracy (%) | Macro-F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Legacy Residual GNN (retrained)** | **68.09 ± 3.68** | **66.05** | **0.6584** | **0.7083** |
| Electrode GCN | 63.90 ± 1.73 | 61.22 | 0.6122 | 0.6737 |
| Electrode GAT | 60.02 ± 2.49 | 59.23 | 0.5896 | 0.6542 |

#### Transformer-Related Models & SPGT Ablations
| Model / Configuration | Dev. Accuracy (%) | Holdout Accuracy (%) | Macro-F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Complete SPGT neural model** | **75.60 ± 1.88** | 73.72 | 0.7368 | **0.8103** |
| SPGT without graph | 75.37 ± 2.09 | **74.15** | **0.7389** | 0.8002 |
| SPGT without Transformer | 75.10 ± 2.50 | 72.02 | 0.7202 | 0.7991 |
| Standalone EEG Transformer | 59.86 ± 2.01 | 59.38 | 0.5864 | 0.6280 |

### 4. Class-Wise Holdout Metrics & Probability Quality

#### Class-Wise Holdout Performance (`n = 704`: 358 Left fist, 346 Right fist)
| Model | Class | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: |
| **SPGT robust ensemble** | Left fist | **0.7638** | **0.8128** | **0.7876** |
| **SPGT robust ensemble** | Right fist | **0.7926** | **0.7399** | **0.7653** |
| Shallow Power CNN | Left fist | 0.7421 | 0.7877 | 0.7642 |
| Shallow Power CNN | Right fist | 0.7654 | 0.7168 | 0.7403 |
| SPGT neural | Left fist | 0.7307 | 0.7654 | 0.7476 |
| SPGT neural | Right fist | 0.7447 | 0.7081 | 0.7259 |

#### Holdout Probability Quality & Simulated Corruption Robustness
| Model | Holdout Log-Loss (↓) | Holdout Brier Score (↓) | Mean Corrupted Acc. (%) |
| :--- | :---: | :---: | :---: |
| **Proposed SPGT robust ensemble** | **0.4849** | **0.1573** | **74.35** |
| Shallow Power CNN | 0.5077 | 0.1680 | 71.99 |
| SPGT without graph | 0.6361 | 0.1968 | 71.95 |
| Proposed SPGT neural | 0.6428 | 0.1901 | 71.88 |
| XGBoost spectral + covariance | 0.5554 | 0.1885 | — |

---

## How to Reproduce

### 1. Run the Notebook
Open [`latex_source/source_notebook/eeg-spgt-robust-updated(1).ipynb`](latex_source/source_notebook/eeg-spgt-robust-updated(1).ipynb) (or [`Notebook/AIML-512_physionet-eeg-mmi-Updated.ipynb`](Notebook/AIML-512_physionet-eeg-mmi-Updated.ipynb)) in Kaggle, Google Colab, or a local GPU Jupyter environment and run **Restart & Run All**.

### 2. Compile the IEEE Access LaTeX Report
```bash
cd latex_source
python generate_result_charts.py
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
