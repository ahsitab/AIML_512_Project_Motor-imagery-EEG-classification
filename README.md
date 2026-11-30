# AIML_512_Project_Motor-imagery-EEG-classification

**Subject-Independent 64-Channel EEG Motor Execution Decoding: Residual Graph Fusion Versus Temporal and Power-Based Models**

- **Authors:** Asfar Hossain Sitab & Parmita Hossain Simia *(Department of Computer Science and Engineering, East West University, Dhaka, Bangladesh)*
- **Kaggle Notebook:** [AIML-512 Project on Kaggle](https://www.kaggle.com/code/asfarhossainsitab/aiml-512-project)
- **GitHub Repository:** [ahsitab/AIML_512_Project_Motor-imagery-EEG-classification](https://github.com/ahsitab/AIML_512_Project_Motor-imagery-EEG-classification)
- **Updated Paper (PDF):** [EEG_Motor_Execution_Updated_Paper.pdf](latex_source/EEG_Motor_Execution_Updated_Paper.pdf)
- **LaTeX Source:** [`latex_source/`](latex_source/)

---

## Project Overview

This study investigates **subject-independent binary EEG motor execution decoding** (**Left fist** vs. **Right fist**) using **4,548 trials** from **108 participants** in the 64-channel **PhysioNet EEG Motor Movement/Imagery Database (EEGMMIDB)**.

We formulate a **Residual Graph Fusion Network** that warm-starts a temporal 1D-CNN (`Reference 1D-CNN`), learns a spatial correction through **masked electrode-level graph attention**, and explicitly incorporates **interhemispheric laterality differences**. Its probabilities are combined with the reference CNN and a handcrafted logistic regression pipeline using development-selected weights (`Proposed GNN Fusion Ensemble`).

To rigorously test whether graph-based corrections outperform strong non-graph baselines under the **exact same participant-disjoint protocol**, the expanded benchmark evaluates **10 models**—including shallow log-power pooling (`Shallow Power CNN`), deep/multi-scale CNNs, compact depthwise-separable CNNs, bidirectional LSTM with attention, and standalone electrode GCN/GAT models.

### Key Findings
- **Residual Graph Fusion vs. Reference 1D-CNN:** Residual Graph Fusion improves 5-fold subject-disjoint development accuracy from **66.10% ± 2.00%** to **67.54% ± 1.25%**, and reserved holdout accuracy from **67.47%** to **68.61%**.
- **Three-Branch Ensemble:** The `Proposed GNN Fusion Ensemble` reaches **69.51%** pooled out-of-fold (OOF) accuracy and **69.89%** reserved-subject holdout accuracy (**macro-F1: 0.6982**, **ROC-AUC: 0.7495**), outperforming the `Reference 1D-CNN` by **+2.41 percentage points** (paired subject-cluster bootstrap mean **+2.44 pp**, 95% CI: **`[+0.27, +4.68] pp`**).
- **Power-Sensitive Baseline Leads Overall:** Under the identical participant-disjoint split, a **`Shallow Power CNN`** (learned temporal/spatial filters + squaring + log-power pooling) achieves the highest accuracy in both development (**74.61% ± 1.77%**, **AUC 0.8345**) and reserved holdout (**73.72%**, **AUC 0.8268**) with only **66,914** parameters (~6.36× fewer than the 425,766-parameter Residual Graph Fusion network).

---

## Repository Structure

```text
.
├── Base_Paper_presentation/
│   ├── 2506.21338v1.pdf
│   └── AGTCNet_Base_Paper_Presentation.pptx
├── Notebook/
│   ├── AIML-512_physionet-eeg-mmi-Final-ipynb.ipynb
│   └── AIML-512_physionet-eeg-mmi-Updated.ipynb
├── Project Proposal/
│   ├── PhysioNet_EEG_Project_Idea_Presentation_6th November.pptx
│   └── PhysioNet_STGNN_Research_Proposal_6th November.pdf
├── latex_source/
│   ├── EEG_Motor_Execution_Updated_Paper.pdf
│   ├── main.tex
│   ├── supplement.tex
│   ├── tables.tex
│   ├── references.tex
│   ├── Makefile
│   ├── make_tables_figures.py
│   ├── data/
│   └── figures/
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
| **Signal Tensor** | `4,548 × 64 × 400` (`2,276` Left fist / `2,272` Right fist) |
| **Node Feature Tensor** | `4,548 × 64 × 10` (band-power & time-domain node features) |
| **Participant Split** | **Development:** `91` subjects (`3,844` trials; 5-fold `GroupKFold`, `0` subject overlap)<br>**Reserved Holdout:** `17` unseen subjects (`704` trials: `358` Left / `346` Right) |

---

## Evaluated Models

| Model | Main Representation | Trainable Parameters | Fixed Final Epochs |
| :--- | :--- | :---: | :---: |
| **Shallow Power CNN** | Learned temporal/spatial filters, squaring, log-power pooling | 66,914 | 30 |
| **Deep Temporal CNN** | Four temporal convolution/pooling blocks | 259,266 | 19 |
| **Proposed GNN Fusion Ensemble** | Development-selected blend of Residual Graph Fusion, Reference 1D-CNN & Handcrafted LR | — | — |
| **Proposed Residual Graph Fusion** | Temporal 1D-CNN + 2-layer masked graph attention + interhemispheric laterality correction | 425,766 | 9 |
| **BiLSTM Attention** | Two bidirectional LSTM layers with attention pooling | 166,275 | 30 |
| **Compact EEG CNN** | Depthwise spatial and separable temporal convolution | 5,426 | 22 |
| **Reference 1D-CNN** | 3-block temporal 1D convolutions with implicit cross-channel mixing | 166,850 | 11 |
| **Multi-scale CNN** | Parallel multi-scale temporal kernels and global pooling | 195,138 | 18 |
| **Electrode GCN** | Fixed symmetric normalized adjacency (`k=6` + homologous links), node features & electrode identity | 21,314 | 11 |
| **Electrode GAT** | 4-head masked graph attention, node features & electrode identity | 79,554 | 14 |
| **Handcrafted LR** | `810` features (`640` node + `130` laterality + `40` global/motor stats) → `128` selected → Logistic Regression | — | — |

---

## Results

### 1. Reserved-Subject Holdout Results (`17` unseen subjects, `n = 704` trials)

Sorted by measured holdout accuracy:

| Model | Accuracy (%) | Balanced Acc (%) | Macro-P | Macro-R | Macro-F1 | ROC-AUC | Correct / 704 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shallow Power CNN** | **73.72** | **73.65** | **0.7385** | **0.7365** | **0.7364** | **0.8268** | **519** |
| Deep Temporal CNN | 70.60 | 70.51 | 0.7074 | 0.7051 | 0.7049 | 0.7635 | 497 |
| **Proposed GNN Fusion Ensemble** | **69.89** | **69.82** | **0.6994** | **0.6982** | **0.6982** | **0.7495** | **492** |
| Proposed Residual Graph Fusion | 68.61 | 68.52 | 0.6873 | 0.6852 | 0.6849 | 0.7181 | 483 |
| BiLSTM Attention | 68.18 | 68.25 | 0.6834 | 0.6825 | 0.6816 | 0.7436 | 480 |
| Compact EEG CNN | 68.04 | 67.97 | 0.6811 | 0.6797 | 0.6795 | 0.7166 | 479 |
| Reference 1D-CNN | 67.47 | 67.38 | 0.6761 | 0.6738 | 0.6733 | 0.7221 | 475 |
| Multi-scale CNN | 65.91 | 65.60 | 0.6806 | 0.6560 | 0.6459 | 0.7259 | 464 |
| Electrode GCN | 64.06 | 64.00 | 0.6408 | 0.6400 | 0.6398 | 0.6817 | 451 |
| Electrode GAT | 61.08 | 61.01 | 0.6109 | 0.6101 | 0.6097 | 0.6647 | 430 |

### 2. Five-Fold Subject-Disjoint Development Results (`91` subjects, Mean ± SD)

| Model | Accuracy (%) | Macro-F1 | ROC-AUC |
| :--- | :---: | :---: | :---: |
| **Shallow Power CNN** | **74.61 ± 1.77** | **0.7457 ± 0.0177** | **0.8345 ± 0.0186** |
| Multi-scale CNN | 68.08 ± 2.33 | 0.6784 ± 0.0236 | 0.7290 ± 0.0323 |
| Deep Temporal CNN | 67.61 ± 1.96 | 0.6722 ± 0.0204 | 0.7439 ± 0.0331 |
| **Proposed Residual Graph Fusion** | **67.54 ± 1.25** | **0.6727 ± 0.0097** | **0.7300 ± 0.0252** |
| Reference 1D-CNN | 66.10 ± 2.00 | 0.6562 ± 0.0192 | 0.7231 ± 0.0294 |
| Compact EEG CNN | 65.89 ± 3.70 | 0.6563 ± 0.0392 | 0.7055 ± 0.0365 |
| BiLSTM Attention | 65.72 ± 2.22 | 0.6559 ± 0.0232 | 0.7225 ± 0.0348 |
| Electrode GCN | 61.45 ± 1.92 | 0.6108 ± 0.0220 | 0.6682 ± 0.0181 |
| Electrode GAT | 60.44 ± 3.47 | 0.6019 ± 0.0375 | 0.6459 ± 0.0306 |

### 3. Pooled Development OOF Evaluation (Core Models & Ensemble)

| Model | Accuracy (%) | Balanced Acc (%) | Macro-P | Macro-R | Macro-F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Reference 1D-CNN | 66.10 | 66.11 | 0.6614 | 0.6611 | 0.6609 | 0.7090 |
| Proposed Residual Graph Fusion | 67.53 | 67.54 | 0.6754 | 0.6754 | 0.6753 | 0.7205 |
| Handcrafted LR | 66.83 | 66.83 | 0.6684 | 0.6683 | 0.6682 | 0.7310 |
| **Proposed GNN Fusion Ensemble** | **69.51** | **69.51** | **0.6953** | **0.6951** | **0.6951** | **0.7586** |

### 4. Class-Level Holdout Report (`Proposed GNN Fusion Ensemble`)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Left fist | 0.6921 | 0.7346 | 0.7127 | 358 |
| Right fist | 0.7068 | 0.6618 | 0.6836 | 346 |
| **Macro avg.** | **0.6994** | **0.6982** | **0.6982** | **704** |
| **Weighted avg.** | **0.6993** | **0.6989** | **0.6984** | **704** |

- **Paired Subject-Cluster Bootstrap (4,000 draws, Ensemble vs. Reference 1D-CNN):** Mean gain **+2.44 pp** (**95% CI: `[+0.27, +4.68] pp`**); `9` of `17` holdout subjects improved, `4` tied, `4` declined.

---

## How to Reproduce

### 1. Run the Updated Notebook
1. Open [`Notebook/AIML-512_physionet-eeg-mmi-Updated.ipynb`](Notebook/AIML-512_physionet-eeg-mmi-Updated.ipynb) on Kaggle, Google Colab, or a local GPU Jupyter environment (Python `3.12`, PyTorch, MNE).
2. Attach the PhysioNet EEGMMIDB dataset or enable `AUTO_DOWNLOAD = True` for MNE's EEGBCI downloader.
3. Execute **Restart & Run All** to reproduce preprocessing, 5-fold subject-disjoint CV, all 10 model evaluations, and exported tables/figures.

### 2. Compile the LaTeX Paper
```bash
cd latex_source
python make_tables_figures.py   # Regenerate summary CSVs, tables.tex, and PDF plots
make                            # Compiles main.tex and supplement.tex via latexmk
```
