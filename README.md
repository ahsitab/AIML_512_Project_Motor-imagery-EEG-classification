# AIML_512_Project_Motor-imagery-EEG-classification

Subject-independent binary EEG motor decoding (**Left fist** vs. **Right fist**) on the **PhysioNet EEG Motor Movement/Imagery Database (EEGMMIDB)** using a **Residual Graph-Fusion Graph Neural Network (`ResidualGraphFusionNet`)** and a leakage-safe fusion ensemble.

- **Kaggle Notebook:** [AIML-512 Project on Kaggle](https://www.kaggle.com/code/asfarhossainsitab/aiml-512-project)
- **GitHub Repository:** [ahsitab/AIML_512_Project_Motor-imagery-EEG-classification](https://github.com/ahsitab/AIML_512_Project_Motor-imagery-EEG-classification)

---

## Project Overview

**Primary Objective:** Improve upon the previously reported **69.46%** subject-independent accuracy benchmark while maintaining strict, leakage-safe subject-level evaluation.

### Key Highlights
- **Real Graph Neural Network:** Built on **masked multi-head graph attention** (`DenseMaskedGraphAttention`) over a 64-channel EEG electrode graph.
- **Physically Grounded Electrode Graph:** Combines 3D standard 10-05 montage proximity (`k=6` nearest neighbors with Gaussian kernel weights) and **13 homologous left/right cross-hemisphere links** (`234` undirected edges across `64` nodes).
- **Residual Graph-Fusion Design:** Preserves a strong 1D temporal CNN branch (`ReferenceCNN`) and adds spatial corrections learned from per-channel spectral/time-domain node features and explicit left-right laterality differences.
- **Leakage-Safe Subject-Wise Evaluation:**
  - `91` development subjects used for tuning, 5-fold `GroupKFold` cross-validation (`0` subject overlap), and ensemble weight selection.
  - `17` reserved holdout subjects (`704` trials) kept completely untouched until final evaluation.
- **Statistical Rigor:** Evaluated with confusion matrices, ROC/PR curves, per-subject accuracy, graph-channel pooling importance, and a 4,000-sample subject-cluster bootstrap.

---

## Repository Structure

```text
.
├── Base_Paper_presentation/
│   ├── 2506.21338v1.pdf
│   └── AGTCNet_Base_Paper_Presentation.pptx
├── Notebook/
│   └── AIML-512_physionet-eeg-mmi-Final-ipynb.ipynb
├── Project Proposal/
│   ├── PhysioNet_EEG_Project_Idea_Presentation_6th November.pptx
│   └── PhysioNet_STGNN_Research_Proposal_6th November.pdf
└── README.md
```

---

## Dataset & Preprocessing

- **Source:** PhysioNet EEG Motor Movement/Imagery Database (EEGMMIDB) via MNE (`eegbci`).
- **Task:** Binary motor-execution classification (**Left fist** vs. **Right fist**) from **runs 3, 7, and 11**.
- **Preprocessing Pipeline:**
  - Common-average reference (CAR)
  - `8–30 Hz` band-pass filter
  - `100 Hz` sampling rate
  - `0–4 s` model window (`400` time steps)
  - `350 µV` peak-to-peak artifact rejection
- **Dataset Summary:**
  - **Subjects:** `108`
  - **Total Trials:** `4,548` (`0` exact duplicates, `0` missing/non-finite values)
  - **Signal Tensor Shape:** `(4548, 64, 400)`
  - **Class Balance:** `2,276` Left fist (`0`) / `2,272` Right fist (`1`)
  - **Split:** `91` development subjects / `17` reserved final-test subjects (`704` trials: `358` Left fist, `346` Right fist)

---

## Feature Engineering & Graph Construction

### 1. EEG Electrode Graph (`64` nodes, `234` undirected edges)
- Coordinates derived from MNE's `standard_1005` montage (`0` fallback channels).
- Weighted adjacency combining `k=6` spatial nearest-neighbor Gaussian kernel distances with `13` homologous left/right electrode pairs:
  `FC5–FC6`, `FC3–FC4`, `FC1–FC2`, `C5–C6`, `C3–C4`, `C1–C2`, `CP5–CP6`, `CP3–CP4`, `CP1–CP2`, `F3–F4`, `F7–F8`, `P3–P4`, `P7–P8`.

### 2. Per-Channel Node Features (`10` features per channel, shape `(4548, 64, 10)`)
- Spectral band power (log-relative): `logrel_mu_8_12`, `logrel_low_beta_12_16`, `logrel_mid_beta_16_20`, `logrel_high_beta_20_24`, `logrel_upper_beta_24_30`
- Time-domain statistics: `log_variance`, `log_rms`, `log_line_length`, `zero_crossing_rate`, `hjorth_mobility`

### 3. Handcrafted Feature Matrix (`810` features)
- Flattened node features (`64 × 10 = 640`)
- Homologous left-minus-right asymmetry differences (`13 × 10 = 130`)
- Global and motor-cortex (`21` `FC*`/`C*`/`CP*` channels) mean & std summaries (`40`)

---

## Model Architecture

1. **Reference 1D-CNN (`166,850` trainable parameters):**
   - 3-block temporal 1D CNN (`96 → 128 → 160` channels with `BatchNorm1d`, `GELU`, `MaxPool1d`, `AdaptiveAvgPool1d`) + MLP classification head.
2. **Proposed Residual Graph-Fusion GNN (`425,766` trainable parameters):**
   - Initializes its temporal backbone from the trained `ReferenceCNN`.
   - Encodes the `10` node features (`graph_dim=96`) and applies 2 layers of `DenseMaskedGraphAttention` (`4` heads, `dropout=0.25`) constrained by the electrode graph mask and edge bias.
   - Aggregates node embeddings via gated attention pooling + explicit signed and absolute left/right pair differences, then adds a learnable scaled residual correction (`learned scale = 0.1169`) to the temporal logits.
3. **Handcrafted Linear Model:**
   - `SimpleImputer(median)` → `StandardScaler` → `SelectKBest(f_classif, k=128)` → balanced `LogisticRegression(C=7.8)`.
4. **Proposed GNN Fusion Ensemble:**
   - Development OOF-optimized probability blend: `0.400 × GNN + 0.060 × Reference 1D-CNN + 0.540 × Handcrafted LR` (decision threshold `0.520`).

---

## Results

### 1. Development 5-Fold Subject-Independent Out-of-Fold (OOF) Results (`91` subjects)

| Model | Accuracy | Balanced Acc | Macro Precision | Macro Recall | Macro-F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Proposed GNN Fusion Ensemble** | **70.73%** | **70.74%** | **0.7076** | **0.7074** | **0.7073** | **0.7695** |
| Proposed Residual Graph Fusion | 68.34% | 68.34% | 0.6834 | 0.6834 | 0.6834 | 0.7386 |
| Reference 1D-CNN | 67.38% | 67.38% | 0.6738 | 0.6738 | 0.6738 | 0.7313 |
| Handcrafted LR | 66.83% | 66.83% | 0.6684 | 0.6683 | 0.6682 | 0.7310 |

### 2. Final Reserved-Subject Holdout Results (`17` unseen subjects, `704` trials)

| Model | Accuracy | Balanced Acc | Macro Precision | Macro Recall | Macro-F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Reference 1D-CNN | 66.48% | 66.40% | 0.6654 | 0.6640 | 0.6638 | 0.7226 |
| Proposed Residual Graph Fusion | 66.19% | 66.13% | 0.6622 | 0.6613 | 0.6612 | 0.7239 |
| **Proposed GNN Fusion Ensemble** | **70.45%** | **70.41%** | **0.7047** | **0.7041** | **0.7041** | **0.7492** |

### 3. Benchmark & Statistical Summary
- **Previous Reported Benchmark Accuracy:** `69.46%`
- **Proposed Final Holdout Accuracy:** **`70.45%`** (**+0.99 percentage points** vs. previous benchmark; **+3.98 percentage points** vs. same-holdout Reference 1D-CNN)
- **Benchmark Exceeded:** **Yes**
- **Paired Subject-Cluster Bootstrap (4,000 resamples):** **+3.98 pp** mean difference over Reference 1D-CNN (**95% CI: `[+1.50, +6.50] pp`**), entirely above zero.
- **Holdout Classification Report (Proposed GNN Fusion Ensemble):**
  - `Left fist`: Precision `0.7016`, Recall `0.7291`, F1 `0.7151` (`358` trials)
  - `Right fist`: Precision `0.7078`, Recall `0.6792`, F1 `0.6932` (`346` trials)

---

## How to Run

1. Open [`Notebook/AIML-512_physionet-eeg-mmi-Final-ipynb.ipynb`](Notebook/AIML-512_physionet-eeg-mmi-Final-ipynb.ipynb) in Kaggle, Google Colab, or a local Jupyter environment with a GPU runtime (tested on Python `3.12.13`, PyTorch `2.10.0+cu128`, MNE `1.12.1`).
2. Attach the PhysioNet EEGMMIDB dataset (or keep `AUTO_DOWNLOAD = True` so MNE downloads EEGBCI automatically when internet access is enabled).
3. Run **Restart & Run All** to reproduce preprocessing, 5-fold subject-independent CV, final model training, holdout evaluation, and saved artifacts (`models/`, `tables/`, `figures/`).
