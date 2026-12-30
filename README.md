# CMP6202 — Stock-Up vs. Top-Up Store-Receipt Classification (`dunnhumby`)

**Module:** CMP6202 — Artificial Intelligence and Machine Learning (Birmingham City University)  
**Repository:** [`cmp6202-24560026`](https://github.com/khaingok/cmp6202-24560026)  
**Main Notebook:** [`cmp6202_stockup_v4.ipynb`](cmp6202_stockup_v4.ipynb)

> [!IMPORTANT]
> ### Required Dataset (Download Before Running)
> Raw CSV files are **not included** in this repository due to GitHub file size limits (>100 MB) and dataset licensing terms. Download the dataset directly from Kaggle:
>
> **Kaggle Dataset URL:** **[https://www.kaggle.com/datasets/frtgnn/dunnhumby-the-complete-journey](https://www.kaggle.com/datasets/frtgnn/dunnhumby-the-complete-journey)**  
> *(Dunnhumby – The Complete Journey, uploaded by Firat Gonen on Kaggle; Accessed: 30 December 2026)*
>
> - **Required CSV files (5):** `transaction_data.csv`, `product.csv`, `campaign_desc.csv`, `campaign_table.csv`, `hh_demographic.csv`

---

## Data License & Attribution

- **Dataset:** *Dunnhumby – The Complete Journey* (originally produced by **dunnhumby**; uploaded by **Firat Gonen** on Kaggle)
- **Source URL:** **[https://www.kaggle.com/datasets/frtgnn/dunnhumby-the-complete-journey](https://www.kaggle.com/datasets/frtgnn/dunnhumby-the-complete-journey)** *(Accessed: 30 December 2026)*
- **Governing Licences:**
  - **Database structure:** Open Data Commons **Open Database License (ODbL v1.0)**
  - **Database contents:** Open Data Commons **Database Contents License (DbCL v1.0)**
- **Academic Use Statement:** Raw dataset files are not redistributed in this repository. This dataset is used strictly for academic coursework at **Birmingham City University (BCU, CMP6202)** with full attribution to the original data creator (dunnhumby) and Kaggle uploader (Firat Gonen).
- **BCU Harvard Citation:**  
  dunnhumby (n.d.) *Dunnhumby – The Complete Journey* (uploaded by Firat Gonen). [dataset] Available at: https://www.kaggle.com/datasets/frtgnn/dunnhumby-the-complete-journey [Accessed 30 December 2026].

---

## 1. Project Overview

This repository contains the reproducible Google Colab / Jupyter notebook for a balanced (~50/50) **supervised binary classification** task on supermarket receipt history:

- **Task:** Predict upon store arrival whether a household's store receipt (`basket_id`) will be a **Stock-Up trip** (Class `1`: receipt spend > training-set median of **$19.25**) or a **Top-Up trip** (Class `0`: receipt spend <= **$19.25**).
- **Target Audience:** Supermarket Retail Analytics & CRM Manager (supporting Loyalty Marketing for entry-time/app offers and Store Operations for checkout capacity planning).
- **Leakage Controls:**
  - **Household-disjoint split (60 / 20 / 20, `SEED = 42`):** No `household_key` appears in more than one split (`Train` 1,431 hh / `Val` 477 hh / `Test` 478 hh).
  - **Train-only label cutoff & preprocessing:** The `$19.25` spend threshold, imputers, scalers, and `OneHotEncoder` are fitted strictly on training data inside scikit-learn `Pipeline` objects.
  - **Arrival-time features only (`118` features):** Zero target-receipt items, quantities, prices, discounts, or departments are used; all historical statistics use strict `shift(1)` prior receipts and pass an automated **20-row leakage self-test** in Section 4.
- **Models Evaluated (5 families + 3 simple non-ML rules + random baseline):**
  1. Logistic Regression
  2. Gaussian Naive Bayes
  3. Random Forest
  4. HistGradientBoosting
  5. XGBoost *(selected on Validation PR-AUC)*

---

## 2. Repository Contents

```text
cmp6202-24560026/
├── cmp6202_stockup_v4.ipynb   # Main reproducible notebook (25 cells: 13 markdown, 12 code)
├── README.md                  # Dataset licence, setup, and execution guide (this file)
└── outputs_stockup_v4/        # Generated automatically when run (9 CSV tables + 4 PNG figures)
```

---

## 3. Dataset Setup

1. Open the highlighted Kaggle dataset page:  
   **[https://www.kaggle.com/datasets/frtgnn/dunnhumby-the-complete-journey](https://www.kaggle.com/datasets/frtgnn/dunnhumby-the-complete-journey)**
2. Click **Download** (free Kaggle account required) and unzip the archive.
3. Confirm the extracted folder contains these **5 required CSV files**:
   - `transaction_data.csv`
   - `product.csv`
   - `campaign_desc.csv`
   - `campaign_table.csv`
   - `hh_demographic.csv`

The notebook automatically checks these paths in order (Section 1, `candidate_dirs`):
1. `/content/drive/MyDrive/CMP6202_ML_Report/data/dunnhumby/` *(Google Colab + Google Drive)*
2. `datasets/new/dunnhumby/` *(same folder as the notebook — also works in Colab session storage at `/content/datasets/new/dunnhumby/`)*
3. `../datasets/new/dunnhumby/`
4. `../../datasets/new/dunnhumby/`

---

## 4. How to Run the Notebook

### Option A: Google Colab (Recommended — Matches Reported Environment)

1. Upload the 5 extracted CSV files to your Google Drive at:
   ```text
   MyDrive/CMP6202_ML_Report/data/dunnhumby/
   ```
2. Open **[Google Colab](https://colab.research.google.com/)** and load the notebook directly from GitHub:
   - Go to **File -> Open notebook -> GitHub**, paste `https://github.com/khaingok/cmp6202-24560026`, and select `cmp6202_stockup_v4.ipynb`.
   - Or open directly via: [Open in Google Colab](https://colab.research.google.com/github/khaingok/cmp6202-24560026/blob/main/cmp6202_stockup_v4.ipynb)
3. Select a standard **CPU** runtime (**Runtime -> Change runtime type -> CPU**). All required libraries (`numpy`, `pandas`, `matplotlib`, `scikit-learn`, `xgboost`) are pre-installed on Colab.
4. Run **Sections 1 to 8c** (allow Google Drive access when prompted in Section 1):
   - By default, `RUN_TEST = False` keeps the held-out test set locked while reviewing data quality, EDA, ablation, 5-fold `GroupKFold` CV, validation metrics, feature importance, and segment error analysis.
5. **Unlock the final test evaluation (Sections 9a & 9b):**
   - In **Section 1**, change `RUN_TEST = False` to `RUN_TEST = True`.
   - Re-run **Section 1** *(or set `RUN_TEST = True` in memory)* and run **Sections 9a and 9b** once to produce the Train / Validation / Test comparison tables, 1,000-draw household-grouped bootstrap 95% confidence intervals, final test PR curve/confusion matrix, and run metadata.
   - *(Tip: For a single end-to-end reproduction run from top to bottom, set `RUN_TEST = True` in Section 1 before clicking **Runtime -> Run all**.)*

### Option B: Local Machine (Jupyter Notebook / JupyterLab / VS Code)

1. Clone this repository and enter the folder:
   ```bash
   git clone https://github.com/khaingok/cmp6202-24560026.git
   cd cmp6202-24560026
   ```
2. Create a Python 3.10+ environment and install dependencies:
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate

   pip install numpy pandas matplotlib scikit-learn xgboost jupyter
   ```
3. Place the 5 Kaggle CSV files into `datasets/new/dunnhumby/`:
   ```text
   cmp6202-24560026/
   └── datasets/
       └── new/
           └── dunnhumby/
               ├── transaction_data.csv
               ├── product.csv
               ├── campaign_desc.csv
               ├── campaign_table.csv
               └── hh_demographic.csv
   ```
4. Launch Jupyter and open `cmp6202_stockup_v4.ipynb`:
   ```bash
   jupyter notebook cmp6202_stockup_v4.ipynb
   ```
5. Follow steps 4–5 from Option A (`google.colab.drive.mount` is skipped automatically outside Colab).

---

## 5. Configuration Flags & Runtime Notes

All experiment controls live in **Section 1 (`Setup & Configuration`)**:

| Flag | Default | Purpose |
|---|---:|---|
| `SEED` | `42` | Fixes household split, model seeds, permutation importance, and bootstrap draws |
| `MIN_PRIOR` | `10` | Minimum prior receipts per household so past shopping habits exist |
| `MAX_PER_HH` | `100` | Caps evaluation to up to the last 100 eligible receipts per household (`155,760` rows total) |
| `LOCKED_THR` | `0.50` | Decision threshold for balanced (~50/50) binary classification |
| `RUN_TUNING` | `True` | Runs a 3-fold `GroupKFold` `RandomizedSearchCV` check on `X_train` (set `False` to skip and save time; the 5 final models use fixed `X_train`-tuned hyperparameters) |
| `RUN_TEST` | `False` | Locks Sections 9a–9b by default to prevent accidental test peeking; flip to `True` once to evaluate on `test_df` |

- **Verified Environment (28 Dec 2026):** Google Colab `CPU`, `scikit-learn 1.6.1`, `pandas 2.2.3`, `numpy 2.4.6`.
- **Expected Runtime:** Approximately **24 minutes** on Google Colab CPU for the 5-model 5-fold cross-validation and training loop (`LR` 26.4s, `GNB` 15.7s, `RF` 836.4s, `HGB` 323.5s, `XGB` 227.5s), plus a few minutes for feature engineering, ablation, optional `RUN_TUNING`, and 1,000-draw test bootstrap.

---

## 6. Notebook Structure & Generated Outputs

Outputs are saved automatically to `outputs_stockup_v4/` (or `MyDrive/CMP6202_ML_Report/outputs_stockup_v4/` when running from Google Drive):

| Section | Description | Output File(s) Generated |
|---|---|---|
| **1. Setup & Config** | Imports, flags, automatic `DATA_DIR` / `OUTPUT_DIR` detection | — |
| **2. Load & Audit** | Cleans `quantity <= 0` (`0.56%`), aggregates to `275,889` store receipts | `data_quality_audit.csv` |
| **3. Split & Label** | 60/20/20 household split (`SEED = 42`) and train-only `$19.25` cutoff | — |
| **4. Feature Engineering** | Builds `118` arrival-time/past features + passes 20-row leakage self-test | — |
| **5. EDA (`train_df` only)** | Spend distribution, 7-day cycle, checkout hour, and visit-gap plots | `eda_stockup.png` |
| **6. Baselines & Ablation** | Random + 3 simple rules; 5-stage progressive feature ablation on `X_val` | `v4_val_ablation.csv` |
| **7. 5-Model CV & Val** | 5-fold `GroupKFold` CV (`X_train`) + validation evaluation (`thr = 0.50`) | `v4_val_5models.csv` |
| **8a. Val Curves & CM** | Validation PR curves, ROC curves, and winning confusion matrix | `v4_val_curves_cm.png` |
| **8b. Feature Importance** | 5-group permutation importance + top-15 individual XGBoost features | `v4_val_group_importance.csv`, `v4_val_feature_importance.png` |
| **8c. Error Analysis** | Error breakdown by store familiarity, history length, and demographics | `v4_val_segment_errors.csv` |
| **9a. All-Split Table** *(requires `RUN_TEST=True`)* | Evaluates all 5 models + 3 rules across Train / Val / Test | `v4_all_splits_table.csv`, `v4_gap_summary.csv` |
| **9b. Test CIs & Metadata** *(requires `RUN_TEST=True`)* | 1,000-draw household-grouped bootstrap 95% CIs, final test plot, metadata | `v4_test_bootstrap_cis.csv`, `v4_final_test_pr_cm.png`, `v4_run_metadata.csv` |

---

## 7. Reference Results (Verified Run — Colab CPU, `SEED = 42`, `thr = 0.50`)

- **Dataset splits:** Train `93,869` rows (`1,431` hh, pos `0.5000`) | Val `30,706` rows (`477` hh, pos `0.4842`) | Test `31,185` rows (`478` hh, pos `0.4944`).
- **Primary metric:** Precision-Recall AUC (**PR-AUC**), compared against the test random baseline (**`0.4944`**) and strongest simple rule (`Rule: past_avg_big_rate`, **`0.7106`**).

| Model / Baseline | 5-Fold CV PR-AUC | Val PR-AUC | **Test PR-AUC** | Test ROC-AUC | Test Accuracy | Test Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| **5. XGBoost** *(selected on Val)* | `0.7657 ± 0.0123` | **`0.7690`** | **`0.7643`** | **`0.7736`** | **`0.7004`** | **`0.7004`** |
| 4. HistGradientBoosting | `0.7645 ± 0.0126` | `0.7683` | `0.7631` | `0.7729` | `0.7000` | `0.7000` |
| 3. Random Forest | `0.7597 ± 0.0126` | `0.7638` | `0.7571` | `0.7665` | `0.6938` | `0.6937` |
| 1. Logistic Regression | `0.7507 ± 0.0142` | `0.7525` | `0.7483` | `0.7607` | `0.6904` | `0.6903` |
| 2. Gaussian Naive Bayes | `0.6917 ± 0.0146` | `0.6963` | `0.6878` | `0.7261` | `0.6608` | `0.6579` |
| Rule: `past_avg_big_rate` | — | `0.7152` | `0.7106` | `0.7271` | `0.6618` | `0.6617` |
| Random Baseline (positive rate) | — | `0.4842` | `0.4944` | `0.5000` | — | — |

- **Final `5. XGBoost` Test 95% Household-Bootstrap CIs (`478` hh, `1,000` draws):**
  - Test PR-AUC: **`0.7643`** (`95% CI [0.7428, 0.7843]`, **`1.55x`** random baseline)
  - Lift over `Rule: past_avg_big_rate`: **`+0.0538`** (`95% CI [+0.0475, +0.0614]`)
  - Lift over `Rule: past_avg_spend`: **`+0.0716`** (`95% CI [+0.0613, +0.0835]`)
