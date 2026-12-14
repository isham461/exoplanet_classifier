# NASA Kepler Exoplanet Classifier

A supervised binary classification pipeline built from scratch on NASA's Kepler Object of Interest (KOI) catalog (`cumulative.csv`, 9,564 observations) to distinguish `CONFIRMED` exoplanets (`1`) from `FALSE POSITIVE` signals (`0`) and rank 2,248 unconfirmed `CANDIDATE` targets by predicted planet probability.

---

## Project Overview

NASA's Kepler space telescope identified thousands of transit-like signals, each recorded in the Kepler Object of Interest (KOI) catalog with stellar and planetary physical parameters alongside disposition labels (`CONFIRMED`, `FALSE POSITIVE`, `CANDIDATE`).

This project builds an end-to-end, leak-free scikit-learn pipeline that:
1. Cleans the KOI catalog by removing identifiers, empty columns, and internal NASA vetting/score columns that would leak the target.
2. Isolates the 2,248 unconfirmed `CANDIDATE` rows prior to modeling.
3. Trains and compares `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier` using 5-fold stratified cross-validation.
4. Tunes `HistGradientBoostingClassifier` with `GridSearchCV` (achieving `0.99` ROC-AUC and `95.08%` accuracy on the held-out test set).
5. Verifies physical interpretability via permutation feature importance and exports ranked probability predictions for all 2,248 unconfirmed candidates to `ranked_exoplanet_candidates.csv`.

---

## Leakage Prevention & Preprocessing

To ensure the classifier learns genuine astrophysical and transit signal patterns rather than post-hoc NASA vetting flags:

- **Identifier & Empty Columns Removed:** `rowid`, `kepid`, `kepoi_name`, `kepler_name`, `koi_tce_delivname`, and 100%-empty error columns `koi_teq_err1`, `koi_teq_err2`.
- **Target Leakage Columns Stripped:** NASA internal vetting dispositions, scores, and false-positive flags (`koi_pdisposition`, `koi_score`, `koi_fpflag_nt`, `koi_fpflag_ss`, `koi_fpflag_co`, `koi_fpflag_ec`) are dropped prior to splitting.
- **Candidate Isolation:** All `CANDIDATE` rows (2,248 observations) are separated before encoding the binary target (`CONFIRMED` -> `1`, `FALSE POSITIVE` -> `0`), leaving 7,316 labeled observations for training and testing.
- **Stratified Train-Test Split:** 80/20 split (`stratify=y`, `random_state=42`) preserving class balance across train and test sets.
- **Leak-Free Preprocessing `Pipeline`:** Missing values are imputed with `SimpleImputer(strategy='median')` and features are scaled with `StandardScaler()` inside a scikit-learn `Pipeline`, ensuring statistics are fit strictly on training folds.

---

## Exploratory Data Analysis

![Planet Radius vs. Orbital Period](assets/eda_radius_vs_period.png)

On a log-log scale of estimated planet radius (`koi_prad`, Earth radii) versus orbital period (`koi_period`, days):
- **Confirmed exoplanets** are concentrated primarily between **1–10 Earth radii** and **2–200 day** orbital periods.
- **False positives** (frequently eclipsing binaries or background blends) extend heavily into **30–100+ Earth radii** across short and long periods.
- There is **dense class overlap** in the **0.5–3 Earth-radii** regime, motivating non-linear tree-based models capable of combining multiple transit, stellar, and error features.

---

## Model Comparison & Tuning

Three classifiers were evaluated on the training set using **5-fold `StratifiedKFold`** cross-validation (`roc_auc`, `f1`, `precision`, `recall`):

- **`LogisticRegression`** (`max_iter=1000`): Baseline model achieving **0.9672** test ROC-AUC (`90.71%` accuracy).
- **`RandomForestClassifier`** (`n_estimators=200`): Strong non-linear ensemble benchmark.
- **`HistGradientBoostingClassifier`**: Best-performing model family, selected for hyperparameter tuning.

Hyperparameter tuning via **`GridSearchCV`** (5-fold `StratifiedKFold`, scoring=`roc_auc`) searched over `learning_rate`, `max_leaf_nodes`, and `min_samples_leaf`, reaching a best cross-validated ROC-AUC of **0.9864** with:
- `clf__learning_rate`: `0.1`
- `clf__max_leaf_nodes`: `63`
- `clf__min_samples_leaf`: `40`

---

## Test-Set Performance

![Confusion Matrix and ROC Curve](assets/test_evaluation_cm_roc.png)

Evaluated on the held-out test set of **1,464 objects**:

| Metric | Score |
| :--- | :--- |
| **Accuracy** | **95.08%** (1,392 / 1,464) |
| **Planet Precision (`1`)** | **93.68%** |
| **Planet Recall (`1`)** | **90.41%** |
| **Planet F1-Score (`1`)** | **92.02%** |
| **ROC-AUC** | **0.99** |

**Confusion Matrix Breakdown:**
- **True Negatives (False Positive correctly rejected):** `977`
- **True Positives (Confirmed Planet correctly identified):** `415`
- **False Positives:** `28`
- **False Negatives:** `44`

---

## Feature Interpretability

![Permutation Feature Importance](assets/permutation_importance.png)

Permutation importance on the held-out test set (measured by drop in ROC-AUC over 10 repeats) confirms that the tuned `HistGradientBoostingClassifier` relies on genuine physical and observational signal drivers rather than leaked metadata. Top features include:
- `koi_prad` (estimated planetary radius)
- `koi_duration_err1` (transit duration uncertainty)
- `koi_period` (orbital period)
- `koi_steff_err1` (stellar effective temperature uncertainty)
- `koi_impact` (sky-projected impact parameter)
- `koi_model_snr` (transit signal-to-noise ratio)

---

## Unconfirmed Candidate Ranking

![Candidate Probability Distribution](assets/candidate_probabilities.png)

The tuned pipeline was applied to all **2,248** unconfirmed `CANDIDATE` targets in the KOI catalog, producing a strongly bimodal probability distribution:
- **High-Confidence Planet Leads (`Prob >= 0.90`):** `553` candidates
- **Likely False Alarms (`Prob < 0.10`):** `1,158` candidates

All candidates are sorted in descending order of predicted planet probability and exported to [`ranked_exoplanet_candidates.csv`](ranked_exoplanet_candidates.csv).

---

## Project Structure

```text
.
├── assets/
│   ├── candidate_probabilities.png
│   ├── eda_radius_vs_period.png
│   ├── permutation_importance.png
│   └── test_evaluation_cm_roc.png
├── .gitignore
├── README.md
├── exoplanet_classifier.ipynb
├── ranked_exoplanet_candidates.csv
└── requirements.txt
```

---

## Setup & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/isham461/exoplanet_classifier.git
   cd exoplanet_classifier
   ```

2. **Download the dataset:**
   Download `cumulative.csv` from Kaggle ([`nasa/kepler-exoplanet-search-results`](https://www.kaggle.com/datasets/nasa/kepler-exoplanet-search-results)) and place it in the project root directory.

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the notebook:**
   Open and run `exoplanet_classifier.ipynb` in JupyterLab, Jupyter Notebook, or VS Code.
