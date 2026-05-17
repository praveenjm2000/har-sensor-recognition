# Human Activity Recognition from Sensor Data

Classifies smartphone inertial sensor data (accelerometer + gyroscope) into 6 physical
activities using the UCI HAR dataset. The project covers full exploratory analysis,
model screening, hyperparameter optimisation, and statistical validation.

## Results

| Model | Train F1 | Test F1 |
|-------|----------|---------|
| Naive Bayes | — | ~0.77 |
| LDA | — | ~0.89 |
| Logistic Regression (C=1) | — | ~0.95 |
| Random Forest (n=200) | — | ~0.93 |
| **LinearSVM (C=0.1)** | — | **~0.96** |
| Naïve LSTM baseline | — | ~0.80 |

Best model: **LinearSVM**, ~16 percentage points above the LSTM baseline.

## Analysis Pipeline

### Part 1 — Exploratory Analysis (tough cases)

- **Class distribution**: train/test count balance and per-subject activity mix
- **T-SNE** (n=2000, PCA-50 pre-reduction): reveals two macro-clusters (dynamic vs static)
  with WALK_UP/WALK_DOWN and SIT/STAND as the key overlap pairs
- **PCA**: confirms ~90% variance in ≤20 components, justifying linear classifiers
- **Feature discriminability**: F-statistic ranking of top-20 features — time-domain body
  acceleration statistics dominate
- **Transition analysis**: activity transition matrix per subject — SIT↔STAND and
  WALK_UP↔WALK_DOWN are the most frequent ambiguous transitions

### Part 2 — Model Training & HPO

- 5-fold stratified cross-validation to screen 5 model families
- HPO sweeps:
  - RandomForest: `n_estimators` in [10, 30, 50, 100, 200]
  - Logistic Regression: `C` in [0.01, 0.1, 1.0, 10.0]
  - LinearSVM: `C` in [0.01, 0.1, 1.0, 10.0]
- Learning curves (5%→100% training data) to confirm convergence

### Part 3 — Evaluation & Statistical Tests

- Confusion matrix with per-class breakdown
- **McNemar's test**: best model vs all others on test set
- **Wilcoxon signed-rank test**: across 5-fold CV scores
- RF feature importance (top 20 Gini features)

## Key Findings

- `LAYING` is near-perfectly classified (distinct gravity vector signature)
- `SITTING` ↔ `STANDING` is the hardest pair — smallest inter-class centroid distance
- `WALKING_UPSTAIRS` ↔ `WALKING_DOWNSTAIRS` overlap due to similar limb motion patterns
- Linear models (SVM, LogReg) generalise better than RF on these engineered features
- All models reach strong performance (~0.93+) with only 30% of the training data

## Dataset

[UCI HAR Dataset on Kaggle](https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones)
— 7,352 train / 2,947 test samples, 561 time & frequency domain features, 6 activity classes.

The train/test split is subject-based (21 train subjects, 9 test subjects) and is kept
as defined by the dataset — no random splitting applied.

## Stack

`Python` · `Scikit-Learn` · `SciPy` · `NumPy` · `Pandas` · `Matplotlib`


## Setup & Run

```bash
pip install -r requirements.txt
```

Download `train.csv` and `test.csv` from the Kaggle link above, then either:

**Option A — Google Colab (recommended)**
Upload `train.csv` and `test.csv` when prompted, then run all cells.

**Option B — Local Jupyter**
```bash
jupyter notebook ML_DM_Project.ipynb
```
Place `train.csv` and `test.csv` in the same directory as the notebook.

## Output Figures

| File | Content |
|------|---------|
| `fig1_class_distribution.png` | Train/test counts, static vs dynamic pie, per-subject mix |
| `fig2_tsne_pca.png` | T-SNE, PCA 2D, scree plot, feature heatmap |
| `fig3_transitions.png` | Activity transition probability matrix |
| `fig4_outliers.png` | Outlier rates, centroid distances, within-class spread |
| `fig5_cv_screening.png` | 5-fold CV model comparison |
| `fig6_hpo.png` | HPO curves for RF, LR, and SVM |
| `fig7_learning_curves.png` | Learning curves for top 3 models |
| `fig8_confusion.png` | Confusion matrix and error analysis |
| `fig9_results.png` | Summary bar chart and RF feature importance |
| `fig10_statistical_tests.png` | McNemar disagreement heatmap, Wilcoxon box plots |
