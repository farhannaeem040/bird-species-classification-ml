# Bird Species Classification from Skeletal Measurements

A multi-class machine-learning project that predicts a bird's ecological group from ten morphometric bone measurements. Random Forest, Support Vector Machine and Multi-Layer Perceptron classifiers are tuned with stratified cross-validation and grid search, then compared on a held-out test set.

## Overview

Given length and width measurements for five bones — humerus, ulna, femur, tibiotarsus and tarsometatarsus — the task is to classify each bird into one of six ecological groups:

| Code | Group |
|---|---|
| `SW` | Swimming Birds |
| `W`  | Wading Birds |
| `T`  | Terrestrial Birds |
| `R`  | Raptors |
| `P`  | Scansorial Birds |
| `SO` | Singing Birds |

The notebook implements the full workflow end-to-end: exploratory data analysis, preprocessing pipelines, hyperparameter tuning, evaluation and final model selection.

## Objectives

- Carry out a structured exploratory data analysis (class distribution, class-wise boxplots, correlation heatmap, missing-value audit).
- Build reproducible preprocessing pipelines using `Pipeline` and `ColumnTransformer`.
- Tune three model families with `GridSearchCV` and stratified k-fold cross-validation.
- Evaluate each tuned model on a held-out test set using metrics suited to multi-class, imbalanced data.
- Select the model that generalises best, rather than the one with the highest training score.

## Technologies Used

- Python 3
- Jupyter Notebook
- pandas, NumPy
- scikit-learn — `Pipeline`, `ColumnTransformer`, `GridSearchCV`, `StratifiedKFold`, `RandomForestClassifier`, `SVC`, `MLPClassifier`
- Matplotlib, Seaborn

## Project Structure

```
bird-species-classification-ml/
├── bird_classification.ipynb   # Main notebook (EDA → modelling → evaluation)
├── bird.csv                    # Bird bone measurement dataset
├── README.md
└── .gitignore
```

The dataset contains 11 numeric features (`huml`, `humw`, `ulnal`, `ulnaw`, `feml`, `femw`, `tibl`, `tibw`, `tarl`, `tarw`, plus an `id` column) and a categorical target `type`. The notebook drops `id`, imputes missing numeric values with the per-class median, and stratifies every split on the target.

## Installation

```bash
git clone https://github.com/farhannaeem040/bird-species-classification-ml.git
cd bird-species-classification-ml

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

pip install numpy pandas scikit-learn matplotlib seaborn jupyter
```

## Usage

```bash
jupyter lab        # or: jupyter notebook
```

Open `bird_classification.ipynb` and run the cells top to bottom. The notebook expects `bird.csv` in the same directory.

The notebook is organised into the following stages:

1. Library imports and data loading
2. Exploratory data analysis — class distribution, class-wise boxplots, correlation heatmap, missing-value checks
3. Train/test split (80/20, stratified, `random_state=123`)
4. Random Forest pipeline with `GridSearchCV` over `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`
5. SVM pipeline (`log1p` + `StandardScaler` + `SVC`) with grid search over `C`, `kernel`, `gamma`
6. MLP pipeline with grid search over hidden layer sizes, learning rate, regularisation, activation and solver
7. Test-set evaluation, overfitting diagnostics and final model comparison

## Implementation Details

- **Preprocessing.** All numeric features pass through a `ColumnTransformer`. The Random Forest pipeline applies median imputation only. The SVM and MLP pipelines additionally apply a `log1p` transformation followed by `StandardScaler`, since both models are sensitive to feature scale and skew.
- **Cross-validation.** A 5-fold `StratifiedKFold` (shuffled, `random_state=123`) is used inside `GridSearchCV` to preserve class balance across folds.
- **Scoring.** `f1_macro` is used as the tuning metric — appropriate for the multi-class, imbalanced setting where every ecological group matters equally.
- **Evaluation.** Each tuned model is evaluated on the held-out test set with a classification report, confusion matrix and one-vs-rest ROC curves. A separate diagnostic compares mean train and validation scores from the grid search to flag overfitting.
- **Class imbalance.** SVM uses `class_weight="balanced"`. The MLP relies on the loss function alone; the stratified split and macro-averaged metric mitigate imbalance at evaluation time.
- **Reproducibility.** A fixed `random_state=123` is used for the split, the CV splitter and every estimator.

## Results

The notebook produces, per model:

- The best-parameter set selected by `GridSearchCV`.
- Mean cross-validation `f1_macro` (train vs. validation) to inspect overfitting.
- A classification report and confusion matrix on the test set.
- One-vs-rest ROC curves and macro-averaged AUC.

A final markdown section compares the three models and selects the one that generalises best. Specific metric values are not reproduced in this README — re-run the notebook to obtain them under your environment.

## Notes and Limitations

- The dataset is small (a few hundred rows) and imbalanced across the six classes, which limits the absolute performance achievable and increases run-to-run variance.
- Hyperparameter grids are deliberately modest to keep runtime reasonable; widening them may yield further gains.
- The notebook is self-contained and does not export trained models to disk.

## Author

**Farhan Mohammad Naeem** — MSc coursework project, *Foundations of Machine Learning*.
