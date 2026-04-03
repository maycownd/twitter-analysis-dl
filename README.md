twitter-analysis-dl
==============================

Twitter sentiment analysis with practical NLP modeling and diagnostics.

## What is improved

This repository now includes a full, reproducible workflow to:

1. Build a cleaned train/validation/test dataset from raw tweet files (CSV/JSON/JSONL).
2. Train **multiple models** (Logistic Regression, Linear SVM, Naive Bayes, MLP).
3. Automatically select the best model by validation macro-F1.
4. Score new data and evaluate labeled test data.
5. Generate analysis plots (validation leaderboard + confusion matrix).

## Quickstart

### 1) Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 2) Build processed data

```bash
python src/data/make_dataset.py data/raw/tweets.csv data/processed \
  --text-column text --label-column sentiment
```

Outputs:
- `data/processed/train.csv`
- `data/processed/validation.csv`
- `data/processed/test.csv`
- `data/processed/dataset_clean.csv`

### 3) Train and compare models

```bash
python src/models/train_model.py \
  data/processed/train.csv \
  data/processed/validation.csv \
  models
```

Outputs:
- `models/best_model.joblib`
- `models/validation_metrics.csv`
- `models/best_model_validation_report.txt`
- `models/training_metadata.json`

### 4) Predict test set

```bash
python src/models/predict_model.py \
  models/best_model.joblib \
  data/processed/test.csv \
  models/test_predictions.csv
```

### 5) Generate visual diagnostics

```bash
python src/visualization/visualize.py \
  models/validation_metrics.csv \
  models/test_predictions.csv \
  reports/figures
```

Outputs:
- `reports/figures/validation_leaderboard.png`
- `reports/figures/confusion_matrix.png`

## Project Organization

    ├── LICENSE
    ├── Makefile
    ├── README.md
    ├── data
    │   ├── external
    │   ├── interim
    │   ├── processed
    │   └── raw
    ├── docs
    ├── models
    ├── notebooks
    ├── reports
    │   └── figures
    ├── requirements.txt
    ├── setup.py
    └── src
        ├── data
        │   └── make_dataset.py
        ├── features
        │   └── build_features.py
        ├── models
        │   ├── build_model.py
        │   ├── predict_model.py
        │   └── train_model.py
        ├── utils
        │   ├── model_utils.py
        │   └── twitter_utils.py
        └── visualization
            └── visualize.py

--------

<p><small>Project based on the <a target="_blank" href="https://drivendata.github.io/cookiecutter-data-science/">cookiecutter data science project template</a>. #cookiecutterdatascience</small></p>
