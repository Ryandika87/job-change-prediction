# Job Change Prediction for Training Participants

A Streamlit web app that predicts whether a training participant intends to change jobs
(`ingin_pindah_kerja`: 1 = yes, 0 = no). Built as the final project for
Bengkel Koding Data Science, Universitas Dian Nuswantoro (2026/2027).

**Live app:** `https://<your-app>.streamlit.app`

## Overview

Knowing which participants are likely to look for a new job helps the training provider
reduce recruitment cost, plan courses, and group participants. The app takes a
participant's profile as raw input, applies the same cleaning and preprocessing used in
training, and returns the predicted probability of a job change.

## Dataset

- Source: [Prediksi Keinginan Pindah Kerja (Kaggle)](https://www.kaggle.com/datasets/muhaldo/prediksi-pindah-kerja)
- 25,000 records, 27 columns; target: `ingin_pindah_kerja`
- Class ratio about 3:1 (stay : change), handled with class weights
- `sudah_ajukan_resign` and `akses_lamaran_linkedin` are excluded to prevent data leakage

## Model

Nine models were compared: three model types (Logistic Regression, Random Forest, and a
Voting ensemble of Logistic Regression, Decision Tree, and KNN) across three scenarios
(direct, with preprocessing, and with hyperparameter tuning). Tuning used stratified
5-fold cross-validation with F1-score as the metric.

| Tuned model | Test F1 | Train–test F1 gap | Tuned parameters |
|---|---|---|---|
| **Logistic Regression** (selected) | 0.653 | −0.001 | 2 |
| Random Forest | 0.662 | 0.022 | 7 |
| Voting (LR + DT + KNN) | 0.666 | 0.220 | 7 |

**Logistic Regression** (`C=10`, `class_weight={0: 1, 1: 2}`) was selected. Its F1-score
is within 0.015 of the other models, it shows no overfitting, and it is the simplest model
to explain and maintain.

Test-set performance of the selected model:

| Accuracy | Precision | Recall | F1-score |
|---|---|---|---|
| 0.813 | 0.608 | 0.705 | 0.653 |

The deployed pipeline chains three steps, so the app accepts raw form input:

1. **Cleaning** (`pembersihan.py`): normalizes text, converts placeholders and sentinel
   values to missing, parses ranges such as `10-49` and `>20`, and maps education levels
   to an ordinal scale.
2. **Preprocessing**: median imputation with missing-value indicators and standard scaling
   for numeric features; constant imputation and one-hot encoding for categorical features.
3. **Classifier**: tuned Logistic Regression.

## Key findings

Permutation importance identifies job satisfaction score, city development index, and
salary increase percentage as the strongest predictors. Participants who want to change
jobs tend to report lower job satisfaction, come from cities with a lower development
index, and receive smaller salary increases.

## App features

- **Prediction**: a 22-field form grouped by personal background, work experience,
  job and salary, and training activity; returns the probability and predicted class.
- **Key factors**: feature importance chart of the deployed model.
- **About the model**: model selection rationale, test metrics, and best parameters.

## Repository structure

```
├── app.py                      # Streamlit application
├── pembersihan.py              # Data cleaning function used inside the pipeline
├── model_pindah_kerja.joblib   # Trained pipeline with metadata
├── requirements.txt            # Pinned dependencies matching the training environment
├── flame.png                   # App favicon
└── .streamlit/config.toml      # App theme
```

## Deployment

The app is deployed on [Streamlit Community Cloud](https://share.streamlit.io) with
`app.py` as the main file. `requirements.txt` pins the library versions used to train the
model; select the same Python version as the training environment under
**Advanced settings** so the model loads correctly.

## Tech stack

Python, pandas, NumPy, scikit-learn, joblib, Streamlit
