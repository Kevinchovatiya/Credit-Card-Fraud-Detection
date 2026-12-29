# Credit Card Fraud Detection

Machine learning project that detects fraudulent credit card transactions in a highly imbalanced dataset. It uses SMOTE to balance the training data and compares Logistic Regression with Random Forest.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)

## Problem

Fraud is very rare compared with genuine transactions. A model that labels everything "legitimate" would be over 99% accurate and still catch no fraud, so this project looks at precision, recall, F1-score, the confusion matrix and ROC-AUC rather than accuracy alone.

## Dataset

[Credit Card Fraud Detection (Kaggle, ULB)](https://www.kaggle.com/mlg-ulb/creditcardfraud)

| Detail | Value |
|---|---|
| Transactions | 284,807 |
| Fraud cases | 492 (about 0.172%) |
| Features | `Time`, `Amount`, `V1`–`V28` (PCA-transformed for confidentiality) |
| Target | `Class` (0 = legitimate, 1 = fraud) |

The dataset is not included in this repository because of its size.

## Workflow

1. Load the data and explore the class distribution
2. Standardize `Time` and `Amount`
3. Split into 70% training and 30% testing (stratified)
4. Apply SMOTE to the training set only
5. Train Logistic Regression and Random Forest (100 trees)
6. Evaluate and compare both models
7. Plot the top 10 important features

## Getting Started

```bash
git clone https://github.com/Kevinchovatiya/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
pip install -r requirements.txt
```

Download `creditcard.csv` from Kaggle, place it in the project folder, then run:

```bash
python fraud_detection.py
```

## Output

Metrics are printed in the terminal, and these plots are saved in the project folder:

- `class_distribution.png`
- `confusion_matrix_Logistic_Regression.png` and `confusion_matrix_Random_Forest.png`
- `roc_curve_Logistic_Regression.png` and `roc_curve_Random_Forest.png`
- `feature_importance.png`

## Future Improvements

- Fit the scalers on the training data only, to avoid data leakage
- Add Precision-Recall AUC, which is informative for imbalanced data
- Tune hyperparameters with cross-validation
- Try XGBoost or LightGBM
- Save the best model and build a simple prediction app

## Author

**Kevin Chovatiya** ([@Kevinchovatiya](https://github.com/Kevinchovatiya))
