# Credit Card Fraud Detection

Flags risky card transactions and shows them in a Streamlit app.

## Features
- Time-based train, validation and test split
- Logistic Regression, Random Forest and XGBoost, using class weights
- Alert threshold chosen by cost (missed amount plus an assumed review cost of 5 per alert)
- Upload-and-score web app

## Run
Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud) into this folder.

```bash
pip install -r requirements.txt
python src/train.py
streamlit run app.py
```

## Results
Best model: **XGBoost**, tested on the latest 20% of transactions (alert threshold 0.13).

| Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| 0.770 | 0.760 | 0.765 | 0.978 | 0.786 |

![Model comparison](images/model_comparison.png)
![Precision-recall](images/precision_recall.png)
![Confusion matrix](images/confusion_matrix.png)
![Threshold cost](images/threshold_cost.png)

## Limitations
The data covers two days in 2013 and most features are anonymised, so this is a learning project, not a production system.
