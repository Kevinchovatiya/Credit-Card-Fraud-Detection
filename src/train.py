"""Train, compare and save fraud models. Run from the project folder."""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

REVIEW_COST = 5  # assumed cost of checking one alert

Path("images").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)

def save(name):
    plt.tight_layout()
    plt.savefig(f"images/{name}.png", dpi=150)
    plt.close()

df = pd.read_csv("creditcard.csv").sort_values("Time", kind="stable")
X, y = df.drop(columns="Class"), df["Class"]

# Time-based split: 60% train, 20% validation, 20% test
a, b = int(len(df) * 0.6), int(len(df) * 0.8)
X_train, X_val, X_test = X[:a], X[a:b], X[b:]
y_train, y_val, y_test = y[:a], y[a:b], y[b:]

scale = lambda: ColumnTransformer(
    [("s", StandardScaler(), ["Time", "Amount"])], remainder="passthrough")
ratio = (y_train == 0).sum() / (y_train == 1).sum()
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=42),
    "XGBoost": XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.1,
        scale_pos_weight=np.sqrt(ratio), random_state=42),
}

# Pick the best model on validation data
fitted, val_scores = {}, {}
for name, model in models.items():
    print("Training", name)
    fitted[name] = make_pipeline(scale(), model).fit(X_train, y_train)
    val_scores[name] = average_precision_score(
        y_val, fitted[name].predict_proba(X_val)[:, 1])
best = max(val_scores, key=val_scores.get)

# Pick the threshold with the lowest cost on validation data
def cost(t, proba, data, truth):
    flag = proba >= t
    missed = data["Amount"][(~flag) & (truth == 1)].sum()
    return missed + REVIEW_COST * flag.sum()

val_proba = fitted[best].predict_proba(X_val)[:, 1]
thresholds = np.linspace(0.01, 0.99, 99)
costs = [cost(t, val_proba, X_val, y_val) for t in thresholds]
threshold = float(thresholds[int(np.argmin(costs))])

# Final check on unseen test data
proba = fitted[best].predict_proba(X_test)[:, 1]
pred = (proba >= threshold).astype(int)
results = {
    "Precision": precision_score(y_test, pred, zero_division=0),
    "Recall": recall_score(y_test, pred),
    "F1": f1_score(y_test, pred),
    "ROC-AUC": roc_auc_score(y_test, proba),
    "PR-AUC": average_precision_score(y_test, proba),
}

y.value_counts().sort_index().plot.bar(logy=True, title="Class distribution")
save("class_distribution")
pd.Series(val_scores).plot.barh(title="Validation PR-AUC by model")
save("model_comparison")
ax = plt.gca()
for name, m in fitted.items():
    PrecisionRecallDisplay.from_estimator(m, X_test, y_test, name=name, ax=ax)
save("precision_recall")
ConfusionMatrixDisplay.from_predictions(y_test, pred)
save("confusion_matrix")
plt.plot(thresholds, costs)
plt.axvline(threshold, ls="--", color="red")
plt.xlabel("Threshold"); plt.ylabel("Validation cost")
save("threshold_cost")

joblib.dump({"model": fitted[best], "name": best, "threshold": threshold,
             "columns": list(X.columns)}, "models/fraud_model.joblib")
report = f"Best model: {best}\nThreshold: {threshold:.2f}\n\n" + "\n".join(
    f"- {k}: {v:.3f}" for k, v in results.items())
Path("results.md").write_text(report)
print(report)
