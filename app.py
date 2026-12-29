import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Fraud Detector", page_icon="💳", layout="wide")
st.title("💳 Credit Card Fraud Detector")

try:
    saved = joblib.load("models/fraud_model.joblib")
except FileNotFoundError:
    st.error("No model found. Run: python src/train.py")
    st.stop()

threshold = st.sidebar.slider("Alert threshold", 0.01, 0.99,
                              round(saved["threshold"], 2))
st.sidebar.write("Model:", saved["name"])

file = st.file_uploader("Upload transactions (CSV)", type="csv")
if file is None:
    st.info("Upload a CSV with Time, V1–V28 and Amount columns.")
    st.stop()

df = pd.read_csv(file)
missing = [c for c in saved["columns"] if c not in df.columns]
if missing:
    st.error(f"Missing columns: {', '.join(missing)}")
    st.stop()

df["Risk"] = saved["model"].predict_proba(df[saved["columns"]])[:, 1]
alerts = df[df["Risk"] >= threshold].sort_values("Risk", ascending=False)

a, b, c = st.columns(3)
a.metric("Transactions", f"{len(df):,}")
b.metric("Alerts", f"{len(alerts):,}")
c.metric("Amount at risk", f"{alerts['Amount'].sum():,.2f}")

st.subheader("Risk score distribution")
bins = pd.cut(df["Risk"], [i / 10 for i in range(11)], include_lowest=True)
counts = bins.value_counts(sort=False)
counts.index = [f"{i/10:.1f}-{(i+1)/10:.1f}" for i in range(10)]
st.bar_chart(counts)

st.subheader("Flagged transactions")
st.dataframe(alerts[["Risk", "Time", "Amount"]])
st.download_button("Download alerts", alerts.to_csv(index=False), "alerts.csv")
