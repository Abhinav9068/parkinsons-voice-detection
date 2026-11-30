import joblib
import pandas as pd
import streamlit as st

bundle = joblib.load("pd_model.joblib")
model, features = bundle["model"], bundle["features"]

st.title("Parkinson's Voice Screening (Demo)")
st.warning(
    "Educational ML project only. Not a medical device and not a diagnosis. "
    "Trained on 32 people, so predictions are unreliable."
)
st.write("Enter voice-measure values from a single recording.")

values = {}
for f in features:
    lo, hi, med = bundle["mins"][f], bundle["maxs"][f], bundle["medians"][f]
    values[f] = st.number_input(f, value=float(med), format="%.6f",
                                help=f"Range in training data: {lo:.5f} to {hi:.5f}")

if st.button("Predict"):
    row = pd.DataFrame([values])[features]
    p = model.predict_proba(row)[0, 1]
    st.metric("Model score (probability-like)", f"{p:.2f}")
    if p >= 0.5:
        st.error("Leans toward Parkinson's pattern")
    else:
        st.success("Leans toward healthy pattern")
    st.caption("Scores between about 0.4 and 0.6 are borderline and should be treated as uncertain.")
    for f in features:
        if not (bundle["mins"][f] <= values[f] <= bundle["maxs"][f]):
            st.caption(f"Note: {f} is outside the training range, so the prediction is less reliable.")
