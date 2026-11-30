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

st.divider()
st.subheader("How reliable is this model?")
st.write(
    "A single prediction has no AUC or ROC curve. Those come from testing on "
    "people the model never saw (cross-validation split by person)."
)

c1, c2 = st.columns(2)
c1.metric("ROC-AUC (approx.)", "0.83")
c2.metric("Balanced accuracy (approx.)", "0.71")

st.image("performance.png", caption="Out-of-fold results, 32 people, subject-wise CV")
st.caption(
    "Metrics above average 5 repeated CV runs. The plot pools predictions, so "
    "its numbers differ slightly (AUC 0.84, balanced accuracy 0.69). "
    "Only 8 healthy people were available, so treat all of these as rough."
)