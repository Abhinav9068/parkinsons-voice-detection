# Parkinson's Voice Detection (Subject-Wise Evaluation)

Machine learning on the UCI Parkinson's voice dataset (195 recordings from 32 people).
Educational project, not a medical device.

## Key finding
Each person has about 6 near-identical recordings. A normal random cross-validation
lets the same person appear in both train and test, which inflates results.
Evaluating by subject (no person in both sets) gave much lower, more honest scores:

| Evaluation | Best balanced accuracy | Best ROC-AUC |
|---|---|---|
| Random row-wise split | 0.87 (KNN) | 0.97 |
| Subject-wise split | 0.71 (Logistic Regression) | 0.83 |

## Approach
- Data: 22 voice features per recording; 8 healthy and 24 Parkinson's subjects
- Evaluation: stratified 4-fold CV at the subject level, repeated 5 times
- Models compared: Logistic Regression, SVM, KNN, Random Forest, XGBoost
- Final model: Logistic Regression (C=0.1) on 9 features, with raw mean pitch removed
- Threshold tuning was tested; it traded sensitivity for specificity without a
  reliable gain, so the default 0.5 cutoff is used

## Results (subject-wise CV)
Balanced accuracy about 0.71, specificity about 0.63, recall about 0.78, ROC-AUC about 0.83.
![Model performance](performance.png)

## Limitations
- Only 32 people (8 healthy), so each person is about 3% of the data
- Model selection and evaluation used the same subjects, so the numbers are
  probably a bit optimistic
- Errors concentrated in a few borderline subjects
- No external test set
- Not a diagnostic tool

## Run the demo
    pip install -r requirements.txt
    python -m streamlit run app.py
    ![App demo](app_screenshot1.png)
    ![App demo](app_screenshot2.png)

## Data
Little et al., UCI Machine Learning Repository, Parkinson's Dataset.