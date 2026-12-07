# Heart-Disease-Prediction
Heart disease prediction from 13 clinical features (180 patients). Includes EDA, 7 models compared with repeated stratified CV, and a tuned, calibrated Logistic Regression with a recall-focused threshold (CV AUC 0.878, 95% out-of-fold recall). Adds fairness checks, a monitoring plan and hospital recommendations. Python, scikit-learn, XGBoost.


# Heart Disease Prediction 

Machine learning project that predicts whether a patient has heart disease from 13 clinical features, built as a screening aid for early detection in a hospital setting.

![Python](https://img.shields.io/badge/Python-3.x-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![XGBoost](https://img.shields.io/badge/XGBoost-boosting-green)

## Overview

Cardiovascular diseases are the leading cause of death globally (about 17.9 million deaths per year). This project builds and evaluates models that flag high-risk patients so doctors can prioritise them for further tests.

**Tasks covered**
1. Exploratory data analysis (EDA)
2. Model building, tuning and comparison
3. Recommendations to the hospital
4. Model comparison report and challenges faced
5. Fairness and monitoring note (the model uses `sex` and `age`)

## Dataset

- `values.csv` (patient features) and `labels.csv` (target), joined on `patient_id`
- 180 patients, 13 features, target `heart_disease_present`
- No missing values or duplicates; target is fairly balanced (55.6% healthy, 44.4% heart disease)

| Type | Features |
|---|---|
| Numerical | age, resting blood pressure, serum cholesterol, max heart rate achieved, oldpeak (ST depression) |
| Categorical | thal, chest pain type, number of major vessels, slope of peak exercise ST segment, resting EKG results |
| Binary | sex, fasting blood sugar > 120 mg/dl, exercise-induced angina |

## Key EDA Findings

- Strongest risk signals: `thal = reversible_defect` (75.7% disease rate), asymptomatic chest pain (72%), more blocked vessels (27% with 0 vessels up to 86% with 3), exercise-induced angina (77%), high oldpeak and low max heart rate.
- Weak signals: resting blood pressure, cholesterol and fasting blood sugar.
- Challenges: very small dataset, rare categories, and only 56 women.

## Methodology

- **Preprocessing:** `StandardScaler` for numerical features, `OneHotEncoder(handle_unknown='ignore')` for categorical codes, and binary features passed through, all inside one scikit-learn `Pipeline` to avoid data leakage.
- **Split:** 80/20 stratified; the test set is used only once, at the end.
- **Validation:** Repeated Stratified 5-Fold CV (3 repeats) for baselines, tuning and comparison.
- **Selection metric:** ROC-AUC, with the one-standard-error rule to prefer the simpler model when scores are within noise.
- **Tuning:** `RandomizedSearchCV`.
- **Calibration and threshold:** sigmoid calibration (`CalibratedClassifierCV`) plus a threshold tuned for **F2** (recall weighted twice as much as precision) with `TunedThresholdClassifierCV`.
- **Deployment:** the final model is refit on all 180 patients and saved with `joblib`.

## Models Compared

| Model | CV ROC-AUC |
|---|---|
| Tuned Random Forest | 0.887 |
| **Tuned Logistic Regression (selected)** | **0.878** |
| Tuned SVC | 0.874 |
| Tuned XGBoost | 0.873 |
| Tuned Gradient Boosting | 0.848 |
| KNN (baseline) | 0.810 |

**Selected model:** Logistic Regression (`C=0.1`, L2) with calibration and a tuned threshold. It is statistically close to Random Forest, overfits less, and is interpretable through odds ratios.

## Results

- Out-of-fold recall: **61 of 64** sick patients caught (0.95), with a 59% false-alarm rate at threshold 0.19
- Test set recall: 16/16, but the 95% interval is about 0.81 to 1.00 (only 16 sick patients)
- Test ROC-AUC 0.959 is likely optimistic; the CV ROC-AUC of 0.878 is the more realistic estimate
- Deployed model (all 180 patients) uses a threshold of 0.24

## Fairness and Monitoring

- Recall is similar across sex and age groups, but only 9 women with heart disease are in the training data, so that result is uncertain.
- Healthy patients aged 55+ are flagged far more often (82% vs 41%), mainly because max heart rate naturally falls with age.
- Removing `sex` changed CV ROC-AUC by only +0.007 ± 0.016, which is within noise.
- A monitoring plan covers group performance, data drift, calibration, retraining and doctor overrides.

## Recommendations to the Hospital

- Use the model as a first-level screening aid, with the threshold set to cardiology capacity.
- Add alerts for reversible-defect thal, blocked vessels and stress-test red flags.
- Do not clear a patient based on normal cholesterol or blood pressure alone.
- Review flagged older patients carefully.
- Collect more data (especially women) and add lifestyle factors such as smoking, BMI and family history.

## Usage

```bash
pip install -r requirements.txt
jupyter notebook Heart_risk_prediction.ipynb
```

Predict for a single patient with the saved model:

```python
import joblib
model = joblib.load('heart_disease_model.joblib')

# patient: dict with the 13 feature values
result = predict_heart_risk(patient, model=model)
# {'risk_probability': ..., 'threshold': ..., 'decision': ...}
```

`predict_heart_risk()` is defined in the notebook and validates all inputs, rejecting invalid values with a clear error.

## Project Structure

```
├── Data/
│   ├── values.csv
│   └── labels.csv
├── Heart_risk_prediction.ipynb
├── heart_disease_model.joblib
├── requirements.txt
└── README.md
```

## Limitations

The dataset is very small (180 patients, 56 women), so results should be validated on more hospital data before any real clinical use. This model is a screening aid, not a diagnosis; a doctor makes the final decision.

## Tech Stack

Python, pandas, NumPy, scikit-learn, XGBoost, matplotlib, seaborn, joblib
