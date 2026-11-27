# Healthcare Data Analysis and Disease Prediction

An end-to-end data analysis and machine-learning project built in Python to examine clinical and lifestyle risk factors across 2,000 patient records and predict the likelihood of disease.

---

## Project Overview

In preventive healthcare, identifying high-risk patients early allows clinicians to intervene before serious conditions escalate. This project analyzes patient demographics, vital signs, lab measurements, lifestyle habits, and family history to answer two core questions:

1. **Which clinical and lifestyle factors most strongly increase the likelihood of Heart Disease, Diabetes, and Stroke?**
2. **How effectively can interpretable machine-learning models (Logistic Regression and Decision Trees) flag at-risk patients while balancing missed diagnoses against false alarms?**

The primary modeling case study focuses on **Heart Disease** prediction (including predicted probability/risk scoring for individual patients), followed by a benchmark extending the same workflow to **Diabetes** and **Stroke**.

---

## Technologies Used

- **Python** — Core programming and reproducible analysis workflow
- **Pandas** — Data loading, missing-value and duplicate auditing, feature encoding, and grouping
- **NumPy** — Descriptive statistics, quantiles/IQR, conditional probabilities, and two-sample z-tests
- **Matplotlib** — Exploratory visualizations, correlation heatmap, confusion matrices, and feature-importance plots
- **Scikit-learn** — Stratified train/test splitting, `StandardScaler`, Logistic Regression, Decision Tree, and evaluation metrics
- **Probability & Statistics** — Baseline prevalence priors, conditional probability, relative risk, and hypothesis comparison

---

## Dataset Summary

- **Source:** [Healthcare Disease Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/rafi003/healthcare-disease-prediction-dataset) (`healthcare_disease_prediction_2000.csv`)
- **Size:** 2,000 patient records × 15 columns

| Category | Columns |
| :--- | :--- |
| **Identifier** | `Patient_ID` (excluded from modeling) |
| **Demographics** | `Age` (18–84), `Gender` (`Male`: 1,009, `Female`: 991) |
| **Clinical Measurements** | `BMI`, `Blood_Pressure_Systolic`, `Blood_Pressure_Diastolic`, `Cholesterol`, `Glucose_Level` |
| **Lifestyle & History** | `Smoking`, `Alcohol_Intake`, `Physical_Activity`, `Family_History` |
| **Target Outcomes (0/1)** | `Heart_Disease` (8.05%), `Diabetes` (13.10%), `Stroke` (5.10%) |

---

## Key Analytical & Clinical Findings

### 1. Data Quality Audit
- **Completeness & Uniqueness:** Zero missing values, zero exact duplicate rows, and 2,000 unique `Patient_ID` entries. Defensive median/mode imputation and deduplication checks remain built into the pipeline for future data extracts.
- **Physiological Sanity Checks:** Validation identified 2 extreme low-BMI entries (`BMI < 12`) and 178 records where `Blood_Pressure_Systolic <= Blood_Pressure_Diastolic` (an artifact of independent random sampling in this synthetic dataset). All 2,000 rows were retained and documented rather than silently dropped.

### 2. Probability & Statistical Insights
- **Baseline Prevalence:** Diabetes is the most common condition (`13.10%`), followed by Heart Disease (`8.05%`) and Stroke (`5.10%`). Overall, `22.65%` of patients (453/2,000) have at least one diagnosed condition.
- **Comorbidity Risk:** Patients with Heart Disease are **8.32x more likely** to also have a Stroke diagnosis (`26.71%` vs. `3.21%`), driven by shared elevations in Age and Systolic Blood Pressure.
- **Primary Drivers:**
  - **Heart Disease:** Strongly separated by Cholesterol (`270.42` vs. `219.92 mg/dL`, $z = 30.27$), Systolic Blood Pressure (`158.78` vs. `132.40 mmHg`, $z = 24.67$), and Age (`68.37` vs. `48.69 years`, $z = 22.50$).
  - **Diabetes:** Concentrates sharply where `BMI > 30` and `Glucose_Level > 140 mg/dL`.
  - **Stroke:** Concentrates among older smokers with elevated systolic blood pressure (`Age > 60`, `Systolic BP > 150`, `Smoking = 1`).

---

## Modeling Approach & Evaluation

To prevent data leakage:
- `Patient_ID` and concurrent target labels (`Diabetes`, `Stroke`) are excluded from the feature matrix when predicting `Heart_Disease`.
- Data is split 80/20 (`1,600` train / `400` test) using **stratified sampling** to preserve the `8.05%` positive rate.
- `StandardScaler` is fitted **only on the training split** before scaling the test set for Logistic Regression.

### Why Accuracy Alone Is Not Enough
With only `8.05%` positive Heart Disease cases, a naive model predicting "no disease" for every patient still achieves `91.95%` accuracy while missing 100% of sick patients. Therefore, models are evaluated on **Accuracy**, **Precision**, **Recall**, and the full **Confusion Matrix**:

### Heart Disease Test Set Results (`n = 400`, 32 positive cases)

| Model | Accuracy | Precision | Recall | Confusion Matrix (`TN / FP / FN / TP`) | Practical Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression (Default)** | 94.50% | 75.00% | 46.88% | `363 / 5 / 17 / 15` | High accuracy, but misses over half of positive cases (17 False Negatives). |
| **Logistic Regression (`class_weight="balanced"`)** | 91.75% | 49.09% | 84.38% | `340 / 28 / 5 / 27` | Catches 27 of 32 positive cases—better suited for early medical screening despite more false alarms. |
| **Decision Tree (`max_depth=4`)** | **99.25%** | **100.00%** | **90.62%** | `368 / 0 / 3 / 29` | Captures non-linear clinical threshold rules (`Cholesterol > 240.5`, `Systolic BP > 140.5`, `Age > 51.0`). |

- **Error Analysis:** All 3 False Negatives from the Decision Tree occurred on boundary patients aged `51` (`Patient_ID` `400`, `1621`, `686`), because no positive `Age = 51` cases happened to fall inside the 80% training split, shifting the learned split boundary slightly to `51.0`.

### Multi-Disease Benchmark Summary (`n = 400` Test Split)

| Target Disease | Logistic Regression (Default) | Logistic Regression (Balanced) | Decision Tree (`max_depth=4`) |
| :--- | :--- | :--- | :--- |
| **Heart Disease** | Acc: 94.50% · Prec: 75.00% · Rec: 46.88% | Acc: 91.75% · Prec: 49.09% · Rec: 84.38% | Acc: 99.25% · Prec: 100.00% · Rec: 90.62% |
| **Diabetes** | Acc: 93.00% · Prec: 75.00% · Rec: 69.23% | Acc: 91.75% · Prec: 61.45% · Rec: 98.08% | Acc: 100.00% · Prec: 100.00% · Rec: 100.00% |
| **Stroke** | Acc: 98.75% · Prec: 100.00% · Rec: 75.00% | Acc: 94.25% · Prec: 46.51% · Rec: 100.00% | Acc: 100.00% · Prec: 100.00% · Rec: 100.00% |

---

## Limitations

- Because this is a synthetic dataset built around threshold-based rules and independent uniform-like sampling (e.g., 178 rows with `Systolic BP <= Diastolic BP`), tree-based classifiers reach near-perfect or 100% separation on `Diabetes` and `Stroke`.
- Real-world clinical EHR records contain greater measurement noise, missingness, and overlapping risk profiles. Any model intended for clinical decision support would require external validation on real patient cohorts and clinician-reviewed risk thresholds.

---

## Repository Structure

```text
.
├── healthcare_disease_prediction.ipynb     # Full annotated Jupyter Notebook (EDA, charts, ML, evaluation)
├── healthcare_disease_prediction_2000.csv  # Dataset (2,000 patient records, 15 columns)
└── README.md                               # Project documentation
```

---

## How to Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install required packages**
   ```bash
   pip install pandas numpy matplotlib scikit-learn jupyter
   ```

3. **Launch Jupyter Notebook**
   ```bash
   jupyter notebook healthcare_disease_prediction.ipynb
   ```
   Run all cells from top to bottom (`Kernel -> Restart & Run All`) to reproduce every table, statistic, and visualization.
