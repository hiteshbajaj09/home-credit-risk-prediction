# Home Credit — Credit Risk Prediction

## Project Overview

A machine learning project that estimates the likelihood of recorded payment difficulties among loan applicants using application information and historical credit behaviour.

The objective is to help financial institutions prioritise applicants for additional manual assessment.

This project demonstrates an end-to-end data science workflow, including exploratory data analysis, data preparation, feature engineering, model development, evaluation, explainability and business interpretation.

**Business use case:** Credit-risk assessment and manual-review prioritisation.

**Target variable:**
- `0` — No recorded payment difficulties.
- `1` — Recorded payment difficulties.

The model supports human decision-making and does not independently approve or reject loans.

## Dataset

The project uses the Home Credit Default Risk dataset.

The datasets include:

- Application train and test data
- Bureau and bureau balance
- Previous applications
- Installment payment history
- Credit card balance
- POS cash balance

Raw datasets are kept separate from processed datasets.

## Project Workflow

1. **Business Understanding & EDA** — Investigated target imbalance, applicant characteristics, financial variables, missing values and risk patterns.
2. **Data Preparation** — Handled special placeholders, missing values, financial ratios and categorical variables.
3. **Baseline Modelling** — Developed a Logistic Regression baseline using a reusable preprocessing pipeline.
4. **Historical Feature Engineering** — Aggregated five supplementary credit datasets to applicant level.
5. **Model Comparison** — Evaluated Logistic Regression, Random Forest and HistGradientBoosting.
6. **Business Evaluation** — Examined review capacity, precision, recall, calibration, feature importance and fairness considerations.
7. **Final Reporting** — Documented findings, limitations and business recommendations.

## Models and Results

Models were evaluated on the same stratified validation split.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Baseline Logistic Regression | 0.7504 | 0.2326 | 0.1608 | 0.6796 | 0.2600 |
| Historical Logistic Regression | 0.7707 | 0.2574 | 0.1729 | 0.6975 | 0.2771 |
| Random Forest | 0.7547 | 0.2325 | 0.1996 | 0.5351 | 0.2908 |
| HistGradientBoosting | **0.7779** | **0.2756** | 0.5398 | 0.0369 | 0.0690 |

Precision, recall and F1 are reported at the default classification threshold of 0.50.

HistGradientBoosting achieved the strongest ROC-AUC and PR-AUC, making it the leading model for ranking applicants by predicted risk.

## Business Evaluation

A hypothetical manual-review scenario was evaluated using the top 10% of applicants ranked by HistGradientBoosting predicted risk.

| Metric | Result |
|---|---:|
| Applicants reviewed | 6,150 |
| Precision@K | 29.54% |
| Recall@K | 36.60% |

This illustrates how risk scores can help prioritise applicants when manual-review capacity is limited.

The review capacity is an illustrative assumption, not an established business policy.

## Explainability and Responsible Use

Permutation importance identified external credit scores, financial variables and historical repayment behaviour as important predictive features.

The project also examined:
- Probability calibration.
- Gender-group prediction and review-selection differences.
- False positives and false negatives.
- Historical-data and selection-bias limitations.

Predictive performance does not establish fairness or regulatory suitability. Further independent validation, fairness testing and human oversight would be necessary before operational use.

## Technology Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## Repository Structure

```text
Home_Credit_Risk_Prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_business_understanding_eda.ipynb
│   ├── 02_data_preparation_features.ipynb
│   ├── 03_baseline_model.ipynb
│   ├── 04_historical_credit_features.ipynb
│   ├── 05_final_model_comparison.ipynb
│   ├── 06_business_evaluation.ipynb
│   └── 07_final_report.ipynb
│
├── src/
│
├── models/
│
├── reports/
│   └── figures/
│
├── README.md
└── requirements.txt
```

## How to Run

1. Clone or download the repository.
2. Install the required Python packages.
3. Download the Home Credit Default Risk datasets and place the original CSV files inside `data/raw/`.
4. Open the notebooks using Jupyter Notebook or VS Code.
5. Execute the notebooks in numerical order, from 01 to 07.

Install dependencies using:

```bash
pip install -r requirements.txt
```

## Limitations

### Dataset Limitations
- The dataset contains historical lending information and may not represent current economic or lending conditions.
- Historical credit information is unavailable for some applicants.
- The target represents recorded payment difficulties and may not capture every aspect of credit default risk.

### Model Limitations
- Validation used a single random stratified train-validation split rather than an out-of-time test.
- Model performance on future applicants has not been independently established.
- Calibration and fairness assessments are preliminary and require further investigation.
- Feature importance indicates predictive associations, not causal relationships.

### Business and Deployment Limitations
- Manual-review capacity scenarios are illustrative and do not represent actual bank operational capacity.
- The model has not undergone production testing, independent validation or formal regulatory and governance review.

This project is a portfolio demonstration of credit-risk analytics. The model is intended to support further applicant assessment, not independently approve or reject loan applications. It should not be used for actual lending decisions without appropriate independent validation, fairness assessment and governance.

## Project Objective

To demonstrate practical data science skills in solving a real-world financial risk prediction problem, from raw data analysis to model evaluation and business interpretation.
