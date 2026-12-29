# Home Credit — Credit Risk Prediction

An end-to-end Data Science project that uses machine learning to estimate the likelihood of recorded payment difficulties among loan applicants and help financial institutions prioritise applicants for additional assessment.

The project covers the complete analytical workflow, from business understanding and exploratory data analysis to historical credit feature engineering, model evaluation, explainability and an interactive Streamlit application.

**Project type:** Supervised Machine Learning | Binary Classification | Financial Risk Analytics

**Business domain:** Banking and Credit Risk

---

## 1. Business Problem

Financial institutions need to assess the potential repayment risk associated with loan applicants.

The objective of this project is to estimate the probability that an applicant experiences recorded payment difficulties and use the resulting risk scores to support manual assessment prioritisation.

The model predicts the following target:

| Target | Meaning |
|---|---|
| 0 | No recorded payment difficulties |
| 1 | Recorded payment difficulties |

The model is designed as a decision-support tool. It does not independently approve or reject loan applications.

## 2. Dataset

This project uses the Home Credit Default Risk dataset.

The analysis combines application-level information with historical credit behaviour from five supplementary datasets.

**Datasets used:**

- Application train and test data
- Bureau and bureau balance
- Previous applications
- Installment payment history
- Credit card balance
- POS cash balance

Historical datasets were aggregated to applicant level before merging to avoid many-to-many joins and preserve application-level records.

Raw datasets are kept separate from processed data.

## 3. Project Workflow

The project was developed through seven structured phases.

| Phase | Description |
|---|---|
| 01 — Business Understanding & EDA | Investigated target imbalance, missing values, applicant characteristics, financial variables and risk patterns. |
| 02 — Data Preparation | Investigated special placeholders, handled missing values, engineered financial ratios and prepared categorical variables. |
| 03 — Baseline Modelling | Developed a Logistic Regression baseline using a reusable preprocessing pipeline. |
| 04 — Historical Feature Engineering | Processed and aggregated five supplementary credit datasets to applicant level. |
| 05 — Final Model Comparison | Compared Logistic Regression, Random Forest and HistGradientBoosting using consistent validation data. |
| 06 — Business Evaluation | Examined thresholds, review capacity, precision, recall, calibration, feature importance and fairness considerations. |
| 07 — Final Reporting | Documented analytical findings, model results, limitations and business recommendations. |

An additional notebook, `08_streamlit_app.ipynb`, prepares test applicant predictions for the interactive application.

## 4. Model Development and Results

Three modelling approaches were compared using the same stratified training and validation split.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Baseline Logistic Regression | 0.7504 | 0.2326 | 0.1608 | 0.6796 | 0.2600 |
| Historical Logistic Regression | 0.7707 | 0.2574 | 0.1729 | 0.6975 | 0.2771 |
| Random Forest | 0.7547 | 0.2325 | 0.1996 | 0.5351 | 0.2908 |
| HistGradientBoosting | **0.7779** | **0.2756** | 0.5398 | 0.0369 | 0.0690 |

*Precision, recall and F1 are reported at the default classification threshold of 0.50.*

HistGradientBoosting achieved the strongest ROC-AUC and PR-AUC among the evaluated models and was selected for the final application.

### Threshold Evaluation

The default threshold of 0.50 resulted in high precision but low recall for HistGradientBoosting.

A threshold of 0.15 was subsequently evaluated to improve the balance between precision and recall.

| Metric | Result at 0.15 |
|---|---:|
| Precision | 26.40% |
| Recall | 45.64% |
| F1-score | 0.3345 |
| Applicants flagged for review | 8,584 |

The 0.15 threshold was selected based on the validation threshold analysis. It is an analytical choice for this project, not a recommended lending policy.

## 5. Business Evaluation

A hypothetical manual-review scenario was evaluated using the highest-risk 10% of applicants ranked by HistGradientBoosting predicted probability.

| Metric | Result |
|---|---:|
| Applicants reviewed | 6,150 |
| Precision@K | 29.54% |
| Recall@K | 36.60% |

This illustrates how predicted risk scores can support applicant prioritisation when manual-review resources are limited.

The review-capacity scenario is illustrative and does not represent an actual financial institution's operational capacity or expected financial savings.

## 6. Explainability and Responsible Use

Permutation importance was used to understand the contribution of model features to predictive performance.

Some of the most important features included:

- External credit scores (`EXT_SOURCE_2`, `EXT_SOURCE_3`, `EXT_SOURCE_1`)
- Loan and financial variables
- Applicant age and education
- Historical repayment behaviour
- Outstanding bureau debt

The project also examined:

- Probability calibration.
- Gender-group prediction and review-selection differences.
- False positives and false negatives.
- Historical-data availability and selection-bias limitations.

Feature importance represents predictive association, not causation. Differences between demographic groups require further investigation and do not, by themselves, establish discrimination or fairness.

## 7. Interactive Streamlit Application

An interactive web application was developed using Streamlit to demonstrate how the selected model's predictions can be used in an applicant assessment workflow.

### Application Features

**Portfolio Overview**
- Total number of applicants.
- Number of applicants flagged for review.
- Overall review rate.
- Average predicted risk probability.

**Risk Probability Distribution**
- Visualises the distribution of predicted payment-difficulty probabilities across test applicants.

**Individual Applicant Assessment**
- Search for an applicant using their applicant ID.
- Display the predicted payment-difficulty probability.
- Show whether the applicant is flagged at the selected threshold.

**Review Prioritisation**
- Displays applicants ranked by predicted risk probability.
- Allows users to view the top 10, 20, 50 or 100 applicants.

**Model Information**
- Displays validation ROC-AUC and PR-AUC.
- Explains the selected classification threshold.
- Communicates the intended use and limitations of the model.

### Running the Streamlit Application

The application uses predictions generated for the unlabeled test applicants.

First, install the project dependencies:

```bash
pip install -r requirements.txt
```

Download the Home Credit datasets and place the original CSV files in `data/raw/`.

Execute the project notebooks in the following order:

1. `01_business_understanding_eda.ipynb` through `07_final_report.ipynb` to reproduce the analysis and modelling workflow.
2. `08_streamlit_app.ipynb` to load the selected model, assemble applicant-level features, generate predictions and save the application input file.

Ensure the following file has been generated:

`reports/test_applicant_predictions.csv`

Finally, run the application from the project root:

```bash
streamlit run app.py
```

Streamlit will provide a local URL through which the application can be accessed in your browser.

**Note:** The generated prediction CSV and trained model files are not included in the public repository. They must be generated or made available locally before running the application.

## 8. Technology Stack

| Category | Tools |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualisation | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Persistence | Joblib |
| Interactive Application | Streamlit |
| Development Environment | Jupyter Notebook, VS Code |
| Version Control | Git and GitHub |

## 9. Repository Structure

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
│   ├── 07_final_report.ipynb
│   └── 08_streamlit_app.ipynb
│
├── src/
│   └── data_preparation.py
│
├── models/
│
├── reports/
│   └── figures/
│
├── app.py
├── README.md
└── requirements.txt
```

Raw datasets, processed datasets, saved models and generated applicant predictions are excluded from the public repository where appropriate to avoid unnecessarily large files and to keep generated data separate from source code.

## 10. Limitations

### Dataset Limitations
- The dataset contains historical lending information and may not represent current economic or lending conditions.
- Historical credit information is unavailable for some applicants.
- The target represents recorded payment difficulties and may not capture every aspect of credit default risk.

### Model Limitations
- Validation used a single random stratified train-validation split rather than an out-of-time evaluation.
- Performance on future applicants has not been independently established.
- Calibration and fairness assessments are preliminary and require further investigation.
- Feature importance indicates predictive associations, not causal relationships.

### Business and Deployment Limitations
- Manual-review capacity scenarios are illustrative and do not represent actual bank operational capacity.
- The model and application have not undergone production testing, independent validation or formal regulatory and governance review.
- Test applicant predictions cannot be verified against actual outcomes because the test dataset is unlabeled.

This project is a portfolio demonstration of credit-risk analytics. The model is intended to support further applicant assessment, not independently approve or reject loan applications. It should not be used for actual lending decisions without appropriate independent validation, fairness assessment, governance and human oversight.

## 11. Project Objective

The objective is to demonstrate practical Data Science capabilities by solving a real-world financial risk prediction problem.

The project demonstrates the ability to:

- Translate a business problem into a machine learning task.
- Analyse and prepare complex, relational datasets.
- Engineer meaningful application-level and historical credit features.
- Build reusable machine learning pipelines.
- Evaluate imbalanced classification models.
- Interpret predictions using explainability and business evaluation.
- Communicate model limitations and responsible-use considerations.
- Build an interactive application to demonstrate model outputs.

**The focus is on building an explainable, reproducible and business-oriented credit-risk prediction workflow rather than optimising for a competition leaderboard.**