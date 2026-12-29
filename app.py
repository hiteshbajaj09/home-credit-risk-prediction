# Creating the application skeleton


import streamlit as st
import pandas as pd
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent
PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "test_applicant_predictions.csv"

# Page configuration
st.set_page_config(
    page_title="Home Credit Risk Assessment",
    page_icon="🏦",
    layout="wide"
)

# Application heading
st.title("Home Credit Risk Assessment")
st.write(
    "An interactive demonstration of machine learning "
    "for credit risk assessment and applicant prioritisation."
)

st.info(
    "This application uses predictions for sample test applicants. "
    "It supports risk assessment and does not approve or reject loans."
)

# Load saved predictions
@st.cache_data
def load_predictions():
    return pd.read_csv(PREDICTIONS_PATH)

predictions = load_predictions()

st.success(
    f"Successfully loaded predictions for {len(predictions):,} applicants."
)

# Overview section
st.header("Portfolio Overview")

total_applicants = len(predictions)
flagged_applicants = predictions["REVIEW_FLAG"].sum()
review_percentage = flagged_applicants / total_applicants * 100
average_risk = predictions["RISK_PROBABILITY"].mean() * 100

# Display metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Applicants", f"{total_applicants:,}")
col2.metric("Flagged for Review", f"{flagged_applicants:,}")
col3.metric("Review Rate", f"{review_percentage:.2f}%")
col4.metric("Average Predicted Risk", f"{average_risk:.2f}%")



# Risk distribution
import matplotlib.pyplot as plt

st.header("Risk Probability Distribution")

st.write(
    "Distribution of predicted payment-difficulty probabilities "
    "across the sample test applicants."
)

fig, ax = plt.subplots(figsize=(10, 4))

ax.hist(
    predictions["RISK_PROBABILITY"],
    bins=20,
    edgecolor="black"
)

ax.set_xlabel("Predicted Risk Probability")
ax.set_ylabel("Number of Applicants")
ax.set_title("Distribution of Applicant Risk Scores")

st.pyplot(fig)
plt.close(fig)


# Individual applicant assessment
st.header("Applicant Risk Assessment")

applicant_id = st.number_input(
    "Enter Applicant ID",
    min_value=int(predictions["SK_ID_CURR"].min()),
    max_value=int(predictions["SK_ID_CURR"].max()),
    step=1
)

if st.button("Assess Applicant"):
    applicant = predictions[
        predictions["SK_ID_CURR"] == applicant_id
    ]

    if not applicant.empty:
        risk_probability = applicant["RISK_PROBABILITY"].iloc[0]
        review_flag = applicant["REVIEW_FLAG"].iloc[0]

        st.metric(
            "Predicted Payment-Difficulty Probability",
            f"{risk_probability:.2%}"
        )

        if review_flag == 1:
            st.warning("Flagged for additional assessment")
        else:
            st.success("Not flagged at the selected threshold")
    else:
        st.error("Applicant ID not found.")

# Applicants prioritised for additional assessment

st.header("Review Prioritisation")

st.write(
    "Applicants with the highest predicted risk probabilities, "
    "ranked to support additional assessment."
)

top_n = st.selectbox(
    "Number of applicants to display",
    [10, 20, 50, 100]
)

priority_applicants = predictions.sort_values(
    "RISK_PROBABILITY",
    ascending=False
).head(top_n)

priority_display = priority_applicants[
    ["SK_ID_CURR", "RISK_PROBABILITY", "REVIEW_FLAG"]
].copy()

priority_display["RISK_PROBABILITY"] = (
    priority_display["RISK_PROBABILITY"] * 100
).round(2)

priority_display = priority_display.rename(
    columns={
        "SK_ID_CURR": "Applicant ID",
        "RISK_PROBABILITY": "Predicted Risk (%)",
        "REVIEW_FLAG": "Flagged for Review"
    }
)

st.dataframe(
    priority_display,
    use_container_width=True,
    hide_index=True
)


# Model Information

st.header("Model Information")

st.write(
    "This application uses a HistGradientBoostingClassifier "
    "trained on application and historical credit features."
)

col1, col2, col3 = st.columns(3)

col1.metric("Validation ROC-AUC", "0.7779")
col2.metric("Validation PR-AUC", "0.2756")
col3.metric("Selected Threshold", "15%")

st.subheader("How to interpret the risk score")

st.write(
    "The predicted risk probability estimates the likelihood "
    "of recorded payment difficulties."
)

st.write(
    "Applicants at or above the selected 15% threshold are "
    "flagged for additional assessment."
)

st.info(
    "Model performance metrics are based on the validation dataset. "
    "Predictions displayed in this application are for unlabeled "
    "test applicants and cannot be verified against actual outcomes."
)

st.warning(
    "This application is a decision-support demonstration. "
    "It must not be used as an independent loan approval or rejection system."
)

