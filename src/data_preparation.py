
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def prepare_application_data(df):
    df = df.copy()

    # Age and employment features
    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25

    df["EMPLOYMENT_UNKNOWN"] = (
        df["DAYS_EMPLOYED"] == 365243
    ).astype(int)

    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
    df["YEARS_EMPLOYED"] = -df["DAYS_EMPLOYED"] / 365.25

    df = df.drop(columns=["DAYS_BIRTH", "DAYS_EMPLOYED"])

    # Financial ratios
    df["CREDIT_TO_INCOME_RATIO"] = (
        df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    )

    df["ANNUITY_TO_INCOME_RATIO"] = (
        df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
    )

    # Missingness indicators
    df["EXT_SOURCE_1_MISSING"] = df["EXT_SOURCE_1"].isna().astype(int)
    df["EXT_SOURCE_3_MISSING"] = df["EXT_SOURCE_3"].isna().astype(int)

    bureau_columns = [
        "AMT_REQ_CREDIT_BUREAU_DAY",
        "AMT_REQ_CREDIT_BUREAU_HOUR",
        "AMT_REQ_CREDIT_BUREAU_WEEK",
        "AMT_REQ_CREDIT_BUREAU_MON",
        "AMT_REQ_CREDIT_BUREAU_QRT",
        "AMT_REQ_CREDIT_BUREAU_YEAR"
    ]

    df["BUREAU_ENQUIRIES_MISSING"] = (
        df[bureau_columns].isna().any(axis=1).astype(int)
    )
    df[bureau_columns] = df[bureau_columns].fillna(0)

    social_columns = [
        "DEF_30_CNT_SOCIAL_CIRCLE",
        "OBS_60_CNT_SOCIAL_CIRCLE",
        "DEF_60_CNT_SOCIAL_CIRCLE",
        "OBS_30_CNT_SOCIAL_CIRCLE"
    ]

    df["SOCIAL_CIRCLE_MISSING"] = (
        df[social_columns].isna().any(axis=1).astype(int)
    )

    df["OWN_CAR_AGE"] = df["OWN_CAR_AGE"].fillna(0)
    df["NAME_TYPE_SUITE"] = df["NAME_TYPE_SUITE"].fillna("Unknown")

    return df


def reduce_building_features(df):
    df = df.copy()

    redundant_columns = [
        col for col in df.columns
        if col.endswith(("_MODE", "_MEDI"))
        and col not in [
            "FONDKAPREMONT_MODE",
            "HOUSETYPE_MODE",
            "WALLSMATERIAL_MODE",
            "EMERGENCYSTATE_MODE",
            "TOTALAREA_MODE"
        ]
    ]

    df = df.drop(columns=redundant_columns)

    return df


def build_preprocessor(numeric_features, categorical_features):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return preprocessor