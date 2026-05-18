import os
import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from src.utils.config import NUMERIC_FEATURES, CATEGORICAL_FEATURES


def engineer_features(X_train, X_test):
    X_train = X_train.copy()
    X_test = X_test.copy()
    preprocessors = {"num_cols": [], "encoders": {}}

    # Impute numeric nulls with train median, then scale
    for col in NUMERIC_FEATURES:
        if col in X_train.columns:
            median_val = X_train[col].median()
            X_train[col] = X_train[col].fillna(median_val)
            X_test[col] = X_test[col].fillna(median_val)

    num_present = [c for c in NUMERIC_FEATURES if c in X_train.columns]
    if num_present:
        scaler = StandardScaler()
        X_train[num_present] = scaler.fit_transform(X_train[num_present])
        X_test[num_present] = scaler.transform(X_test[num_present])
        preprocessors["scaler"] = scaler
        preprocessors["num_cols"] = num_present

    # Keep only numeric columns (safety net)
    X_train = X_train.select_dtypes(include=["number"])
    X_test = X_test.select_dtypes(include=["number"])

    # Save preprocessors for Streamlit inference
    os.makedirs("artifacts/preprocessors", exist_ok=True)
    with open("artifacts/preprocessors/preprocessors.pkl", "wb") as f:
        pickle.dump(preprocessors, f)

    return X_train, X_test
