import pandas as pd
from sklearn.model_selection import train_test_split
from src.utils.config import TARGET_COL, DATA_PATH, TEST_SIZE, RANDOM_STATE, NUMERIC_FEATURES, CATEGORICAL_FEATURES


def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=[TARGET_COL])
    all_feats = [c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES if c in df.columns]
    X = df[all_feats] if all_feats else df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
