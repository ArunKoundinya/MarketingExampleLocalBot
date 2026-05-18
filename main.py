from src.data.loader import load_data
from src.features.engineer import engineer_features
from src.model.train import train_model
from src.model.evaluate import evaluate_model
from src.utils.config import TARGET_COL, DATA_PATH

print("=" * 55)
print("  ML PIPELINE")
print(f"  Dataset : {DATA_PATH}")
print(f"  Target  : {TARGET_COL}")
print(f"  Problem : binary_classification")
print("=" * 55)

print("\n[1/4] Loading data ...")
X_train, X_test, y_train, y_test = load_data()
print(f"  Train : {X_train.shape[0]} rows  |  Test : {X_test.shape[0]} rows  |  Features : {X_train.shape[1]}")

print("\n[2/4] Engineering features ...")
X_train, X_test = engineer_features(X_train, X_test)
print(f"  Features after engineering : {X_train.shape[1]}")

print("\n[3/4] Training RandomForestClassifier baseline ...")
model = train_model(X_train, y_train)
print("  Model trained and saved to artifacts/models/model.pkl")

print("\n[4/4] Evaluating ...")
results = evaluate_model(model, X_test, y_test, model_name="RandomForestClassifier")
