import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

DATA_PATH = "data/car_insurance_fraud_updated.csv"
MODEL_DIR = "model"

TARGET_COL = "fraud_reported"
ID_COL = "policy_id"

FEATURE_COLS = [
    "claim_amount",
    "vehicle_age",
    "policy_duration_months",
    "police_report_available",
    "incident_severity",
    "policy_state",
]

os.makedirs(MODEL_DIR, exist_ok=True)

def encode_columns(df):
    encoders = {}
    out = df.copy()

    for col in FEATURE_COLS:
        if out[col].dtype == "object":
            le = LabelEncoder()
            out[col] = le.fit_transform(out[col].astype(str))
            encoders[col] = le

    y_le = LabelEncoder()
    out[TARGET_COL] = y_le.fit_transform(out[TARGET_COL].astype(str))
    encoders[TARGET_COL] = y_le

    return out, encoders

def main():
    df = pd.read_csv(DATA_PATH)

    if ID_COL not in df.columns:
        df[ID_COL] = ["POL" + str(i).zfill(5) for i in range(len(df))]

    df = df[[ID_COL] + FEATURE_COLS + [TARGET_COL]].copy()

    df["claim_amount"] = pd.to_numeric(df["claim_amount"], errors="coerce").fillna(0)
    df["vehicle_age"] = pd.to_numeric(df["vehicle_age"], errors="coerce").fillna(0)
    df["policy_duration_months"] = pd.to_numeric(df["policy_duration_months"], errors="coerce").fillna(0)
    df["police_report_available"] = df["police_report_available"].astype(str)
    df["incident_severity"] = df["incident_severity"].astype(str)
    df["policy_state"] = df["policy_state"].astype(str)

    df_enc, encoders = encode_columns(df)

    X = df_enc[FEATURE_COLS]
    y = df_enc[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    print(f"Model Accuracy: {acc*100:.2f}%")

    joblib.dump(model, os.path.join(MODEL_DIR, "model.pkl"))
    joblib.dump(encoders, os.path.join(MODEL_DIR, "encoders.pkl"))

    with open(os.path.join(MODEL_DIR, "feature_columns.json"), "w", encoding="utf-8") as f:
        json.dump(FEATURE_COLS, f, indent=2)

    print("Saved: model/model.pkl, model/encoders.pkl, model/feature_columns.json")

if __name__ == "__main__":
    main()
