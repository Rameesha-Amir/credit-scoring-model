"""
train_model.py
------------------------
Random Forest classifier train karta hai aur model save karta hai.
"""

import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


def train():
    input_path = os.path.join("data", "processed", "featured_data.csv")
    df = pd.read_csv(input_path)

    X = df.drop(columns=["default"])
    y = df["default"]

    # 80% train, 20% test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Model define aur train karna
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        random_state=42
    )
    model.fit(X_train, y_train)

    # Model save karna
    model_dir = "models"
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "credit_model.pkl")
    joblib.dump(model, model_path)

    # Test data bhi save kar dete hain evaluate_model.py ke liye
    X_test.to_csv(os.path.join("data", "processed", "X_test.csv"), index=False)
    y_test.to_csv(os.path.join("data", "processed", "y_test.csv"), index=False)

    print(f"Model train ho gaya aur save hua: {model_path}")
    return model


if __name__ == "__main__":
    train()