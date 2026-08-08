"""
data_preprocessing.py
------------------------
Raw data ko clean/prepare karke processed folder mein save karta hai.
"""

import pandas as pd
import os


def load_data(path="data/raw/credit_data.csv"):
    df = pd.read_csv(path)
    return df


def clean_data(df):
    # Duplicate rows hatana
    df = df.drop_duplicates()

    # Missing values check aur handle karna (agar hoon to)
    df = df.dropna()

    # customer_id ki zaroorat model training mein nahi, isliye hata dete hain
    if "customer_id" in df.columns:
        df = df.drop(columns=["customer_id"])

    return df


def preprocess():
    df = load_data()
    df = clean_data(df)

    output_path = os.path.join("data", "processed", "cleaned_data.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Cleaned data save ho gaya: {output_path}")
    print(f"Shape: {df.shape}")
    return df


if __name__ == "__main__":
    preprocess()