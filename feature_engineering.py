"""
feature_engineering.py
------------------------
Cleaned data se naye useful features banata hai.
"""

import pandas as pd
import os


def add_features(df):
    # Debt-to-income ratio: financial health ka important indicator
    df["debt_to_income_ratio"] = df["existing_debt"] / df["monthly_income"].clip(lower=1)

    # Loan-to-income ratio: requested loan income ke muqable kitna bada hai
    df["loan_to_income_ratio"] = df["loan_amount_requested"] / df["monthly_income"].clip(lower=1)

    # Late payments ka average per credit account
    df["late_payment_rate"] = df["num_late_payments"] / df["num_credit_accounts"].clip(lower=1)

    return df


def run_feature_engineering():
    input_path = os.path.join("data", "processed", "cleaned_data.csv")
    df = pd.read_csv(input_path)

    df = add_features(df)

    output_path = os.path.join("data", "processed", "featured_data.csv")
    df.to_csv(output_path, index=False)

    print(f"Feature engineering complete: {output_path}")
    print(df.head())
    return df


if __name__ == "__main__":
    run_feature_engineering()