"""
generate_dummy_data.py
------------------------
Ye script random/dummy credit scoring dataset banati hai
aur data/raw/credit_data.csv mein save karti hai.
"""

import numpy as np
import pandas as pd
import os

# Reproducibility ke liye seed set kar rahe hain
np.random.seed(42)

# Kitne fake customers generate karne hain
NUM_SAMPLES = 1000

def generate_dummy_data(n=NUM_SAMPLES):
    data = {
        "customer_id": range(1, n + 1),
        "age": np.random.randint(18, 70, n),
        "monthly_income": np.random.randint(15000, 200000, n),      # PKR/INR jaisa currency
        "existing_debt": np.random.randint(0, 500000, n),
        "credit_utilization": np.round(np.random.uniform(0, 1, n), 2),  # 0 = kam use, 1 = pura limit use
        "num_late_payments": np.random.randint(0, 10, n),
        "years_employed": np.random.randint(0, 40, n),
        "num_credit_accounts": np.random.randint(1, 15, n),
        "loan_amount_requested": np.random.randint(10000, 1000000, n),
    }

    df = pd.DataFrame(data)

    # Target column banane ke liye simple logic (dummy rule based)
    # Jitna zyada debt, late payments, utilization -> default hone ka chance zyada
    risk_score = (
        (df["existing_debt"] / df["monthly_income"].clip(lower=1)) * 0.4
        + df["credit_utilization"] * 0.3
        + (df["num_late_payments"] / 10) * 0.3
    )

    # Risk score ke basis par target (1 = default/risky, 0 = good customer)
    threshold = risk_score.median()
    df["default"] = (risk_score > threshold).astype(int)

    return df


if __name__ == "__main__":
    df = generate_dummy_data()

    output_path = os.path.join("data", "raw", "credit_data.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Dummy dataset generate ho gaya: {output_path}")
    print(f"Total rows: {len(df)}")
    print(df.head())