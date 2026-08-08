"""
predict.py
------------------------
Naye customer ka data de kar prediction lene ke liye.
"""

import pandas as pd
import joblib
import os


def predict_new_customer(customer_data: dict):
    """
    customer_data example:
    {
        "age": 30,
        "monthly_income": 80000,
        "existing_debt": 150000,
        "credit_utilization": 0.4,
        "num_late_payments": 2,
        "years_employed": 5,
        "num_credit_accounts": 4,
        "loan_amount_requested": 200000
    }
    """
    model_path = os.path.join("models", "credit_model.pkl")
    model = joblib.load(model_path)

    df = pd.DataFrame([customer_data])

    # Wahi engineered features add karna jo training ke waqt banaye the
    df["debt_to_income_ratio"] = df["existing_debt"] / df["monthly_income"].clip(lower=1)
    df["loan_to_income_ratio"] = df["loan_amount_requested"] / df["monthly_income"].clip(lower=1)
    df["late_payment_rate"] = df["num_late_payments"] / df["num_credit_accounts"].clip(lower=1)

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    result = "Risky / Default Likely" if prediction == 1 else "Good Customer"
    print(f"Prediction: {result}")
    print(f"Default Probability: {round(probability, 4)}")

    return prediction, probability


if __name__ == "__main__":
    sample_customer = {
        "age": 30,
        "monthly_income": 80000,
        "existing_debt": 150000,
        "credit_utilization": 0.4,
        "num_late_payments": 2,
        "years_employed": 5,
        "num_credit_accounts": 4,
        "loan_amount_requested": 200000,
    }

    predict_new_customer(sample_customer)