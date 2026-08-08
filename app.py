"""
app.py
------------------------
Flask backend jo index.html interface ko serve karta hai
aur trained model (models/credit_model.pkl) se real prediction deta hai.

Run karne ke liye:
    pip install flask
    python app.py
Phir browser mein kholain: http://127.0.0.1:5000
"""

from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import os

app = Flask(__name__)

MODEL_PATH = os.path.join("models", "credit_model.pkl")
model = None  # lazy load, taake model na hone par bhi page khul jaye


def load_model():
    global model
    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "Model nahi mila. Pehle 'python src/train_model.py' run karein."
            )
        model = joblib.load(MODEL_PATH)
    return model


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # Input values (form se) ko numeric mein convert karna
        age = float(data["age"])
        monthly_income = float(data["monthly_income"])
        existing_debt = float(data["existing_debt"])
        credit_utilization = float(data["credit_utilization"])
        num_late_payments = float(data["num_late_payments"])
        years_employed = float(data["years_employed"])
        num_credit_accounts = float(data["num_credit_accounts"])
        loan_amount_requested = float(data["loan_amount_requested"])

        df = pd.DataFrame([{
            "age": age,
            "monthly_income": monthly_income,
            "existing_debt": existing_debt,
            "credit_utilization": credit_utilization,
            "num_late_payments": num_late_payments,
            "years_employed": years_employed,
            "num_credit_accounts": num_credit_accounts,
            "loan_amount_requested": loan_amount_requested,
        }])

        # Wahi engineered features jo training ke waqt banaye the
        df["debt_to_income_ratio"] = df["existing_debt"] / df["monthly_income"].clip(lower=1)
        df["loan_to_income_ratio"] = df["loan_amount_requested"] / df["monthly_income"].clip(lower=1)
        df["late_payment_rate"] = df["num_late_payments"] / df["num_credit_accounts"].clip(lower=1)

        clf = load_model()
        prediction = int(clf.predict(df)[0])
        probability = float(clf.predict_proba(df)[0][1])

        result = "Risky / Default Likely" if prediction == 1 else "Good Customer"

        return jsonify({
            "success": True,
            "result": result,
            "prediction": prediction,
            "probability": round(probability * 100, 2),
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True)