# Credit Scoring Model

This project is a machine learning model that predicts an individual's
creditworthiness using dummy financial data.

## Folder Structure

```
credit-scoring-model/
│
├── data/
│   ├── raw/
│   │   └── credit_data.csv
│   └── processed/
│       ├── cleaned_data.csv
│       ├── featured_data.csv
│       ├── X_test.csv
│       └── y_test.csv
│
├── src/
│   ├── generate_dummy_data.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── predict.py
│
├── templates/
│   └── index.html
│
├── app.py
├── models/
│   └── credit_model.pkl
│
├── requirements.txt
└── README.md
```

## How to Run (VS Code Terminal)

1. First, navigate into the project folder:
```bash
cd credit-scoring-model
```

2. Create a virtual environment (optional but recommended):
```bash
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # Mac/Linux
```

3. Install the required libraries:
```bash
pip install -r requirements.txt
```

4. Run the scripts step by step (in this order):
```bash
python src/generate_dummy_data.py
python src/data_preprocessing.py
python src/feature_engineering.py
python src/train_model.py
python src/evaluate_model.py
python src/predict.py
```

## What Happens in Each Step

1. **generate_dummy_data.py** - Generates a fake/dummy dataset (1000 customers)
2. **data_preprocessing.py** - Cleans the data (removes duplicates, handles missing values)
3. **feature_engineering.py** - Creates new useful features (ratios, etc.)
4. **train_model.py** - Trains a Random Forest model
5. **evaluate_model.py** - Checks model performance: Accuracy, Precision, Recall, F1-Score, ROC-AUC
6. **predict.py** - Takes new customer data and returns a prediction

## Web Interface (Live Prediction in Browser)

In addition to the command-line scripts, there's also a web interface where
you can enter a customer's details in a form and see a live prediction.

```
credit-scoring-model/
├── app.py                  ← Flask backend
└── templates/
    └── index.html          ← full interface (HTML + CSS + JS in one file)
```

**Note:** The model must be trained first (`train_model.py`) before using the interface.

To run:
```bash
pip install -r requirements.txt
python app.py
```

A link will appear in the terminal, such as `http://127.0.0.1:5000` — open it in your browser.
Fill in the form and click "Score this customer" to see a live prediction shown as a risk gauge.

## Model Performance

- **Accuracy:** 96.5%
- **Precision:** 98.95%
- **Recall:** 94%
- **F1-Score:** 96.41%
- **ROC-AUC:** 99.81%

## Tech Stack

- Python
- pandas, numpy
- scikit-learn
- Flask
- HTML, CSS, JavaScript
