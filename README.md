# Credit Scoring Model

Ye project ek machine learning model hai jo dummy financial data use karke
kisi customer ke "creditworthy" hone ya na hone ka prediction karta hai.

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
├── models/
│   └── credit_model.pkl
│
├── requirements.txt
└── README.md
```

## Kaise Run Karein (VS Code Terminal Mein)

1. Sabse pehle main project folder mein jayen:
```bash
cd credit-scoring-model
```

2. Virtual environment banayen (optional lekin recommended):
```bash
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # Mac/Linux
```

3. Libraries install karein:
```bash
pip install -r requirements.txt
```

4. Step by step scripts run karein (isi order mein):
```bash
python src/generate_dummy_data.py
python src/data_preprocessing.py
python src/feature_engineering.py
python src/train_model.py
python src/evaluate_model.py
python src/predict.py
```

## Kya Ho Raha Hai Har Step Mein

1. **generate_dummy_data.py** - Fake/dummy dataset banata hai (1000 customers)
2. **data_preprocessing.py** - Data clean karta hai (duplicates, missing values)
3. **feature_engineering.py** - Naye useful features banata hai (ratios waghera)
4. **train_model.py** - Random Forest model train karta hai
5. **evaluate_model.py** - Model ki accuracy, precision, recall, F1, ROC-AUC check karta hai
6. **predict.py** - Naye customer ka data de kar prediction leta hai