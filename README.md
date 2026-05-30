# Cardiovascular Disease Prediction App

Flask web app for training and comparing machine learning models on an uploaded cardiovascular disease CSV dataset.

## Features

- Upload a heart disease dataset as CSV.
- Auto-detect common target columns such as `target`, `output`, `HeartDisease`, `heart_disease`, and `condition`.
- Train and compare Logistic Regression, SVM, KNN, Decision Tree, and Random Forest.
- Show accuracy, precision, recall, weighted F1 score, and confusion matrix.
- Generate EDA plots for target distribution, missing values, numeric correlation, model comparison, and best-model confusion matrix.
- Save the best trained model and generate a prediction form from the uploaded CSV columns.

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Then open:

```text
http://127.0.0.1:5000
```

## Expected Dataset

Upload a CSV with one classification target column. If the app cannot detect the target automatically, choose it from the dropdown before training.

## Test

```powershell
pytest
```
