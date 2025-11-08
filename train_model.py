# train_model.py

import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = "data/diabetes.csv"
MODEL_DIR = "model"
MODEL_PATH = f"{MODEL_DIR}/diabetes_model.pkl"
METRICS_PATH = f"{MODEL_DIR}/metrics.json"

def build_models():
    return {
        "logreg": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000))
        ]),
        "rf": RandomForestClassifier(n_estimators=200, random_state=42),
        "svm": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(probability=True))
        ]),
        "knn": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier())
        ]),
        "dt": DecisionTreeClassifier(random_state=42),
    }

def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred)
    }

def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("Place Kaggle diabetes.csv in the data/ folder.")

    df = pd.read_csv(DATA_PATH)
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = build_models()
    results = {}

    best_model = None
    best_f1 = -1
    best_name = ""

    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_test, y_test)
        results[name] = metrics

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_model = model
            best_name = name

        print(f"{name}: {metrics}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    print(f"Best model ({best_name}) saved to {MODEL_PATH}")

    with open(METRICS_PATH, "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
