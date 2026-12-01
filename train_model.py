
import os
import sqlite3
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "leads.db")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "lead_model.joblib")

FEATURES = ["budget", "interest", "timeline", "engagement"]
LABEL = "actual_category"


def train_model():
    if not os.path.exists(DB_PATH):
        print("Database not found. Run app.py first.")
        return

    conn = sqlite3.connect(DB_PATH)

    try:
        data = pd.read_sql_query("""
            SELECT budget, interest, timeline,
                   engagement, actual_category
            FROM leads
            WHERE actual_category IN ('Hot', 'Warm', 'Cold')
        """, conn)
    finally:
        conn.close()

    if len(data) < 30:
        print(f"Only {len(data)} labelled leads found.")
        print("At least 30 labelled leads are required.")
        return

    data["budget"] = pd.to_numeric(
        data["budget"], errors="coerce"
    ).fillna(0)

    for col in ["interest", "timeline", "engagement"]:
        data[col] = data[col].fillna("Unknown").astype(str)

    counts = data[LABEL].value_counts()
    print("\nTraining category counts:")
    print(counts)

    if len(counts) < 2 or counts.min() < 2:
        print("Need at least 2 examples in each of 2 or more categories.")
        return

    X = data[FEATURES]
    y = data[LABEL]

    # A test split needs at least 2 samples per class.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                ["interest", "timeline", "engagement"]
            ),
            (
                "numeric",
                "passthrough",
                ["budget"]
            )
        ]
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\nModel accuracy:")
    print(round(accuracy_score(y_test, predictions) * 100, 2), "%")

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print("\nRandom Forest model trained successfully.")
    print("Saved at:", MODEL_PATH)


if __name__ == "__main__":
    train_model()
