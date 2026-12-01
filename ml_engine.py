
import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "lead_model.joblib")


def rule_based_prediction(lead):
    budget = float(lead.get("budget") or 0)
    timeline = str(lead.get("timeline") or "").lower()
    engagement = str(lead.get("engagement") or "").lower()

    score = 0

    if budget >= 100000:
        score += 35
    elif budget >= 50000:
        score += 25
    elif budget >= 10000:
        score += 15

    if timeline in ["immediate", "urgent", "within 7 days"]:
        score += 35
    elif timeline in ["within 30 days", "this month"]:
        score += 25
    elif timeline in ["within 90 days", "this quarter"]:
        score += 15

    if engagement == "high":
        score += 20
    elif engagement == "medium":
        score += 12
    else:
        score += 5

    category = "Hot" if score >= 70 else "Warm" if score >= 40 else "Cold"

    return category, score, "Rule-Based"


def load_model():
    if not os.path.exists(MODEL_PATH):
        return None

    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        return None


def predict_lead(lead):
    model = load_model()

    if model is None:
        category, score, source = rule_based_prediction(lead)
        return category, float(score), source

    data = pd.DataFrame([{
        "budget": float(lead.get("budget") or 0),
        "interest": str(lead.get("interest") or "Other"),
        "timeline": str(lead.get("timeline") or "Unknown"),
        "engagement": str(lead.get("engagement") or "Low")
    }])

    prediction = model.predict(data)[0]

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(data)[0]
        confidence = round(float(max(probabilities)) * 100, 2)
    else:
        confidence = 0.0

    return str(prediction), confidence, "Random Forest"
