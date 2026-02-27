import os
import re
import joblib
from fastapi import FastAPI, Request
from pydantic import BaseModel

app = FastAPI(title="Spam Detection API")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VECTORIZER_PATH = os.path.join(BASE_DIR, "email_vectorizer.joblib")
MODEL_PATH = os.path.join(BASE_DIR, "email_spam_model.joblib")

vectorizer = joblib.load(VECTORIZER_PATH)
model = joblib.load(MODEL_PATH)

def normalize_text(text: str) -> str:
    text = text or ""
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text

class PredictRequest(BaseModel):
    text: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
async def predict(request: Request):
    """
    Supports:
    1) JSON body: {"text": "..."} with Content-Type: application/json
    2) Plain text body: raw email text with Content-Type: text/plain
    """
    content_type = (request.headers.get("content-type") or "").lower()

    # Try JSON if content-type is JSON (or if Postman sends JSON)
    if "application/json" in content_type:
        data = await request.json()
        text = data.get("text", "")
    else:
        # Treat as raw text
        body = await request.body()
        text = body.decode("utf-8", errors="ignore")

    text = normalize_text(text)

    if not text:
        return {"error": "Empty email text. Send JSON {'text': '...'} or raw text body."}

    X = vectorizer.transform([text])
    proba_spam = float(model.predict_proba(X)[0][1])

    # Adjust threshold here:
    threshold = 0.60
    label = "spam" if proba_spam >= threshold else "ham"

    return {
        "label": label,
        "spam_probability": proba_spam,
        "threshold": threshold
    }
