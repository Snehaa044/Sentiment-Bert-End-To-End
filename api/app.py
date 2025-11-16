# api/app.py
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict
import sys
import os

# make sure src is importable when running from api/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from src.predict import predict

app = FastAPI(title="Sentiment DistilBERT API")

class TextIn(BaseModel):
    text: str

@app.get("/")
def read_root():
    return {"status": "ok", "message": "POST /predict with JSON {text: ...}"}

@app.post("/predict")
def predict_text(payload: TextIn) -> Dict:
    res = predict(payload.text, model_dir=os.path.join(ROOT, "saved_model"))
    label_map = {0: "negative", 1: "positive"}
    return {"label": label_map.get(res['label'], str(res['label'])), "probabilities": res['probabilities']}
