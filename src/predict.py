# src/predict.py
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np

def predict(text, model_dir='saved_model'):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)

    enc = tokenizer(text, truncation=True, padding=True, return_tensors='pt')
    for k in enc:
        enc[k] = enc[k].to(device)

    with torch.no_grad():
        logits = model(**enc).logits
    probs = torch.nn.functional.softmax(logits, dim=1).cpu().numpy()[0]
    pred = int(np.argmax(probs))
    return {"label": pred, "probabilities": probs.tolist()}

if __name__ == "__main__":
    print(predict("I absolutely loved that movie. Brilliant acting!"))
