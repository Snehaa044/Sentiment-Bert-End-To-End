# src/eval.py
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import classification_report, confusion_matrix
from datasets import load_dataset

def evaluate_model(model_dir='saved_model', limit=None):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    dataset = load_dataset('imdb')['test']
    if limit:
        dataset = dataset.select(range(limit))

    texts = dataset['text']
    labels = dataset['label']

    encodings = tokenizer(texts, truncation=True, padding=True, return_tensors='pt')
    input_ids = encodings['input_ids']
    attention_mask = encodings['attention_mask']

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
    preds = np.argmax(logits.cpu().numpy(), axis=1)

    print("Classification report:")
    print(classification_report(labels, preds, digits=4))
    print("Confusion matrix:")
    print(confusion_matrix(labels, preds))

if __name__ == "__main__":
    # For quick runs use limit=1000
    evaluate_model(model_dir='saved_model', limit=1000)
