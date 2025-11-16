# src/model_utils.py
from transformers import AutoModelForSequenceClassification, AutoTokenizer

def get_model_and_tokenizer(model_name='distilbert-base-uncased', num_labels=2):
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model, tokenizer

def save_model(model, tokenizer, out_dir='saved_model'):
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
