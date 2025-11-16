# src/train.py
import os
import numpy as np
from transformers import TrainingArguments, Trainer
import evaluate
import argparse

from src.data_utils import load_imdb_dataset
from src.model_utils import get_model_and_tokenizer

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)

    acc = (preds == labels).mean()
    f1_metric = evaluate.load("f1")
    f1 = f1_metric.compute(
        predictions=preds,
        references=labels,
        average='weighted'
    )['f1']

    return {"accuracy": acc, "f1": f1}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--output_dir", type=str, default="./saved_model")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train_batch", type=int, default=8)
    parser.add_argument("--eval_batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--small", action="store_true", help="Use subset for quick CPU runs")
    args = parser.parse_args()

    # Load dataset
    train_dataset, test_dataset, tokenizer = load_imdb_dataset(
        tokenizer_name=args.model_name,
        max_length=128,
        small_subset=args.small
    )

    # Load model
    model, _ = get_model_and_tokenizer(args.model_name)

    # --- FIXED TRAINING ARGS FOR OLD VERSIONS ---
    training_args = TrainingArguments(
        output_dir="./results",
        learning_rate=args.lr,
        per_device_train_batch_size=args.train_batch,
        per_device_eval_batch_size=args.eval_batch,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        logging_steps=100,
        save_steps=500,
        eval_steps=500,
        evaluation_strategy="steps",   # supported in old versions
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics
    )

    trainer.train()

    # Save model + tokenizer
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print(f"Saved model to {args.output_dir}")


if __name__ == "__main__":
    main()
