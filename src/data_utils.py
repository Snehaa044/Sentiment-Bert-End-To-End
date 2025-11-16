# src/data_utils.py
from datasets import load_dataset
from transformers import AutoTokenizer

def load_imdb_dataset(tokenizer_name='distilbert-base-uncased', max_length=128, small_subset=False):
    """
    Loads the IMDB dataset and tokenizes it. If small_subset=True, returns a small subset for quick CPU runs.
    Returns: train_dataset, test_dataset, tokenizer
    """
    dataset = load_dataset('imdb')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def preprocess(batch):
        return tokenizer(batch['text'], padding='max_length', truncation=True, max_length=max_length)

    tokenized_train = dataset['train'].map(preprocess, batched=True, remove_columns=['text'])
    tokenized_test = dataset['test'].map(preprocess, batched=True, remove_columns=['text'])

    if small_subset:
        tokenized_train = tokenized_train.select(range(2000))
        tokenized_test = tokenized_test.select(range(1000))

    tokenized_train.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
    tokenized_test.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

    return tokenized_train, tokenized_test, tokenizer
