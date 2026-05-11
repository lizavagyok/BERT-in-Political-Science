import pandas as pd
import torch
from transformers import GPT2Tokenizer, GPT2ForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
import json
import os

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    f1 = f1_score(labels, preds, average='weighted')
    acc = accuracy_score(labels, preds)
    return {'accuracy': acc, 'f1': f1}

def train_and_evaluate(task_name, num_labels):
    print(f"\n--- Training DistilGPT2 for {task_name} ---")
    
    # Load data
    if task_name in ['sentiment', 'criticism', 'populism', 'polarization']:
        data_dir = '../data_refined/sentiment_criticism'
    else:
        data_dir = '../data_refined/topic'
        
    train_df = pd.read_csv(os.path.join(data_dir, 'train.csv'))
    val_df = pd.read_csv(os.path.join(data_dir, 'val.csv'))
    test_df = pd.read_csv(os.path.join(data_dir, 'test.csv'))
    
    if task_name == 'sentiment':
        label_col = 'sentiment_label'
    elif task_name == 'topic':
        label_col = 'topic_label'
    elif task_name == 'populism':
        label_col = 'populism_label'
    elif task_name == 'polarization':
        label_col = 'polarization_label'
    else:
        label_col = 'criticism_label'
    
    # Prepare datasets
    train_ds = Dataset.from_pandas(train_df[['text', label_col]].rename(columns={label_col: 'label'}))
    val_ds = Dataset.from_pandas(val_df[['text', label_col]].rename(columns={label_col: 'label'}))
    test_ds = Dataset.from_pandas(test_df[['text', label_col]].rename(columns={label_col: 'label'}))
    
    # Tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained('distilgpt2')
    tokenizer.pad_token = tokenizer.eos_token
    
    def tokenize_function(examples):
        return tokenizer(examples['text'], padding='max_length', truncation=True, max_length=128)
    
    train_ds = train_ds.map(tokenize_function, batched=True)
    val_ds = val_ds.map(tokenize_function, batched=True)
    test_ds = test_ds.map(tokenize_function, batched=True)
    
    # Model
    model = GPT2ForSequenceClassification.from_pretrained('distilgpt2', num_labels=num_labels)
    model.config.pad_token_id = model.config.eos_token_id
    
    training_args = TrainingArguments(
        output_dir=f'../results/results_distilgpt2_{task_name}',
        num_train_epochs=3,
        per_device_train_batch_size=16,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        logging_dir='../results/logs_distilgpt2',
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train() 

    print(f"Evaluation on Test Set for {task_name}:")
    results = trainer.evaluate(test_ds)
    print(results)
    
    # Save metrics to a file for comparison script
    os.makedirs(training_args.output_dir, exist_ok=True)
    with open(os.path.join(training_args.output_dir, 'all_results.json'), 'w') as f:
        json.dump(results, f, indent=4)

    print(f"Results saved to {training_args.output_dir}/all_results.json")

if __name__ == '__main__':
    # Sentiment: 3 classes
    #train_and_evaluate('sentiment', 3)
    # Topic: 10 classes
    #train_and_evaluate('topic', 10)
    # Criticism: 2 classes
    #train_and_evaluate('criticism', 2)
    # Populism: 2 classes
    #train_and_evaluate('populism', 2)
    # Polarization: 2 classes
    #train_and_evaluate('polarization', 2)

