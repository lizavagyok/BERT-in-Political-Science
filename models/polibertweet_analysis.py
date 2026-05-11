import pandas as pd
import torch
import json
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    f1 = f1_score(labels, preds, average='weighted')
    acc = accuracy_score(labels, preds)
    return {'accuracy': acc, 'f1': f1}

def train_and_evaluate(task_name, num_labels):
    print(f"\n--- Training PoliBertweet for {task_name} ---")
    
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
    
    # Updated Model name
    model_name = 'kornosk/polibertweet-mlm' 
    
    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    def tokenize_function(examples):
        return tokenizer(examples['text'], padding='max_length', truncation=True, max_length=128)
    
    train_ds = train_ds.map(tokenize_function, batched=True)
    val_ds = val_ds.map(tokenize_function, batched=True)
    test_ds = test_ds.map(tokenize_function, batched=True)
    
    # Model
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels, ignore_mismatched_sizes=True)
    
    output_dir = f'../results/results_polibertweet_{task_name}'
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=8,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        logging_dir='../results/logs_polibertweet',
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )
    
    train_result = trainer.train()
    trainer.save_model()
    trainer.save_metrics("train", train_result.metrics)
    
    print(f"Evaluation on Test Set for {task_name}:")
    eval_metrics = trainer.evaluate(test_ds)
    trainer.save_metrics("eval", eval_metrics)
    
    # Also save to a central JSON for easy access
    with open(os.path.join(output_dir, 'all_results.json'), 'w') as f:
        json.dump(eval_metrics, f, indent=4)
        
    print(f"Results saved to {output_dir}/")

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
