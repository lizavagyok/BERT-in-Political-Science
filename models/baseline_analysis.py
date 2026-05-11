import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import os
import json

def evaluate_baseline(task_name, label_col):
    print(f"\n--- Evaluating Majority Class Baseline for {task_name} ---")
    
    # Load data
    if task_name in ['sentiment', 'criticism', 'populism', 'polarization']:
        data_dir = '../data_refined/sentiment_criticism'
    else:
        data_dir = '../data_refined/topic'
        
    train_df = pd.read_csv(os.path.join(data_dir, 'train.csv'))
    test_df = pd.read_csv(os.path.join(data_dir, 'test.csv'))
    
    # Identify majority class from training set
    majority_class = train_df[label_col].mode()[0]
    print(f"Majority class for {task_name}: {majority_class}")
    
    # Generate predictions (always the majority class)
    y_true = test_df[label_col]
    y_pred = [majority_class] * len(test_df)
    
    # Calculate metrics
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    results = {
        'eval_accuracy': acc,
        'eval_f1': f1,
        'majority_class': int(majority_class)
    }
    
    print(f"Test Accuracy: {acc:.4f}")
    print(f"Test F1 (weighted): {f1:.4f}")
    
    # Save results
    output_dir = f'../results/results_baseline_{task_name}'
    os.makedirs(output_dir, exist_ok=True)
    
    with open(os.path.join(output_dir, 'all_results.json'), 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"Results saved to {output_dir}")

if __name__ == '__main__':
    # Sentiment: 3 classes
    evaluate_baseline('sentiment', 'sentiment_label')
    # Topic: 10 classes
    evaluate_baseline('topic', 'topic_label')
    # Criticism: 2 classes
    evaluate_baseline('criticism', 'criticism_label')
    # Populism: 2 classes
    evaluate_baseline('populism', 'populism_label')
    # Polarization: 2 classes
    evaluate_baseline('polarization', 'polarization_label')
