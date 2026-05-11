import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
from pathlib import Path
from typing import List

# Constants and Configuration
MODEL_ORDER = ['BASELINE', 'GPT2', 'DISTILGPT2', 'ROBERTA', 'DISTILROBERTA', 'POLIBERTWEET', 'DEBERTA']
TASKS = ['sentiment', 'topic', 'criticism', 'populism', 'polarization']
MODELS = ['baseline', 'gpt2', 'distilgpt2', 'roberta', 'distilroberta', 'polibertweet', 'deberta']
OUTPUT_CSV = Path('comparison/model_comparison_summary.csv')
OUTPUT_DIR = Path('comparison/all')

def load_results(models: List[str], tasks: List[str]) -> pd.DataFrame:
    """Load evaluation results from JSON files into a DataFrame."""
    data = []
    results_dir = Path('results')
    
    for model in models:
        for task in tasks:
            path = results_dir / f'results_{model}_{task}' / 'all_results.json'
            if path.exists():
                with open(path, 'r') as f:
                    res = json.load(f)
                    data.append({
                        'Model': model.upper(),
                        'Task': task.capitalize(),
                        'Accuracy': res.get('eval_accuracy'),
                        'F1 (Weighted)': res.get('eval_f1')
                    })
    return pd.DataFrame(data)

def generate_summary_table(df: pd.DataFrame):
    """Generate a summary CSV with individual tasks and averages per model."""
    summary_rows = []
    for model in MODEL_ORDER:
        model_df = df[df['Model'] == model]
        if model_df.empty:
            continue
        for _, row in model_df.iterrows():
            summary_rows.append(row.to_dict())
        summary_rows.append({
            'Model': model,
            'Task': 'AVERAGE',
            'Accuracy': model_df['Accuracy'].mean(),
            'F1 (Weighted)': model_df['F1 (Weighted)'].mean()
        })
    summary_df = pd.DataFrame(summary_rows)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Summary table saved to {OUTPUT_CSV}")

def main():
    sns.set_theme(style="whitegrid")
    print("Loading results...")
    df = load_results(MODELS, TASKS)
    
    if df.empty:
        print("No results found.")
        return

    generate_summary_table(df)
    
    task_titles = {
        'Sentiment': 'Sentiment Analysis',
        'Topic': 'Topic Classification',
        'Criticism': 'Criticism vs Political Agenda',
        'Populism': 'Populism Detection',
        'Polarization': 'Polarization Detection'
    }

    for task in df['Task'].unique():
        task_df = df[df['Task'] == task]
        title = task_titles.get(task, f'{task} Analysis')
        filename = OUTPUT_DIR / f'comparison_{task.lower()}.pdf'
        current_models = [m for m in MODEL_ORDER if m in task_df['Model'].unique()]

    # Average Metrics
    avg_df = df.groupby('Model')[['Accuracy', 'F1 (Weighted)']].mean().reset_index()
    current_models = [m for m in MODEL_ORDER if m in avg_df['Model'].unique()]

if __name__ == '__main__':
    main()
