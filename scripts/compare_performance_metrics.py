import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# Constants
MODELS = ['baseline', 'gpt2', 'distilgpt2', 'roberta', 'distilroberta', 'polibertweet', 'deberta']
TASKS = ['sentiment', 'topic', 'criticism', 'populism', 'polarization']
OUTPUT_DIR = Path('comparison/performance_metrics')

MODEL_ORDER = ['BASELINE', 'GPT2', 'DISTILGPT2', 'ROBERTA', 'DISTILROBERTA', 'POLIBERTWEET', 'DEBERTA']
COLORS = {
    'baseline': "#f3e878",
    'gpt': "#ffc116",
    'bert': "#ea4618"
}

def load_performance_data(models: List[str], tasks: List[str]) -> pd.DataFrame:
    """Load evaluation performance metrics from JSON files."""
    data = []
    results_dir = Path('results')
    
    for model in models:
        for task in tasks:
            path = results_dir / f'results_{model}_{task}' / 'all_results.json'
            if path.exists():
                try:
                    with open(path, 'r') as f:
                        res = json.load(f)
                        samples_per_sec = res.get('eval_samples_per_second')
                        steps_per_sec = res.get('eval_steps_per_second')
                        
                        if samples_per_sec is not None and steps_per_sec is not None:
                            data.append({
                                'Model': model.upper(),
                                'Task': task.capitalize(),
                                'Eval Samples/sec': samples_per_sec,
                                'Eval Steps/sec': steps_per_sec
                            })
                except Exception as e:
                    print(f"Error reading {path}: {e}")
                    
    return pd.DataFrame(data)

def add_background_spans(ax: plt.Axes, current_models: List[str]):
    """Draw shaded regions for different model architectures."""
    indices = {
        'baseline': [i for i, m in enumerate(current_models) if m == 'BASELINE'],
        'gpt': [i for i, m in enumerate(current_models) if m in ['GPT2', 'DISTILGPT2']],
        'bert': [i for i, m in enumerate(current_models) if m in ['ROBERTA', 'DISTILROBERTA', 'POLIBERTWEET', 'DEBERTA']]
    }
    
    labels = {
        'baseline': 'Baseline',
        'gpt': 'GPT Architecture',
        'bert': 'BERT Architecture'
    }

    for key, idxs in indices.items():
        if idxs:
            ax.axvspan(min(idxs) - 0.5, max(idxs) + 0.5, color=COLORS[key], alpha=0.1, label=labels[key])

def create_legend(ax: plt.Axes):
    """Create a custom legend for tasks and architectures."""
    handles, labels = ax.get_legend_handles_labels()
    legend_dict = dict(zip(labels, handles))
    
    final_handles = []
    final_labels = []
    
    # Tasks
    task_labels = [t.capitalize() for t in TASKS] + ['Average']
    for t in task_labels:
        if t in legend_dict:
            final_handles.append(legend_dict[t])
            final_labels.append(t)
    
    # Separator
    final_handles.append(Line2D([0], [0], color='black', linestyle='--', linewidth=1, alpha=0.3))
    final_labels.append('')
    
    # Architectures
    arch_meta = [
        ('Baseline', COLORS['baseline']),
        ('GPT Architecture', COLORS['gpt']),
        ('BERT Architecture', COLORS['bert'])
    ]
    for label, col in arch_meta:
        if label in legend_dict:
            final_handles.append(Patch(facecolor=col, edgecolor='black', linewidth=0.5, alpha=0.4))
            final_labels.append(label)
    
    ax.legend(handles=final_handles, labels=final_labels, title='Task / Architecture', 
              bbox_to_anchor=(1.05, 1), loc='upper left', frameon=True)

def plot_metric(df: pd.DataFrame, y_col: str, title: str, ylabel: str, filename: str):
    """Generic bar plot for performance metrics with architecture shading."""
    plt.figure(figsize=(14, 7))
    ax = plt.gca()
    
    current_models = [m for m in MODEL_ORDER if m in df['Model'].unique()]
    
    add_background_spans(ax, current_models)
    
    sns.barplot(data=df, x='Model', y=y_col, hue='Task', order=current_models, ax=ax)
    
    plt.title(title, fontsize=15)
    plt.ylabel(ylabel)
    plt.xlabel('Model')
    
    if ylabel == 'Steps / Second': 
        plt.yticks([0, 5, 10, 15])
    else:
        plt.yticks([0, 25, 50, 75, 100])

    create_legend(ax)
    plt.tight_layout()
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_path = OUTPUT_DIR / filename
    plt.savefig(save_path)
    plt.close()
    print(f"Saved {save_path}")

def main():
    sns.set_theme(style="whitegrid")
    
    print("Loading performance data...")
    df = load_performance_data(MODELS, TASKS)
    
    if df.empty:
        print("No performance data found.")
        return

    print(f"Found {len(df)} data points.")
    
    # Calculate Average across tasks for each model
    print("Calculating averages...")
    avg_df = df.groupby('Model')[['Eval Samples/sec', 'Eval Steps/sec']].mean().reset_index()
    avg_df['Task'] = 'Average'
    df = pd.concat([df, avg_df], ignore_index=True)
    
    # Plot Eval Samples per Second
    plot_metric(
        df, 'Eval Samples/sec', 
        'Evaluation Samples per Second by Model and Task',
        'Samples / Second', 
        'comparison_eval_samples_per_second.pdf'
    )

    # Plot Eval Steps per Second
    plot_metric(
        df, 'Eval Steps/sec', 
        'Evaluation Steps per Second by Model and Task',
        'Steps / Second', 
        'comparison_eval_steps_per_second.pdf'
    )

if __name__ == '__main__':
    main()
