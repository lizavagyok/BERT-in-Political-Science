import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
from pathlib import Path
from typing import List, Dict, Any
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# Constants and Configuration
PALETTE = {'Accuracy': "#72b415", 'F1 (Weighted)': "#1f77b4"}
COLORS = {
    'baseline': "#f3e878",
    'gpt': "#ffc116",
    'bert': "#ea4618"
}
MODEL_ORDER = ['BASELINE', 'GPT2', 'DISTILGPT2', 'ROBERTA', 'DISTILROBERTA', 'POLIBERTWEET', 'DEBERTA']
TASKS = ['sentiment', 'topic', 'criticism', 'populism', 'polarization']
MODELS = ['baseline', 'gpt2', 'distilgpt2', 'roberta', 'distilroberta', 'polibertweet', 'deberta']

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

def setup_plot_style():
    """Configure seaborn and matplotlib defaults."""
    sns.set_theme(style="whitegrid")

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
    """Create a custom legend for metrics and architectures."""
    handles, labels = ax.get_legend_handles_labels()
    legend_dict = dict(zip(labels, handles))
    
    final_handles = []
    final_labels = []
    
    # Metrics
    for m in ['Accuracy', 'F1 (Weighted)']:
        if m in legend_dict:
            final_handles.append(legend_dict[m])
            final_labels.append(m)
    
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
    
    ax.legend(handles=final_handles, labels=final_labels, loc='upper left', frameon=True)

def plot_metrics(df: pd.DataFrame, title: str, filename: Path):
    """Generic plotting function for task-specific or average metrics."""
    melted_df = df.melt(id_vars='Model', value_vars=['Accuracy', 'F1 (Weighted)'], 
                        var_name='Metric', value_name='Score')
    
    plt.figure(figsize=(12, 6))
    ax = plt.gca()
    
    current_models = [m for m in MODEL_ORDER if m in melted_df['Model'].unique()]
    
    add_background_spans(ax, current_models)
    
    sns.barplot(data=melted_df, x='Model', y='Score', hue='Metric', 
                palette=PALETTE, order=current_models, alpha=0.8, ax=ax)
    
    # Visual Enhancements
    # In seaborn barplot with hue, bars are ordered by hue then by x-axis
    # First num_models bars are for the first metric, next num_models for the second.
    # We filter for Rectangles that are not the background spans (which are added first)
    all_rects = [p for p in ax.patches if isinstance(p, plt.Rectangle)]
    # Background spans are the first few rectangles if added before barplot
    # But in this script, add_background_spans adds them BEFORE sns.barplot
    # Let's count how many spans were added.
    num_spans = 0
    for p in ax.patches:
        if isinstance(p, plt.Rectangle) and p.get_alpha() == 0.1: # spans have alpha 0.1
            num_spans += 1
    
    bars = all_rects[num_spans:]
    
    num_models = len(current_models)
    b_idx = current_models.index('BASELINE') if 'BASELINE' in current_models else -1
    max_acc = df['Accuracy'].max()
    max_f1 = df['F1 (Weighted)'].max()
    
    for i, p in enumerate(bars):
        val = p.get_height()
        if pd.isna(val): continue
        
        is_acc = i < num_models
        is_max = (is_acc and val == max_acc) or (not is_acc and val == max_f1)
        
        if is_max and val > 0:
            p.set_alpha(1.0)
            p.set_edgecolor('black')
            p.set_linewidth(2.0)
        elif (i % num_models) == b_idx:
            p.set_alpha(0.4) 
        else:
            p.set_alpha(0.7)
            
        # Add labels on top
        if val > 0:
            ax.annotate(f'{val:.1%}', 
                        (p.get_x() + p.get_width() / 2., val), 
                        ha='center', va='center', xytext=(0, 9), 
                        textcoords='offset points', fontsize=11, fontweight='bold')

    # Baseline horizontal lines
    baseline_row = df[df['Model'] == 'BASELINE']
    if not baseline_row.empty:
        ax.axhline(y=baseline_row['Accuracy'].values[0], color=PALETTE['Accuracy'], linestyle='--', alpha=0.6)
        ax.axhline(y=baseline_row['F1 (Weighted)'].values[0], color=PALETTE['F1 (Weighted)'], linestyle='--', alpha=0.6)

    create_legend(ax)
    
    plt.title(title, fontsize=15)
    y_limit = min(1.0, max(max_acc, max_f1) + 0.1)
    plt.ylim(0, y_limit)
    plt.ylabel(f'Score (0.0 - {y_limit:.1f})')
    ax.grid(False)
    
    filename.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(filename)
    print(f"Visualization saved to {filename}")
    plt.close()

def visualize(df: pd.DataFrame, output_dir: Path):
    """Generate plots for each task."""
    if df.empty:
        print("No results found to visualize.")
        return

    setup_plot_style()
    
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
        filename = output_dir / f'comparison_{task.lower()}.pdf'
        plot_metrics(task_df, title, filename)

def visualize_averages(df: pd.DataFrame, output_dir: Path):
    """Generate average metrics plot across all tasks."""
    if df.empty:
        print("No results found to visualize averages.")
        return

    avg_df = df.groupby('Model')[['Accuracy', 'F1 (Weighted)']].mean().reset_index()
    filename = output_dir / 'comparison_averages.pdf'
    plot_metrics(avg_df, 'Average Metrics across All Tasks', filename)

if __name__ == '__main__':
    results_df = load_results(MODELS, TASKS)
    output_path = Path('comparison/non_filtered')
    
    print("\n--- Collected Results ---")
    print(results_df)
    
    visualize(results_df, output_path)
    visualize_averages(results_df, output_path)
