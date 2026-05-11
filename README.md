# Agora Speech Analysis - BA Thesis

This project analyzes political speech from the Agora dataset using various Natural Language Processing (NLP) models. The objective is to evaluate and compare the performance of different architectures (Baselines, GPT-based, and BERT-based) across several classification tasks related to political discourse.

## Project Structure

```text
analysis/
├── AgoraSpeech.csv             # Raw dataset
├── comparison/                 # Summary results and comparative visualizations
│   ├── filtered/               # Visualizations for filtered data
│   ├── non_filtered/           # Visualizations for non-filtered data
│   └── performance_metrics/    # Training/Evaluation speed metrics
├── data_exploration/           # Initial data analysis and distribution plots
├── data_refined/               # Preprocessed and split datasets (Train/Val/Test)
│   ├── sentiment_criticism/    # Data for sentiment, criticism, populism, polarization
│   └── topic/                  # Data for topic classification
├── models/                     # Model-specific training and evaluation scripts
├── results/                    # Logs, checkpoints, and evaluation JSONs
└── scripts/                    # Utility scripts for data prep and result aggregation
```

## Analysis Tasks

The project focuses on five key classification tasks:

1.  **Sentiment Analysis**: Mapping speech to Negative, Neutral, or Positive classes.
2.  **Topic Classification**: Categorizing speech into 10 primary political topics.
3.  **Criticism/Agenda Detection**: Binary classification between 'Criticism' and 'Political Agenda'.
4.  **Populism Detection**: Identifying populist rhetoric (Binary).
5.  **Polarization Detection**: Identifying polarizing content (Binary).

## Models Evaluated

-   **Baseline**: Basic statistical or simpler model approach.
-   **GPT-based**: `gpt2`, `distilgpt2`.
-   **BERT-based**: `roberta-base`, `distilroberta-base`, `deberta-v3-base`.
-   **Domain-Specific**: `polibertweet` (specifically trained on political tweets).

## Workflow

### 1. Data Exploration
The `data_exploration/` directory contains a Jupyter notebook and figures illustrating the dataset's distribution, label balance, and topic coverage.

### 2. Data Preparation
Use `scripts/prepare_model_data.py` to process the raw `AgoraSpeech.csv` file. This script handles:
-   Label binning (e.g., converting continuous sentiment scores to classes).
-   Dataset cleaning and filtering.
-   Splitting data into 80% Train, 10% Validation, and 10% Test sets.

### 3. Model Training & Evaluation
Each script in the `models/` directory (e.g., `distilroberta_analysis.py`) is dedicated to a specific model. These scripts:
-   Load the refined datasets.
-   Fine-tune the model using the Hugging Face `Trainer` API.
-   Save evaluation results (Accuracy, F1-score) to the `results/` directory.

### 4. Comparison & Visualization
After running the models, the `scripts/` directory provides tools to aggregate and visualize the results:
-   `compare_models.py`: Generates comparative bar charts for Accuracy and F1-score across all models and tasks.
-   `compare_performance_metrics.py`: Analyzes training efficiency (samples/steps per second).
-   `compare_models_table.py`: Produces a summary CSV table of all model performances.

## Setup

1.  Ensure you have Python 3.8+ installed.
2.  Install required dependencies:
    ```bash
    pip install pandas torch transformers datasets scikit-learn matplotlib seaborn
    ```

## Usage

### Prepare Data
```bash
python scripts/prepare_model_data.py
```

### Train a Model
Example for DistilRoBERTa:
```bash
python models/distilroberta_analysis.py
```

### Generate Comparisons
```bash
python scripts/compare_models.py
```

## Results
Detailed performance metrics and comparison plots can be found in the `comparison/` and `results/` directories.
