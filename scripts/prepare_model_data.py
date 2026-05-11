import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path
from typing import Tuple, List

def bin_sentiment(val: float) -> int:
    """Map Sentiment to 3 classes: Negative (0), Neutral (1), Positive (2)."""
    if val < -0.33:
        return 0
    if val <= 0.33:
        return 1
    return 2

def bin_labels(val: float) -> int:
    """Binary labeling for populism and polarization using 0.33 as a threshold."""
    return 0 if val < 0.33 else 1

def split_data(df: pd.DataFrame, stratify_col: str = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataframe into Train (80%), Val (10%), and Test (10%)."""
    stratify = df[stratify_col] if stratify_col else None
    
    train, temp = train_test_split(df, test_size=0.2, random_state=42, stratify=stratify)
    
    stratify_temp = temp[stratify_col] if stratify_col else None
    val, test = train_test_split(temp, test_size=0.5, random_state=42, stratify=stratify_temp)
    
    return train, val, test

def prepare_sentiment_criticism_data(df: pd.DataFrame, output_dir: Path) -> None:
    """Prepare and save sentiment, criticism, populism, and polarization datasets."""
    # Drop rows missing essential data
    cols_to_check = ['text', 'sentiment_human', 'criticism_or_agenda_human', 'populism_human', 'polarization_human']
    df_sc = df.dropna(subset=cols_to_check).copy()
    
    # Apply label mappings
    df_sc['sentiment_label'] = df_sc['sentiment_human'].apply(bin_sentiment)
    df_sc['populism_label'] = df_sc['populism_human'].apply(bin_labels)
    df_sc['polarization_label'] = df_sc['polarization_human'].apply(bin_labels)
    
    label_map = {'criticism': 1, 'political agenda': 0}
    df_sc['criticism_label'] = df_sc['criticism_or_agenda_human'].map(label_map)

    # Keep relevant columns and split
    data_sc = df_sc[['text', 'sentiment_label', 'criticism_label', 'populism_label', 'polarization_label']]
    
    output_dir.mkdir(parents=True, exist_ok=True)
    train, val, test = split_data(data_sc)
    
    train.to_csv(output_dir / 'train.csv', index=False)
    val.to_csv(output_dir / 'val.csv', index=False)
    test.to_csv(output_dir / 'test.csv', index=False)
    
    print(f"Sentiment/Criticism data prepared in {output_dir}/")
    print(f"Counts: Train={len(train)}, Val={len(val)}, Test={len(test)}")

def prepare_topic_data(df: pd.DataFrame, output_dir: Path) -> None:
    """Prepare and save the topic classification dataset using the top 10 topics."""
    df_topic = df.dropna(subset=['text', 'topic_human']).copy()
    
    # Identify top 10 topics
    top_10_topics = df_topic['topic_human'].value_counts().nlargest(10).index.tolist()
    df_top_topics = df_topic[df_topic['topic_human'].isin(top_10_topics)].copy()
    
    # Map topics to integers
    topic_map = {topic: i for i, topic in enumerate(top_10_topics)}
    df_top_topics['topic_label'] = df_top_topics['topic_human'].map(topic_map)
    
    # Keep relevant columns and split
    data_topic = df_top_topics[['text', 'topic_label']]
    
    output_dir.mkdir(parents=True, exist_ok=True)
    train, val, test = split_data(data_topic, stratify_col='topic_label')
    
    train.to_csv(output_dir / 'train.csv', index=False)
    val.to_csv(output_dir / 'val.csv', index=False)
    test.to_csv(output_dir / 'test.csv', index=False)
    
    print(f"Topic data prepared in {output_dir}/")
    print(f"Top 10 Topics: {top_10_topics}")
    print(f"Counts: Train={len(train)}, Val={len(val)}, Test={len(test)}")

def main(input_file: str = 'AgoraSpeech.csv', output_base_dir: str = 'data_refined') -> None:
    """Main execution flow for data preparation."""
    input_path = Path(input_file)
    if not input_path.exists():
        print(f"Error: {input_file} not found.")
        return

    df = pd.read_csv(input_path)
    base_dir = Path(output_base_dir)
    
    prepare_sentiment_criticism_data(df, base_dir / 'sentiment_criticism')
    prepare_topic_data(df, base_dir / 'topic')

if __name__ == '__main__':
    main()
