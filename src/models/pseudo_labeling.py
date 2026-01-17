import pandas as pd
import numpy as np
from src.models.train_model import train_catboost_model

def apply_pseudo_labeling(threshold=0.95):
    print(f"Applying pseudo-labeling with threshold {threshold}...")
    
    # Load test data and ensemble predictions
    test_df = pd.read_csv('data/test_processed.csv')
    ensemble_preds = pd.read_csv('submission_ensemble.csv')['target']
    
    # Identify high-confidence predictions
    high_conf_pos = ensemble_preds > threshold
    high_conf_neg = ensemble_preds < (1 - threshold)
    
    pseudo_labels = pd.Series(np.nan, index=test_df.index)
    pseudo_labels[high_conf_pos] = 1
    pseudo_labels[high_conf_neg] = 0
    
    num_pseudo = pseudo_labels.notnull().sum()
    print(f"Found {num_pseudo} high-confidence labels ({high_conf_pos.sum()} positive, {high_conf_neg.sum()} negative)")
    
    if num_pseudo == 0:
        print("No pseudo-labels found. Skipping.")
        return
    
    # Create pseudo-labeled dataset
    pseudo_df = test_df[pseudo_labels.notnull()].copy()
    pseudo_df['target'] = pseudo_labels[pseudo_labels.notnull()].values
    
    # Load original train data
    train_df = pd.read_csv('data/train_processed.csv')
    
    # Combine
    combined_train = pd.concat([train_df, pseudo_df], axis=0).reset_index(drop=True)
    combined_train.to_csv('data/train_pseudo_labeled.csv', index=False)
    print("Pseudo-labeled training set saved to data/train_pseudo_labeled.csv")
    
    # Retrain model on combined dataset
    # We use a lower threshold or different strategy if needed, but for now just retrain.
    print("Retraining CatBoost on pseudo-labeled data...")
    # Update train_catboost_model to take data_path
    from src.models.train_model import train_catboost_model
    train_catboost_model(data_path='data/train_pseudo_labeled.csv', 
                         submission_path='submission_pseudo.csv')

if __name__ == "__main__":
    apply_pseudo_labeling()
