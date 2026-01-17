import pandas as pd
import numpy as np
from src.models.train_lgb import train_lightgbm_model
from src.models.train_xgb import train_xgboost_model
from src.models.train_model import train_catboost_model

def apply_pseudo_labeling(threshold=0.98):
    print(f"Applying pseudo-labeling with threshold {threshold}...")
    
    # Load advanced data and stacking predictions
    test_adv = pd.read_csv('data/test_advanced.csv')
    stack_preds = pd.read_csv('submission_stacking.csv')['target']
    
    # Identify very high-confidence labels
    # We use a very strict threshold to avoid noise
    high_conf_pos = stack_preds > threshold
    high_conf_neg = stack_preds < (1 - threshold)
    
    pseudo_labels = pd.Series(np.nan, index=test_adv.index)
    pseudo_labels[high_conf_pos] = 1
    pseudo_labels[high_conf_neg] = 0
    
    num_pseudo = pseudo_labels.notnull().sum()
    print(f"Found {num_pseudo} confident labels ({high_conf_pos.sum()} pos, {high_conf_neg.sum()} neg)")
    
    if num_pseudo < 100:
        print("Too few pseudo-labels. Increasing threshold slightly or skipping.")
        # Attempt slightly lower threshold if needed, but let's stick to quality
        
    pseudo_df = test_adv[pseudo_labels.notnull()].copy()
    pseudo_df['target'] = pseudo_labels[pseudo_labels.notnull()].values
    
    train_adv = pd.read_csv('data/train_advanced.csv')
    
    combined_train = pd.concat([train_adv, pseudo_df], axis=0).reset_index(drop=True)
    combined_train.to_csv('data/train_pseudo_adv.csv', index=False)
    print("Combined training set saved to data/train_pseudo_adv.csv")
    
    # Retrain models on this data
    # (We only need to retrain if we believe test distribution is slightly different 
    # or to provide more samples)
    
if __name__ == "__main__":
    apply_pseudo_labeling()
