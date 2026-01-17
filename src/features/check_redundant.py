import pandas as pd
import numpy as np

def check_features():
    train_df = pd.read_csv('data/train_advanced.csv')
    
    # 1. Constant features
    const_cols = [col for col in train_df.columns if train_df[col].nunique() <= 1]
    print(f"Constant features: {const_cols}")
    
    # 2. Correlated features
    corr_matrix = train_df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > 0.999)]
    print(f"Highly correlated features (>0.999): {to_drop}")

if __name__ == "__main__":
    check_features()
