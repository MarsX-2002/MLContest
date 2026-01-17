import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from src.data.load_data import load_raw_data

def generate_eda_report(output_file='eda_summary.txt'):
    train_df, test_df = load_raw_data()
    
    with open(output_file, 'w') as f:
        f.write("=== Dataset Shapes ===\n")
        f.write(f"Train: {train_df.shape}\n")
        f.write(f"Test: {test_df.shape}\n\n")
        
        f.write("=== Column Info ===\n")
        f.write(f"Columns: {list(train_df.columns)}\n\n")
        
        f.write("=== Missing Values (Train) ===\n")
        missing_train = train_df.isnull().sum()
        f.write(missing_train[missing_train > 0].to_string())
        f.write("\n\n")
        
        f.write("=== Missing Values (Test) ===\n")
        missing_test = test_df.isnull().sum()
        f.write(missing_test[missing_test > 0].to_string())
        f.write("\n\n")
        
        f.write("=== Target Distribution ===\n")
        if 'target' in train_df.columns:
            target_counts = train_df['target'].value_counts(normalize=True)
            f.write(target_counts.to_string())
        else:
            f.write("Target column not found!")
        f.write("\n\n")
        
        f.write("=== Numerical Features Statistics ===\n")
        f.write(train_df.describe().to_string())
        f.write("\n\n")
        
        f.write("=== Categorical Features ===\n")
        cat_cols = train_df.select_dtypes(include=['object', 'category']).columns
        if len(cat_cols) > 0:
            for col in cat_cols:
                f.write(f"\nFeature: {col}\n")
                f.write(train_df[col].value_counts().head(10).to_string())
        else:
            f.write("No categorical columns found by object/category dtype check.\n")
            
        # Check for integer columns that might be categorical
        f.write("\n=== Potential Categorical Integer Features (Unique values < 20) ===\n")
        num_cols = train_df.select_dtypes(include=['int64', 'float64']).columns
        for col in num_cols:
            if train_df[col].nunique() < 20 and col != 'target':
                 f.write(f"\nFeature: {col} (Unique: {train_df[col].nunique()})\n")
                 f.write(train_df[col].value_counts().to_string())

if __name__ == "__main__":
    generate_eda_report()
    print("EDA report generated at eda_summary.txt")
