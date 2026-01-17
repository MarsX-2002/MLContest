import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings

warnings.filterwarnings('ignore')

class Preprocessor:
    def __init__(self, use_target_encoding=False):
        self.use_target_encoding = use_target_encoding
        # Updated based on new EDA
        self.cat_cols = [
            'feature_0', 'feature_1', 'feature_2', 'feature_4', 'feature_7', 
            'feature_9', 'feature_11', 'feature_12', 'feature_14', 'feature_15', 
            'feature_17', 'feature_18', 'feature_20', 'feature_21', 'feature_22', 
            'feature_24', 'feature_25', 'feature_27', 'feature_29'
        ]
        self.num_cols = [
            'feature_3', 'feature_5', 'feature_6', 'feature_8', 'feature_10', 
            'feature_13', 'feature_16', 'feature_19', 'feature_23', 'feature_26', 
            'feature_28'
        ]
        self.encoders = {}
        self.scaler = StandardScaler()
        
    def fit_transform(self, df):
        df = df.copy()
        for col in self.cat_cols:
            le = LabelEncoder()
            df[col] = df[col].astype(str)
            df[col] = le.fit_transform(df[col])
            self.encoders[col] = le
        df[self.num_cols] = self.scaler.fit_transform(df[self.num_cols])
        return df

    def transform(self, df):
        df = df.copy()
        for col in self.cat_cols:
            le = self.encoders[col]
            df[col] = df[col].astype(str)
            mapping = dict(zip(le.classes_, le.transform(le.classes_)))
            df[col] = df[col].map(mapping).fillna(-1).astype(int)
        df[self.num_cols] = self.scaler.transform(df[self.num_cols])
        return df

def create_features(train_df, test_df):
    train_df['is_train'] = 1
    test_df['is_train'] = 0
    test_df['target'] = np.nan
    full_df = pd.concat([train_df, test_df], axis=0).reset_index(drop=True)
    preprocessor = Preprocessor()
    
    for col in preprocessor.cat_cols:
        le = LabelEncoder()
        full_df[col] = full_df[col].astype(str)
        full_df[col] = le.fit_transform(full_df[col])
        preprocessor.encoders[col] = le
        
    train_subset = full_df[full_df['is_train'] == 1]
    preprocessor.scaler.fit(train_subset[preprocessor.num_cols])
    full_df[preprocessor.num_cols] = preprocessor.scaler.transform(full_df[preprocessor.num_cols])
    
    train_proc = full_df[full_df['is_train'] == 1].copy()
    test_proc = full_df[full_df['is_train'] == 0].copy()
    train_proc.drop(['is_train'], axis=1, inplace=True)
    test_proc.drop(['is_train', 'target'], axis=1, inplace=True)
    return train_proc, test_proc

if __name__ == "__main__":
    from src.data.load_data import load_raw_data
    train, test = load_raw_data()
    train_proc, test_proc = create_features(train, test)
    print(f"Processed Train Shape: {train_proc.shape}")
    print(f"Processed Test Shape: {test_proc.shape}")
    train_proc.to_csv('data/train_processed.csv', index=False)
    test_proc.to_csv('data/test_processed.csv', index=False)
