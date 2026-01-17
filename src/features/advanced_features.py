import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')

class AdvancedPreprocessor:
    def __init__(self, n_splits=5):
        self.n_splits = n_splits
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
        self.target_encodings = {}
        self.freq_encodings = {}
        self.scaler = StandardScaler()
        self.global_mean = None

    def fit_target_encoding(self, train_df, target_col='target', smoothing=10):
        self.global_mean = train_df[target_col].mean()
        
        for col in self.cat_cols:
            if train_df[col].nunique() <= 2:
                continue
            # Create K-Fold Target Encoding to avoid leakage
            skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=42)
            encoded_feature = np.zeros(len(train_df))
            
            for train_idx, val_idx in skf.split(train_df, train_df[target_col]):
                X_tr, X_val = train_df.iloc[train_idx], train_df.iloc[val_idx]
                
                # Calculate smoothed target mean
                agg = X_tr.groupby(col)[target_col].agg(['count', 'mean'])
                counts = agg['count']
                means = agg['mean']
                smoothed = (counts * means + smoothing * self.global_mean) / (counts + smoothing)
                
                encoded_feature[val_idx] = train_df.iloc[val_idx][col].map(smoothed).fillna(self.global_mean)
            
            # Save for transform (using all training data)
            agg = train_df.groupby(col)[target_col].agg(['count', 'mean'])
            counts = agg['count']
            means = agg['mean']
            self.target_encodings[col] = (counts * means + smoothing * self.global_mean) / (counts + smoothing)
            
            train_df[f'{col}_te'] = encoded_feature

    def fit_freq_encoding(self, full_df):
        for col in self.cat_cols:
            if full_df[col].nunique() <= 2:
                continue
            self.freq_encodings[col] = full_df[col].value_counts() / len(full_df)

    def transform(self, df):
        df = df.copy()
        
        # Apply Target Encoding
        for col, encoding in self.target_encodings.items():
            df[f'{col}_te'] = df[col].map(encoding).fillna(self.global_mean)
            
        # Apply Frequency Encoding
        for col, freq in self.freq_encodings.items():
            df[f'{col}_freq'] = df[col].map(freq).fillna(0)
            
        # Numerical scaling
        df[self.num_cols] = self.scaler.transform(df[self.num_cols])
        
        # Label Encode categorical columns (original) for XGBoost/LightGBM compatibility
        from sklearn.preprocessing import LabelEncoder
        for col in self.cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            
        return df

def create_advanced_features(train_df, test_df):
    print("Creating advanced features...")
    
    preprocessor = AdvancedPreprocessor()
    
    # 1. Frequency Encoding (safe to use all data)
    full_df = pd.concat([train_df, test_df], axis=0)
    preprocessor.fit_freq_encoding(full_df)
    
    # 2. Target Encoding (only on train)
    preprocessor.fit_target_encoding(train_df)
    
    # 3. Scaling
    preprocessor.scaler.fit(train_df[preprocessor.num_cols])
    
    # Transform both
    train_proc = preprocessor.transform(train_df)
    test_proc = preprocessor.transform(test_df)
    
    # 4. Aggregations (e.g. mean of num features by categorical)
    # Let's add top 5 important ones
    for cat in ['feature_2', 'feature_4', 'feature_20']:
        for num in ['feature_16', 'feature_26', 'feature_23']:
            mapping = train_df.groupby(cat)[num].mean()
            train_proc[f'{num}_mean_by_{cat}'] = train_df[cat].map(mapping).fillna(0)
            test_proc[f'{num}_mean_by_{cat}'] = test_df[cat].map(mapping).fillna(0)
    
    # 5. Numerical Interactions
    top_num = ['feature_16', 'feature_26', 'feature_23']
    for i in range(len(top_num)):
        for j in range(i + 1, len(top_num)):
            train_proc[f'{top_num[i]}_x_{top_num[j]}'] = train_proc[top_num[i]] * train_proc[top_num[j]]
            test_proc[f'{top_num[i]}_x_{top_num[j]}'] = test_proc[top_num[i]] * test_proc[top_num[j]]
            
    return train_proc, test_proc

if __name__ == "__main__":
    from src.data.load_data import load_raw_data
    train, test = load_raw_data()
    
    train_adv, test_adv = create_advanced_features(train, test)
    
    print(f"Advanced Train Shape: {train_adv.shape}")
    print(f"Advanced Test Shape: {test_adv.shape}")
    
    train_adv.to_csv('data/train_advanced.csv', index=False)
    test_adv.to_csv('data/test_advanced.csv', index=False)
    print("Advanced datasets saved to data/train_advanced.csv and data/test_advanced.csv")
