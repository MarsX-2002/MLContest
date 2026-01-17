import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def inspect_weights():
    cat_oof = np.load('catboost_adv_oof.npy')
    xgb_oof = np.load('xgb_adv_oof.npy')
    lgb_oof = np.load('lgb_adv_oof.npy')
    
    train_df = pd.read_csv('data/train_advanced.csv')
    y = train_df['target']
    
    X_stack = np.column_stack([cat_oof, xgb_oof, lgb_oof])
    
    model = Ridge(alpha=1.0)
    model.fit(X_stack, y)
    
    print(f"Coefficients: CatBoost: {model.coef_[0]:.4f}, XGBoost: {model.coef_[1]:.4f}, LightGBM: {model.coef_[2]:.4f}")
    print(f"Intercept: {model.intercept_:.4f}")

if __name__ == "__main__":
    inspect_weights()
