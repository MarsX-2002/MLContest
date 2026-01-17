import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import mlflow
import os

def run_stacking():
    print("Loading OOF predictions from base models...")
    # Assume we have trained CatBoost, XGB, LGB on advanced features and saved OOFs
    # For now, let's use the current OOFs as a placeholder or trigger retraining
    
    cat_oof = np.load('catboost_adv_oof.npy')
    xgb_oof = np.load('xgb_adv_oof.npy')
    lgb_oof = np.load('lgb_adv_oof.npy')
    
    cat_test = np.load('catboost_adv_test.npy')
    xgb_test = np.load('xgb_adv_test.npy')
    lgb_test = np.load('lgb_adv_test.npy')
    
    train_df = pd.read_csv('data/train_advanced.csv')
    y = train_df['target']
    
    X_stack = np.column_stack([cat_oof, xgb_oof, lgb_oof])
    X_test_stack = np.column_stack([cat_test, xgb_test, lgb_test])
    
    print(f"Stacking Shape: {X_stack.shape}")
    
    mlflow.set_experiment("stacking_meta")
    
    with mlflow.start_run():
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        oof_preds = np.zeros(len(y))
        test_preds = np.zeros(len(X_test_stack))
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X_stack, y)):
            X_train, X_val = X_stack[train_idx], X_stack[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            meta_model = Ridge(alpha=1.0) # Ridge is a good default meta-learner
            meta_model.fit(X_train, y_train)
            
            val_pred = meta_model.predict(X_val)
            oof_preds[val_idx] = val_pred
            
            test_preds += meta_model.predict(X_test_stack) / 10
            
        final_auc = roc_auc_score(y, oof_preds)
        print(f"Stacking OOF AUC: {final_auc:.5f}")
        mlflow.log_metric("stacking_auc", final_auc)
        
        # Save submission
        test_orig = pd.read_csv('new-data/contest_test.csv')
        submission = pd.DataFrame({'id': test_orig['id'], 'target': test_preds})
        submission.to_csv('submission_stacking.csv', index=False)
        print("Stacking submission saved to submission_stacking.csv")

if __name__ == "__main__":
    run_stacking()
