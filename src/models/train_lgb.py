import pandas as pd
import numpy as np
import mlflow
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import os

def train_lightgbm_model(data_path='data/train_advanced.csv', 
                         test_path='data/test_advanced.csv',
                         submission_path='submission_lgb_adv.csv',
                         n_splits=10):
    
    print("Loading data...")
    train_df = pd.read_csv(data_path)
    test_df = pd.read_csv(test_path)
    
    X = train_df.drop(['target', 'id'], axis=1) if 'id' in train_df.columns else train_df.drop('target', axis=1)
    if 'id' in X.columns: X = X.drop('id', axis=1)
    y = train_df['target']
    
    X_test = test_df.copy()
    if 'id' in X_test.columns:
        test_ids = X_test['id']
        X_test = X_test.drop('id', axis=1)
    else:
        test_orig = pd.read_csv('new-data/contest_test.csv')
        test_ids = test_orig['id']
        
    common_cols = [c for c in X.columns if c in X_test.columns]
    X = X[common_cols]
    X_test = X_test[common_cols]

    mlflow.set_experiment("lightgbm_baseline")
    
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    with mlflow.start_run():
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'learning_rate': 0.013053324627470771,
            'num_leaves': 157,
            'feature_fraction': 0.48539005091620935,
            'bagging_fraction': 0.7041850387566277,
            'bagging_freq': 3,
            'min_child_samples': 100,
            'seed': 42,
            'verbosity': -1,
            'n_estimators': 2000,
        }
        mlflow.log_params(params)
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            print(f"\nFold {fold + 1}/{n_splits}")
            
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            model = lgb.LGBMClassifier(**params)
            
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], 
                      callbacks=[lgb.early_stopping(stopping_rounds=100), lgb.log_evaluation(100)])
            
            val_pred = model.predict_proba(X_val)[:, 1]
            oof_preds[val_idx] = val_pred
            
            fold_auc = roc_auc_score(y_val, val_pred)
            print(f"Fold {fold+1} AUC: {fold_auc:.5f}")
            mlflow.log_metric(f"fold_{fold+1}_auc", fold_auc)
            
            test_preds += model.predict_proba(X_test)[:, 1] / n_splits

        overall_auc = roc_auc_score(y, oof_preds)
        print(f"\nOverall OOF AUC: {overall_auc:.5f}")
        mlflow.log_metric("overall_auc", overall_auc)
        
        submission = pd.DataFrame({'id': test_ids, 'target': test_preds})
        submission.to_csv(submission_path, index=False)
        mlflow.log_artifact(submission_path)
        
        # Save OOF predictions for stacking
        np.save('lgb_adv_oof.npy', oof_preds)
        np.save('lgb_adv_test.npy', test_preds)
        mlflow.log_artifact('lgb_adv_oof.npy')
        mlflow.log_artifact('lgb_adv_test.npy')

if __name__ == "__main__":
    train_lightgbm_model()
