import pandas as pd
import numpy as np
import mlflow
import mlflow.catboost
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import os

def train_catboost_model(data_path='data/train_advanced.csv', 
                         test_path='data/test_advanced.csv',
                         submission_path='submission_cat_adv.csv',
                         n_splits=10):
    
    print("Loading data...")
    train_df = pd.read_csv(data_path)
    test_df = pd.read_csv(test_path)
    
    # Separate target and features
    X = train_df.drop(['target', 'id'], axis=1) # id might have been dropped already or not, checking
    if 'id' in X.columns:
        X = X.drop('id', axis=1)
    y = train_df['target']
    
    X_test = test_df.copy()
    if 'id' in X_test.columns:
        test_ids = X_test['id']
        X_test = X_test.drop('id', axis=1)
    else:
        # If ID was dropped in preprocessing, we need to recover it from original or ensure it's handled.
        # For now assume it logic matches.
        # Load original test to get IDs if needed
        test_orig = pd.read_csv('new-data/contest_test.csv')
        test_ids = test_orig['id']
        
    # Ensure columns match
    common_cols = [c for c in X.columns if c in X_test.columns]
    X = X[common_cols]
    X_test = X_test[common_cols]
        
    print(f"Features: {X.columns.tolist()}")

    # MLflow setup
    mlflow.set_experiment("catboost_baseline")
    
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    feature_importance_df = pd.DataFrame()
    
    with mlflow.start_run():
        params = {
            'iterations': 2000,
            'learning_rate': 0.07050978202690583,
            'depth': 8,
            'l2_leaf_reg': 8.804064411165593,
            'bootstrap_type': 'MVS',
            'random_strength': 1.4015925496372831e-05,
            'eval_metric': 'AUC',
            'random_seed': 42,
            'verbose': 100,
            'early_stopping_rounds': 100
        }
        mlflow.log_params(params)
        
        auc_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            print(f"\nFold {fold + 1}/{n_splits}")
            
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            train_pool = Pool(X_train, y_train)
            val_pool = Pool(X_val, y_val)
            
            model = CatBoostClassifier(**params)
            
            model.fit(train_pool, eval_set=val_pool, use_best_model=True)
            
            val_pred = model.predict_proba(X_val)[:, 1]
            oof_preds[val_idx] = val_pred
            
            fold_auc = roc_auc_score(y_val, val_pred)
            auc_scores.append(fold_auc)
            print(f"Fold {fold+1} AUC: {fold_auc:.5f}")
            mlflow.log_metric(f"fold_{fold+1}_auc", fold_auc)
            
            test_preds += model.predict_proba(X_test)[:, 1] / n_splits
            
            # Feature Importance
            fold_importance = pd.DataFrame()
            fold_importance["feature"] = X.columns
            fold_importance["importance"] = model.get_feature_importance()
            fold_importance["fold"] = fold + 1
            feature_importance_df = pd.concat([feature_importance_df, fold_importance], axis=0)

        overall_auc = roc_auc_score(y, oof_preds)
        print(f"\nOverall OOF AUC: {overall_auc:.5f}")
        mlflow.log_metric("overall_auc", overall_auc)
        
        # Save OOF and test predictions for ensembling
        np.save('catboost_adv_oof.npy', oof_preds)
        np.save('catboost_adv_test.npy', test_preds)
        mlflow.log_artifact('catboost_adv_oof.npy')
        mlflow.log_artifact('catboost_adv_test.npy')

        # Save submission
        submission = pd.DataFrame({'id': test_ids, 'target': test_preds})
        submission.to_csv(submission_path, index=False)
        print(f"Submission saved to {submission_path}")
        
        # Log submission as artifact
        mlflow.log_artifact(submission_path)
        
        # Save feature importance
        feature_importance_df.to_csv('feature_importance.csv', index=False)
        mlflow.log_artifact('feature_importance.csv')

if __name__ == "__main__":
    train_catboost_model()
