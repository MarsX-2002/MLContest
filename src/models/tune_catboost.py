import pandas as pd
import numpy as np
import optuna
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import mlflow
import os

def objective(trial):
    data_path='data/train_processed.csv'
    train_df = pd.read_csv(data_path)
    
    X = train_df.drop(['target', 'id'], axis=1) if 'id' in train_df.columns else train_df.drop('target', axis=1)
    if 'id' in X.columns: X = X.drop('id', axis=1)
    y = train_df['target']
    
    # Optuna search space
    params = {
        'iterations': 1000,
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'depth': trial.suggest_int('depth', 4, 10),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10),
        'bootstrap_type': trial.suggest_categorical('bootstrap_type', ['Bayesian', 'Bernoulli', 'MVS']),
        'random_strength': trial.suggest_float('random_strength', 1e-9, 10, log=True),
        'eval_metric': 'AUC',
        'loss_function': 'Logloss',
        'random_seed': 42,
        'verbose': False,
        'early_stopping_rounds': 50
    }
    
    if params['bootstrap_type'] == 'Bernoulli':
        params['subsample'] = trial.suggest_float('subsample', 0.1, 1)

    kf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    auc_scores = []

    for train_idx, val_idx in kf.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = CatBoostClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        preds = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, preds)
        auc_scores.append(auc)

    return np.mean(auc_scores)

if __name__ == "__main__":
    mlflow.set_experiment("catboost_optuna")
    
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=20)  # Short run for demo, increase for real
    
    print('Number of finished trials:', len(study.trials))
    print('Best trial:', study.best_trial.params)
    print('Best AUC:', study.best_value)
    
    # Save best params
    with open('catboost_best_params.txt', 'w') as f:
        f.write(str(study.best_trial.params))
