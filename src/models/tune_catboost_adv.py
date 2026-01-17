import pandas as pd
import numpy as np
from catboost import CatBoostClassifier, Pool
import optuna
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

def objective(trial):
    train_df = pd.read_csv('data/train_advanced.csv')
    X = train_df.drop(['target', 'id'], axis=1)
    y = train_df['target']
    
    params = {
        'iterations': 1000,
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'depth': trial.suggest_int('depth', 4, 10),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1.0, 10.0),
        'bootstrap_type': trial.suggest_categorical('bootstrap_type', ['Bayesian', 'Bernoulli', 'MVS']),
        'random_strength': trial.suggest_float('random_strength', 1e-9, 10, log=True),
        'eval_metric': 'AUC',
        'random_seed': 42,
        'verbose': False,
        'early_stopping_rounds': 100
    }
    
    if params['bootstrap_type'] == 'Bernoulli':
        params['subsample'] = trial.suggest_float('subsample', 0.1, 1.0)
    elif params['bootstrap_type'] == 'Bayesian':
        params['bagging_temperature'] = trial.suggest_float('bagging_temperature', 0.0, 10.0)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        model = CatBoostClassifier(**params)
        model.fit(X_train, y_train, eval_set=(X_val, y_val), use_best_model=True)
        
        val_pred = model.predict_proba(X_val)[:, 1]
        scores.append(roc_auc_score(y_val, val_pred))
        
        trial.report(scores[-1], fold)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()
            
    return np.mean(scores)

if __name__ == "__main__":
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=30)
    
    print("Best parameters:", study.best_params)
    print("Best AUC:", study.best_value)
