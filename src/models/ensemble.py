import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import scipy.optimize as opt

def ensemble_models():
    print("Loading OOF predictions...")
    cat_oof = np.load('catboost_oof_preds.npy')
    xgb_oof = np.load('xgb_oof_preds.npy')
    lgb_oof = np.load('lgb_oof_preds.npy')
    
    print("Loading test predictions...")
    cat_test = np.load('catboost_test_preds.npy')
    xgb_test = np.load('xgb_test_preds.npy')
    lgb_test = np.load('lgb_test_preds.npy')
    
    # Load target
    train_df = pd.read_csv('data/train_processed.csv')
    y_true = train_df['target']
    
    def auc_loss(weights):
        # Normalize weights
        weights = np.array(weights) / np.sum(weights)
        ensemble_pred = (weights[0] * cat_oof + 
                         weights[1] * xgb_oof + 
                         weights[2] * lgb_oof)
        return -roc_auc_score(y_true, ensemble_pred)

    # Optimize weights
    initial_weights = [1/3, 1/3, 1/3]
    bounds = [(0, 1), (0, 1), (0, 1)]
    result = opt.minimize(auc_loss, initial_weights, bounds=bounds, method='SLSQP')
    
    best_weights = result.x / np.sum(result.x)
    print(f"Best weights: CatBoost: {best_weights[0]:.4f}, XGBoost: {best_weights[1]:.4f}, LightGBM: {best_weights[2]:.4f}")
    
    best_oof = (best_weights[0] * cat_oof + 
                best_weights[1] * xgb_oof + 
                best_weights[2] * lgb_oof)
    
    best_auc = roc_auc_score(y_true, best_oof)
    print(f"Ensemble OOF AUC: {best_auc:.5f}")
    
    # Generate test ensemble
    final_test_preds = (best_weights[0] * cat_test + 
                        best_weights[1] * xgb_test + 
                        best_weights[2] * lgb_test)
    
    # Load original test for IDs
    test_orig = pd.read_csv('new-data/contest_test.csv')
    test_ids = test_orig['id']
    
    submission = pd.DataFrame({'id': test_ids, 'target': final_test_preds})
    submission.to_csv('submission_ensemble.csv', index=False)
    print("Ensemble submission saved to submission_ensemble.csv")

if __name__ == "__main__":
    ensemble_models()
