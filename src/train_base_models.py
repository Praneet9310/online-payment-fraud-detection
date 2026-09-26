"""
train_base_models.py
Defines and trains the four base classifiers for the stacked ensemble:
Random Forest, XGBoost, LightGBM, CatBoost.
Includes SMOTE balancing (training data only) and individual evaluation.
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE

RANDOM_STATE = 42


def apply_smote(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = RANDOM_STATE):
    """Balance the training data only. Never apply to test data."""
    smote = SMOTE(random_state=random_state)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
    return X_train_bal, y_train_bal


def train_random_forest(X_train_bal, y_train_bal, random_state: int = RANDOM_STATE):
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=random_state
    )
    rf.fit(X_train_bal, y_train_bal)
    return rf


def train_xgboost(X_train_bal, y_train_bal, random_state: int = RANDOM_STATE):
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='logloss',
        n_jobs=-1,
        random_state=random_state
    )
    xgb.fit(X_train_bal, y_train_bal)
    return xgb


def train_lightgbm(X_train_bal, y_train_bal, random_state: int = RANDOM_STATE):
    lgbm = LGBMClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=random_state,
        verbose=-1
    )
    lgbm.fit(X_train_bal, y_train_bal)
    return lgbm


def train_catboost(X_train_bal, y_train_bal, random_state: int = RANDOM_STATE):
    cb = CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.05,
        random_state=random_state,
        verbose=0
    )
    cb.fit(X_train_bal, y_train_bal)
    return cb


def evaluate_model(model, X_test, y_test, model_name: str = "Model"):
    """Print classification report and ROC-AUC; return predictions and probabilities."""
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    print(f"=== {model_name} Results ===")
    print(classification_report(y_test, preds, digits=4))
    print("ROC-AUC:", roc_auc_score(y_test, proba))

    return preds, proba


def train_all_base_models(X_train_bal, y_train_bal, X_test, y_test):
    """
    Train all four base models and evaluate each individually.
    Returns a dict of {name: (model, preds, proba)}.
    """
    results = {}

    rf = train_random_forest(X_train_bal, y_train_bal)
    rf_preds, rf_proba = evaluate_model(rf, X_test, y_test, "Random Forest")
    results["Random Forest"] = (rf, rf_preds, rf_proba)

    xgb = train_xgboost(X_train_bal, y_train_bal)
    xgb_preds, xgb_proba = evaluate_model(xgb, X_test, y_test, "XGBoost")
    results["XGBoost"] = (xgb, xgb_preds, xgb_proba)

    lgbm = train_lightgbm(X_train_bal, y_train_bal)
    lgbm_preds, lgbm_proba = evaluate_model(lgbm, X_test, y_test, "LightGBM")
    results["LightGBM"] = (lgbm, lgbm_preds, lgbm_proba)

    cb = train_catboost(X_train_bal, y_train_bal)
    cb_preds, cb_proba = evaluate_model(cb, X_test, y_test, "CatBoost")
    results["CatBoost"] = (cb, cb_preds, cb_proba)

    return results