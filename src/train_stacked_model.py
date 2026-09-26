"""
train_stacked_model.py
Builds and trains the StackingClassifier that combines Random Forest, XGBoost,
LightGBM, and CatBoost (base models) with Logistic Regression as the meta-model.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier
from sklearn.metrics import classification_report, roc_auc_score

RANDOM_STATE = 42


def build_stacking_classifier(rf, xgb, lgbm, cb, random_state: int = RANDOM_STATE,
                               cv: int = 5) -> StackingClassifier:
    """
    Construct (but do not fit) the stacking ensemble.
    Base models should be fresh, untrained instances OR already-trained
    instances — StackingClassifier re-fits clones of them internally
    during cross-validation regardless.
    """
    meta_model = LogisticRegression(max_iter=1000, random_state=random_state)

    stack_model = StackingClassifier(
        estimators=[
            ('rf', rf),
            ('xgb', xgb),
            ('lgbm', lgbm),
            ('cb', cb)
        ],
        final_estimator=meta_model,
        cv=cv,
        n_jobs=-1,
        passthrough=False
    )
    return stack_model


def train_stacked_model(rf, xgb, lgbm, cb, X_train_bal, y_train_bal,
                         random_state: int = RANDOM_STATE, cv: int = 5) -> StackingClassifier:
    """Build and fit the stacking ensemble on the balanced training data."""
    stack_model = build_stacking_classifier(rf, xgb, lgbm, cb, random_state, cv)
    stack_model.fit(X_train_bal, y_train_bal)
    return stack_model


def evaluate_stacked_model(stack_model, X_test, y_test):
    """Evaluate the trained stacking ensemble on the test set."""
    stack_preds = stack_model.predict(X_test)
    stack_proba = stack_model.predict_proba(X_test)[:, 1]

    print("=== Stacked Ensemble Results ===")
    print(classification_report(y_test, stack_preds, digits=4))
    print("ROC-AUC:", roc_auc_score(y_test, stack_proba))

    return stack_preds, stack_proba