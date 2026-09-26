"""
explainability.py
SHAP-based explainability: global feature importance and single-transaction
explanations for the fraud detection model.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import shap

VIS_DIR = "visualizations"


def ensure_vis_dir():
    os.makedirs(VIS_DIR, exist_ok=True)


def generate_shap_summary(tree_model, X_test, filename: str = "shap_summary_plot.png"):
    """
    Create a SHAP TreeExplainer for a trained tree-based model (e.g. XGBoost)
    and save a global feature-importance summary plot.
    Returns the explainer and shap_values for reuse in single-prediction explanations.
    """
    ensure_vis_dir()
    explainer = shap.TreeExplainer(tree_model)
    shap_values = explainer.shap_values(X_test)

    shap.summary_plot(shap_values, X_test, show=False)
    plt.savefig(os.path.join(VIS_DIR, filename), dpi=300, bbox_inches='tight')
    plt.close()

    return explainer, shap_values


def explain_single_transaction(explainer, shap_values, X_test, index: int,
                                filename: str = "shap_single_transaction.png"):
    """
    Save a SHAP force plot explaining one specific transaction's prediction,
    and return the top 3 contributing features in human-readable form.
    """
    ensure_vis_dir()

    shap.force_plot(
        explainer.expected_value, shap_values[index], X_test.iloc[index],
        matplotlib=True, show=False
    )
    plt.savefig(os.path.join(VIS_DIR, filename), dpi=300, bbox_inches='tight')
    plt.close()

    row_shap = shap_values[index]
    feature_names = X_test.columns
    top_idx = np.argsort(np.abs(row_shap))[::-1][:3]

    top_features = []
    for i in top_idx:
        direction = "increased" if row_shap[i] > 0 else "decreased"
        top_features.append(
            f"{feature_names[i]} (value={X_test.iloc[index][feature_names[i]]:.2f}) "
            f"{direction} fraud probability"
        )
    return top_features


def find_first_flagged_transaction(preds):
    """Return the index of the first transaction predicted as fraud (1), or None."""
    fraud_indices = np.where(preds == 1)[0]
    return int(fraud_indices[0]) if len(fraud_indices) > 0 else None