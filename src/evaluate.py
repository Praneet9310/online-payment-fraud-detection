"""
evaluate.py
Metrics, confusion matrix, ROC/PR curve, and model comparison visualizations
for the fraud detection project. All plots are saved to visualizations/.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, precision_recall_curve, auc,
    precision_score, recall_score, f1_score
)

VIS_DIR = "visualizations"


def ensure_vis_dir():
    os.makedirs(VIS_DIR, exist_ok=True)


def plot_confusion_matrix(y_test, preds, model_name: str = "Stacked Ensemble",
                           filename: str = "confusion_matrix_stack.png"):
    ensure_vis_dir()
    cm = confusion_matrix(y_test, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Legit', 'Fraud'])
    disp.plot(cmap='Blues')
    plt.title(f"Confusion Matrix - {model_name}")
    plt.savefig(os.path.join(VIS_DIR, filename), dpi=300, bbox_inches='tight')
    plt.close()


def plot_roc_curve_comparison(y_test, probas_dict: dict,
                               filename: str = "roc_curve_comparison.png"):
    """probas_dict: {model_name: predicted_probabilities}"""
    ensure_vis_dir()
    plt.figure(figsize=(8, 6))
    for name, proba in probas_dict.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend()
    plt.savefig(os.path.join(VIS_DIR, filename), dpi=300, bbox_inches='tight')
    plt.close()


def plot_pr_curve_comparison(y_test, probas_dict: dict,
                              filename: str = "pr_curve_comparison.png"):
    ensure_vis_dir()
    plt.figure(figsize=(8, 6))
    for name, proba in probas_dict.items():
        precision, recall, _ = precision_recall_curve(y_test, proba)
        pr_auc = auc(recall, precision)
        plt.plot(recall, precision, label=f"{name} (PR-AUC = {pr_auc:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve Comparison")
    plt.legend()
    plt.savefig(os.path.join(VIS_DIR, filename), dpi=300, bbox_inches='tight')
    plt.close()


def plot_model_comparison_bar_chart(y_test, preds_dict: dict,
                                     filename: str = "model_comparison_bar_chart.png"):
    """preds_dict: {model_name: predicted_labels}"""
    ensure_vis_dir()
    metrics_data = []
    for name, preds in preds_dict.items():
        metrics_data.append({
            'Model': name,
            'Precision': precision_score(y_test, preds),
            'Recall': recall_score(y_test, preds),
            'F1-Score': f1_score(y_test, preds)
        })
    metrics_df = pd.DataFrame(metrics_data).set_index('Model')
    metrics_df.plot(kind='bar', figsize=(10, 6))
    plt.title("Model Comparison: Precision, Recall, F1-Score")
    plt.ylabel("Score")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, filename), dpi=300, bbox_inches='tight')
    plt.close()
    return metrics_df


def roc_auc_comparison_table(y_test, probas_dict: dict) -> pd.DataFrame:
    from sklearn.metrics import roc_auc_score
    rows = [{"Model": name, "ROC-AUC": roc_auc_score(y_test, proba)}
            for name, proba in probas_dict.items()]
    return pd.DataFrame(rows)