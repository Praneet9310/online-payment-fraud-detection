# Online Payment Fraud Detection

Online payment fraud detection using a stacked ML ensemble, with explainable predictions and a React dashboard.

## Overview

Online payment fraud causes heavy financial losses, and fraudulent transactions are extremely rare compared to legitimate ones (about 0.07% in this dataset). This project builds a machine learning pipeline that handles the heavy class imbalance, trains four gradient-boosting and tree-based models, combines them in a stacked ensemble, and explains each prediction with SHAP.

## Features

- Data cleaning, feature engineering and stratified sampling
- Class imbalance handling with SMOTE
- Four base models: Random Forest, XGBoost, LightGBM and CatBoost
- Stacked ensemble that combines the base model predictions
- Evaluation with imbalance-aware metrics (precision, recall, F1, ROC-AUC, PR-AUC)
- SHAP explainability for global feature importance and single-transaction explanations
- React dashboard for visualizing results

## Tech Stack

- **Machine Learning:** Python, scikit-learn, XGBoost, LightGBM, CatBoost, imbalanced-learn (SMOTE)
- **Explainability:** SHAP
- **Data and Visualization:** pandas, NumPy, Matplotlib, Seaborn
- **Frontend:** React, Vite

## Project Structure

```
online-payment-fraud-detection/
├── frontend/          # React + Vite dashboard
├── notebooks/         # End-to-end pipeline notebook
├── src/
│   ├── data_preprocessing.py   # Cleaning, feature engineering, split and scaling
│   ├── train_base_models.py    # SMOTE and base model training functions
│   ├── train_stacked_model.py  # Stacked ensemble construction and training
│   ├── evaluate.py             # Metrics, confusion matrix, ROC and PR plots
│   ├── explainability.py       # SHAP summary and single-transaction explanations
│   └── utils.py                # Model and scaler save/load helpers
├── tools/             # Utility scripts
└── visualizations/    # Generated plots and charts
```

## Dataset

- Source: [add dataset link, e.g. the Kaggle "Online Payments Fraud Detection" dataset]
- File: `onlinefraud.csv` (about 493 MB, not included in this repo)
- Download it and place it at `data/onlinefraud.csv`

### Transaction types vs fraud

![Transaction Type vs Fraud](visualizations/eda_type_vs_fraud.png)

## Setup

```bash
git clone https://github.com/Praneet9310/online-payment-fraud-detection.git
cd online-payment-fraud-detection
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

## Usage

1. Place the dataset at `data/onlinefraud.csv`.
2. Open `notebooks/fraud_detection_pipeline.ipynb` and run all cells. This preprocesses the data, trains the base models and the stacked ensemble, evaluates them, and saves plots to `visualizations/` and models to `models/`.
3. Run the dashboard:

```bash
cd frontend
npm install
npm run dev
```

## Results

Evaluated on a stratified hold-out set of 10,000 transactions containing 13 fraud cases. Scores below are for the fraud class at the default 0.5 threshold.

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|-------|-----------|--------|----------|---------|--------|
| Random Forest | 0.1765 | 0.9231 | 0.2963 | 0.9965 | 0.7957 |
| XGBoost | 0.3000 | 0.9231 | 0.4528 | 0.9993 | 0.8944 |
| LightGBM | 0.3429 | 0.9231 | 0.5000 | 0.9991 | 0.8781 |
| CatBoost | 0.2609 | 0.9231 | 0.4068 | 0.9991 | 0.8851 |
| **Stacked Ensemble** | **0.4138** | 0.9231 | **0.5714** | 0.9975 | 0.8340 |

### Model comparison

![Model Comparison](visualizations/model_comparison_bar_chart.png)

### Confusion matrix (Stacked Ensemble)

![Confusion Matrix](visualizations/confusion_matrix_stack.png)

The stacked model catches 12 of 13 fraud cases, with 17 false alarms among 9,987 legitimate transactions.

### ROC and Precision-Recall curves

![ROC Curve Comparison](visualizations/roc_curve_comparison.png)

![Precision-Recall Curve Comparison](visualizations/pr_curve_comparison.png)

**Key observations**

- All models catch 12 of 13 fraud cases (92.3% recall).
- At the default threshold, the stacked ensemble has the highest precision and F1, meaning the fewest false alarms.
- On threshold-independent metrics (ROC-AUC and PR-AUC), XGBoost, LightGBM and CatBoost score as well as or better than the stack. The stack's advantage is therefore threshold-dependent, and tuning the threshold for each model is the fairest next comparison.
- Precision is low overall because fraud is extremely rare and SMOTE with the default threshold flags many legitimate transactions.

> **Note:** The hold-out set contains only 13 fraud cases, so a single prediction changes recall and precision noticeably. Results should be validated with cross-validation and a larger or time-based split.

## Explainability

SHAP is used to show which features drive predictions, both globally and for individual transactions (for example, `oldbalanceOrg` and `amount` increased the fraud probability for a flagged transaction).

### Global feature importance

![SHAP Summary](visualizations/shap_summary_plot.png)

### Single transaction explanation

![SHAP Single Transaction](visualizations/shap_single_transaction.png)

## Future Improvements

- Decision threshold tuning based on the cost of false positives and false negatives
- Stratified cross-validation and larger evaluation sets
- Real-time transaction scoring through an API
- Deployment of the dashboard and model service

## Author

**Praneet**
- GitHub: [Praneet9310](https://github.com/Praneet9310)
- LinkedIn: [praneet-s-344740329](https://linkedin.com/in/praneet-s-344740329)
