# Online Payment Fraud Detection

Online payment fraud detection using a stacked ML ensemble, with explainable predictions and a React dashboard.

## Overview

Online payment fraud causes heavy financial losses, and fraudulent transactions are extremely rare compared to legitimate ones. This project builds a machine learning pipeline that detects fraudulent transactions using multiple base models combined through a stacked ensemble, and explains why each prediction was made.

## Features

- Data preprocessing and handling of class imbalance
- Multiple base models trained and compared
- Stacked ensemble model that combines the base model predictions
- Evaluation with metrics suited to imbalanced data (precision, recall, F1, ROC-AUC)
- Model explainability to show which features drive each prediction
- React dashboard for visualizing results

## Tech Stack

- **Machine Learning:** Python, scikit-learn, CatBoost, [XGBoost / LightGBM, if used]
- **Explainability:** [SHAP / LIME, whichever you used]
- **Data:** pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Frontend:** React, Vite

## Project Structure

```
fraud-detection-project/
├── frontend/          # React + Vite dashboard
├── notebooks/         # Experiments and end-to-end pipeline notebooks
├── src/
│   ├── data_preprocessing.py   # Cleaning, encoding, train/test split
│   ├── train_base_models.py    # Trains the individual base models
│   ├── train_stacked_model.py  # Trains the stacked ensemble
│   ├── evaluate.py             # Metrics and model comparison
│   ├── explainability.py       # Feature importance and explanations
│   └── utils.py                # Helper functions
├── tools/             # Utility scripts
└── visualizations/    # Generated plots and charts
```

## Dataset

- Source: [add link, e.g. the Kaggle "Online Payments Fraud Detection" dataset]
- File: `onlinefraud.csv`
- Download it and place it at `data/onlinefraud.csv` (the `data/` folder is not included in this repo).

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/Praneet9310/online-payment-fraud-detection.git
cd online-payment-fraud-detection
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

### 3. Add the dataset

Place `onlinefraud.csv` inside a `data/` folder in the project root.

## Usage

Run these from the project root, in order:

```bash
python src/train_base_models.py
python src/train_stacked_model.py
python src/evaluate.py
python src/explainability.py
```

Trained models are saved to the `models/` folder, which is not tracked in git.

### Run the dashboard

```bash
cd frontend
npm install
npm run dev
```

## Results

| Model | Precision | Recall | F1-Score | ROC-AUC |
|-------|-----------|--------|----------|---------|
| [Base model 1] | [ ] | [ ] | [ ] | [ ] |
| [Base model 2] | [ ] | [ ] | [ ] | [ ] |
| **Stacked Ensemble** | [ ] | [ ] | [ ] | [ ] |

## Screenshots

[Add dashboard and visualization screenshots here, e.g. `![Dashboard](visualizations/dashboard.png)`]

## Future Improvements

- Real-time transaction scoring through an API
- Deployment of the dashboard and model service
- Threshold tuning based on business cost of false positives and negatives

## Author

**Praneet**
- GitHub: [@Praneet9310](https://github.com/Praneet9310)
- LinkedIn: [praneet-s-344740329](https://linkedin.com/in/praneet-s-344740329)
