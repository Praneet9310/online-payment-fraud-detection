"""
data_preprocessing.py
Loading, validation, stratified sampling, and preprocessing for the
Online Payment Fraud Detection project (PaySim dataset).

Note: Feature engineering (balanceDiffOrig, amountToBalanceRatio, etc.) was
deliberately excluded after diagnostic testing showed these derived features
functioned as a near-direct leak of the target label (isFraud), due to
PaySim's deterministic fraud-generation logic. Only raw dataset columns
plus one-hot encoded transaction type are used.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
SAMPLE_SIZE = 50000

NUM_COLS = ['step', 'amount', 'oldbalanceOrg', 'newbalanceOrig',
            'oldbalanceDest', 'newbalanceDest']

DROP_COLS = ['nameOrig', 'nameDest', 'isFlaggedFraud']


def load_data(path: str) -> pd.DataFrame:
    """Load the raw PaySim CSV file."""
    df = pd.read_csv(path)
    return df


def validate_data(df: pd.DataFrame) -> dict:
    """Run basic data validation checks and return a summary dict."""
    summary = {
        "shape": df.shape,
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "fraud_distribution": df['isFraud'].value_counts().to_dict(),
        "fraud_percentage": float(df['isFraud'].mean() * 100),
    }
    return summary


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate rows if any exist."""
    return df.drop_duplicates()


def stratified_sample(df: pd.DataFrame, sample_size: int = SAMPLE_SIZE,
                       random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Return a stratified sample preserving the isFraud ratio."""
    df_sample, _ = train_test_split(
        df,
        train_size=sample_size,
        stratify=df['isFraud'],
        random_state=random_state
    )
    return df_sample


def preprocess_features(df_sample: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode 'type' and drop non-predictive identifier columns.
    No engineered balance-difference features are created (see module docstring).
    """
    df_fe = df_sample.copy()
    df_fe = pd.get_dummies(df_fe, columns=['type'], drop_first=True)
    df_fe = df_fe.drop(columns=[c for c in DROP_COLS if c in df_fe.columns])
    return df_fe


def split_and_scale(df_fe: pd.DataFrame, test_size: float = 0.2,
                     random_state: int = RANDOM_STATE):
    """
    Split into train/test (stratified) and scale numeric columns.
    Returns X_train, X_test, y_train, y_test, fitted scaler.
    """
    X = df_fe.drop('isFraud', axis=1)
    y = df_fe['isFraud']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[NUM_COLS] = scaler.fit_transform(X_train[NUM_COLS])
    X_test[NUM_COLS] = scaler.transform(X_test[NUM_COLS])

    return X_train, X_test, y_train, y_test, scaler


def run_full_preprocessing_pipeline(csv_path: str):
    """
    Convenience function running the entire preprocessing pipeline end to end.
    Returns X_train, X_test, y_train, y_test, scaler, validation_summary.
    """
    df = load_data(csv_path)
    validation_summary = validate_data(df)
    df = clean_data(df)
    df_sample = stratified_sample(df)
    df_fe = preprocess_features(df_sample)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(df_fe)
    return X_train, X_test, y_train, y_test, scaler, validation_summary


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler, summary = run_full_preprocessing_pipeline(
        "data/onlinefraud.csv"
    )
    print("Validation summary:", summary)
    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)