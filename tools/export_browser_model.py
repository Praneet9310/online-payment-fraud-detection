"""
export_browser_model.py

Trains the project's Random Forest offline (reusing src/data_preprocessing.py and
src/train_base_models.py) and exports a static artifact the React dashboard can
load and run with NO backend:

  frontend/public/model/fraud-model.json   metadata, metrics, curves, scaler
  frontend/public/model/trees.bin          compact binary forest

Inference in the browser averages per-tree leaf values, which is exactly what
sklearn's RandomForestClassifier.predict_proba does.

Run:
    .\\fraudenv\\Scripts\\python.exe tools\\export_browser_model.py
"""

import json
import os
import struct
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from data_preprocessing import (  # noqa: E402
    RANDOM_STATE,
    clean_data,
    preprocess_features,
    stratified_sample,
    validate_data,
)
from train_base_models import apply_smote  # noqa: E402

DATA_PATH = os.path.join(ROOT, "data", "onlinefraud.csv")
OUT_DIR = os.path.join(ROOT, "frontend", "public", "model")
JSON_NAME = "fraud-model.json"
BIN_NAME = "trees.bin"
VERIFY_NAME = "verify.json"

# nameOrig/nameDest are dropped by preprocess_features (see DROP_COLS), so they
# are excluded at read time. On 6.36M rows those two string columns alone cost
# well over a gigabyte of RAM and dominate parse time.
READ_COLUMNS = [
    "step", "type", "amount",
    "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest",
    "isFraud", "isFlaggedFraud",
]
READ_DTYPES = {
    "step": "int32",
    "type": "category",
    "amount": "float32",
    "oldbalanceOrg": "float32",
    "newbalanceOrig": "float32",
    "oldbalanceDest": "float32",
    "newbalanceDest": "float32",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}

CURVE_POINTS = 120
CALIBRATION_BINS = 10
PROBABILITY_BINS = 12

# data_preprocessing.SAMPLE_SIZE is 50,000, which yields only ~51 fraudulent
# rows after the 80/20 split. That is far too few to learn a usable classifier,
# so the stratified sample is widened here. The sampling function itself is
# unchanged, so the class ratio is still preserved exactly.
SAMPLE_SIZE = 500000


def pick_threshold(y_true, proba):
    """Youden's J threshold on the out-of-fold split (max TPR - FPR)."""
    fpr, tpr, thresholds = roc_curve(y_true, proba)
    finite = np.isfinite(thresholds)
    scores = tpr - fpr
    scores[~finite] = -np.inf
    best = int(np.argmax(scores))
    return float(thresholds[best]), float(fpr[best]), float(tpr[best])


def pick_f1_threshold(y_true, proba):
    """
    F1-optimal threshold from out-of-fold probabilities.

    Youden's J is a poor operating point on PaySim: with ~0.13% prevalence it
    happily returns a threshold near 0.07 that flags hundreds of legitimate
    payments. F1 balances the precision/recall trade-off the dashboard reports.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator, out=np.zeros_like(denominator), where=denominator > 0)
    usable = len(thresholds)
    best = int(np.argmax(f1[:usable]))
    threshold = float(thresholds[best])
    predicted = proba >= threshold
    return threshold, float(precision[best]), float(recall[best]), int(predicted.sum())


def downsample(x, y, limit):
    if len(x) <= limit:
        return [float(v) for v in x], [float(v) for v in y]
    picks = np.linspace(0, len(x) - 1, limit).astype(int)
    return [float(x[i]) for i in picks], [float(y[i]) for i in picks]


def calibration_curve_points(y_true, proba, bins):
    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.digitize(proba, edges[1:-1], right=True), 0, bins - 1)
    xs, ys = [], []
    for index in range(bins):
        mask = which == index
        if not mask.any():
            continue
        xs.append(float(proba[mask].mean()))
        ys.append(float(y_true[mask].mean()))
    return [{"x": round(x, 6), "y": round(y, 6)} for x, y in zip(xs, ys)]


def probability_histogram(proba, bins):
    counts, edges = np.histogram(proba, bins=bins, range=(0.0, 1.0))
    return [
        {"label": f"{edges[i]:.2f}-{edges[i + 1]:.2f}", "value": int(counts[i])}
        for i in range(len(counts))
    ]


def export_forest(model, path):
    """Flatten every tree into typed arrays and write one binary blob."""
    trees = model.estimators_
    counts = [tree.tree_.node_count for tree in trees]
    total = int(sum(counts))
    feature = np.empty(total, dtype=np.int32)
    threshold = np.empty(total, dtype=np.float32)
    left = np.empty(total, dtype=np.int32)
    right = np.empty(total, dtype=np.int32)
    leaf = np.empty(total, dtype=np.float32)
    offsets = []
    cursor = 0
    for tree, count in zip(trees, counts):
        offsets.append(cursor)
        base = cursor
        end = base + count
        feature[base:end] = tree.tree_.feature
        threshold[base:end] = tree.tree_.threshold
        children_left = tree.tree_.children_left
        children_right = tree.tree_.children_right
        left[base:end] = np.where(children_left == -1, -1, base + children_left)
        right[base:end] = np.where(children_right == -1, -1, base + children_right)
        values = tree.tree_.value
        leaf[base:end] = values[:, 0, 1].astype(np.float32)
        cursor = end

    sections = {
        "feature": feature,
        "threshold": threshold,
        "left": left,
        "right": right,
        "leaf": leaf,
        "treeOffset": np.array(offsets, dtype=np.int32),
    }
    blobs = {name: array.tobytes() for name, array in sections.items()}
    directory = {}
    payload = bytearray()
    int32_names = {"feature", "left", "right", "treeOffset"}
    for name, blob in blobs.items():
        padding = (-len(payload)) % 8
        payload.extend(b"\x00" * padding)
        directory[name] = {
            "offset": len(payload),
            "length": len(blob),
            "dtype": "int32" if name in int32_names else "float32",
        }
        payload.extend(blob)

    header = json.dumps({"trees": len(trees), "nodeCount": total, "arrays": directory}).encode("utf-8")
    with open(path, "wb") as handle:
        handle.write(struct.pack("<I", len(header)))
        handle.write(header)
        handle.write(payload)
    return {"trees": len(trees), "nodeCount": total, "bytes": os.path.getsize(path)}


def make_model():
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def out_of_fold_probabilities(X, y, folds=5):
    """Unsmoted out-of-fold probabilities, used only to pick the threshold."""
    from sklearn.model_selection import StratifiedKFold

    oof = np.zeros(len(y), dtype=float)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    for train_index, valid_index in splitter.split(X, y):
        X_fold, y_fold = apply_smote(X.iloc[train_index], y.iloc[train_index])
        oof[valid_index] = make_model().fit(X_fold, y_fold).predict_proba(X.iloc[valid_index])[:, 1]
    return oof


def verify_vectors(model, X, feature_names, count=12):
    """Reference inputs plus sklearn's own probability, so the JS port can be diffed."""
    picks = np.linspace(0, len(X) - 1, count).astype(int)
    rows = [{name: float(X.iloc[index][name]) for name in feature_names} for index in picks]
    expected = [float(value) for value in model.predict_proba(X.iloc[picks])[:, 1]]
    return {"features": feature_names, "rows": rows, "expectedProbability": expected}


def main():
    started = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    def log(message):
        print(message, flush=True)

    cache_path = os.path.join(ROOT, "artifacts", "rf_browser_cache.pkl")
    cached = None
    if os.path.exists(cache_path) and os.environ.get("REUSE_MODEL") == "1":
        import joblib

        log("[0/7] loading cached fit from artifacts/rf_browser_cache.pkl")
        cached = joblib.load(cache_path)

    if cached is not None:
        model = cached["model"]
        meta = cached["meta"]
        feature_names = meta["features"]
        log(f"      reusing model trained at {meta['trained_at']} ({model.n_estimators} trees)")
        log("[1-6/7] skipped (cached)")
        log("[7/7] exporting browser artifact")
        bin_path = os.path.join(OUT_DIR, BIN_NAME)
        forest_info = export_forest(model, bin_path)
        log(f"      {forest_info['trees']} trees, {forest_info['nodeCount']:,} nodes, {forest_info['bytes'] / 1e6:.1f} MB")
        json_path = os.path.join(OUT_DIR, JSON_NAME)
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(meta, handle, separators=(",", ":"))
        with open(os.path.join(OUT_DIR, VERIFY_NAME), "w", encoding="utf-8") as handle:
            json.dump(cached["verify"], handle, separators=(",", ":"))
        print("\nreused cached model ->", OUT_DIR, flush=True)
        return

    log("[1/7] loading dataset")
    df = pd.read_csv(DATA_PATH, usecols=READ_COLUMNS, dtype=READ_DTYPES)
    log(f"      {len(df):,} rows x {len(df.columns)} columns in {time.time() - started:.1f}s")

    log("[2/7] validating and cleaning")
    validation = validate_data(df)
    df = clean_data(df)
    log(f"      {len(df):,} rows after de-duplication ({time.time() - started:.1f}s)")

    log("[3/7] stratified sample + feature engineering")
    sample = stratified_sample(df, sample_size=SAMPLE_SIZE)
    features = preprocess_features(sample)
    feature_names = [c for c in features.columns if c != "isFraud"]
    target = features["isFraud"]
    X = features[feature_names]
    log(f"      sample {features.shape}, {int(target.sum())} fraud rows ({time.time() - started:.1f}s)")

    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X, target, test_size=0.2, stratify=target, random_state=RANDOM_STATE
    )
    log(f"      train {X_train.shape} ({int(y_train.sum())} fraud), test {X_test.shape} ({int(y_test.sum())} fraud)")

    log("[4/7] out-of-fold threshold selection (no test-set leakage)")
    threshold_started = time.time()
    oof = out_of_fold_probabilities(X_train, y_train)
    threshold, oof_precision, oof_recall, oof_flagged = pick_f1_threshold(y_train.values, oof)
    youden, _, _ = pick_threshold(y_train.values, oof)
    log(f"      F1-optimal threshold {threshold:.4f} (precision {oof_precision:.4f}, recall {oof_recall:.4f}, {oof_flagged:,} flagged of {len(oof):,}) in {time.time() - threshold_started:.1f}s")
    log(f"      Youden J would pick {youden:.4f}, which over-flags on this prevalence")

    log("[5/7] SMOTE balancing (training split only) and final fit")
    X_train_bal, y_train_bal = apply_smote(X_train, y_train)
    log(f"      balanced {X_train_bal.shape}, {int(y_train_bal.sum())} fraud rows")
    fit_started = time.time()
    model = make_model().fit(X_train_bal, y_train_bal)
    log(f"      fitted in {time.time() - fit_started:.1f}s")

    log("[6/7] evaluating on the untouched test split")
    proba = model.predict_proba(X_test)[:, 1]
    half_preds = (proba >= 0.5).astype(int)
    preds = (proba >= threshold).astype(int)
    log(f"      at threshold {threshold:.4f}: precision {precision_score(y_test, preds, zero_division=0):.4f}, recall {recall_score(y_test, preds, zero_division=0):.4f}, accuracy {accuracy_score(y_test, preds):.4f}")
    log(f"      at 0.5:          precision {precision_score(y_test, half_preds, zero_division=0):.4f}, recall {recall_score(y_test, half_preds, zero_division=0):.4f}, accuracy {accuracy_score(y_test, half_preds):.4f}")


    fpr, tpr, _ = roc_curve(y_test, proba)
    precision, recall, _ = precision_recall_curve(y_test, proba)
    roc_x, roc_y = downsample(fpr, tpr, CURVE_POINTS)
    pr_x, pr_y = downsample(recall, precision, CURVE_POINTS)

    importance = sorted(
        ({"feature": name, "importance": float(value)} for name, value in zip(feature_names, model.feature_importances_)),
        key=lambda item: item["importance"],
        reverse=True,
    )

    type_dummies = {
        name: name.replace("type_", "")
        for name in feature_names
        if name.startswith("type_")
    }

    log("[7/7] exporting browser artifact")
    bin_path = os.path.join(OUT_DIR, BIN_NAME)
    forest_info = export_forest(model, bin_path)
    log(f"      {forest_info['trees']} trees, {forest_info['nodeCount']:,} nodes, {forest_info['bytes'] / 1e6:.1f} MB")

    meta = {
        "model_id": "rf-browser-v1",
        "model_name": "Random Forest classifier",
        "description": (
            "Random Forest trained offline on the project's PaySim pipeline "
            "(stratified sample, SMOTE on the training split only, one-hot transaction type). "
            "Inference runs in this browser from the exported forest; no backend is involved."
        ),
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "random_state": RANDOM_STATE,
        "features": feature_names,
        "type_dummies": type_dummies,
        "source_rows": int(len(df)),
        "sample_size": int(len(sample)),
        "fraud_rows_in_sample": int(target.sum()),
        "train_rows": int(len(X_train_bal)),
        "test_rows": int(len(X_test)),
        "metrics": {
            "accuracy": round(float(accuracy_score(y_test, preds)), 6),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 6),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 6),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 6),
            "roc_auc": round(float(roc_auc_score(y_test, proba)), 6),
            "pr_auc": round(float(average_precision_score(y_test, proba)), 6),
            "brier": round(float(brier_score_loss(y_test, proba)), 8),
            "accuracy_at_0_5": round(float(accuracy_score(y_test, half_preds)), 6),
            "precision_at_0_5": round(float(precision_score(y_test, half_preds, zero_division=0)), 6),
            "recall_at_0_5": round(float(recall_score(y_test, half_preds, zero_division=0)), 6),
        },
        "confusion_matrix": confusion_matrix(y_test, preds, labels=[0, 1]).astype(int).tolist(),

        "curves": {
            "roc": [{"x": round(x, 6), "y": round(y, 6)} for x, y in zip(roc_x, roc_y)],
            "pr": [{"x": round(x, 6), "y": round(y, 6)} for x, y in zip(pr_x, pr_y)],
            "calibration": calibration_curve_points(y_test, proba, CALIBRATION_BINS),
            "probability_distribution": probability_histogram(proba, PROBABILITY_BINS),
        },
        "feature_importance": importance,
        "threshold": round(float(threshold), 4),
        "threshold_selection": {
            "method": "F1-optimal on 5-fold out-of-fold predictions from the training split",
            "out_of_fold_precision": round(float(oof_precision), 6),
            "out_of_fold_recall": round(float(oof_recall), 6),
            "youden_j_alternative": round(float(youden), 4),
        },
        "risk_bands": {
            "high": round(min(0.85, max(threshold * 1.6, threshold + 0.1)), 4),
            "critical": round(min(0.98, max(threshold * 3, threshold + 0.3)), 4),
        },
        "baseline": {
            "fraud_rate": round(float(target.mean()), 8),
            "note": "Mean feature vector from the training sample, used for browser-side attribution.",
        },
        "validation": {
            "rows": int(validation["shape"][0]),
            "columns": int(validation["shape"][1]),
            "missing": int(sum(validation["missing_values"].values())),
            "duplicates": int(validation["duplicate_rows"]),
        },
    }
    meta["baseline_vector"] = {
        name: round(float(X_train_bal[name].mean()), 6) for name in feature_names
    }

    json_path = os.path.join(OUT_DIR, JSON_NAME)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, separators=(",", ":"))

    reference = verify_vectors(model, X_test, feature_names)
    verify_path = os.path.join(OUT_DIR, VERIFY_NAME)
    with open(verify_path, "w", encoding="utf-8") as handle:
        json.dump(reference, handle, separators=(",", ":"))

    import joblib

    with open(cache_path, "wb") as handle:
        joblib.dump({"model": model, "meta": meta, "verify": reference}, handle)
    log(f"      cached fit -> {cache_path}")

    print("\nmetrics:", json.dumps(meta["metrics"], indent=2), flush=True)
    print("threshold:", meta["threshold"], meta["threshold_selection"], flush=True)
    print("confusion:", meta["confusion_matrix"], flush=True)
    print(f"json {os.path.getsize(json_path) / 1e6:.2f} MB, bin {forest_info['bytes'] / 1e6:.1f} MB", flush=True)
    print(f"done in {time.time() - started:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
