import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";

const VITE_ENV = (() => {
  try {
    return import.meta.env || {};
  } catch {
    return {};
  }
})();

const API_BASE_URL = String(VITE_ENV.VITE_API_BASE_URL || "").replace(/\/$/, "");
const API_ENDPOINTS = {
  health: VITE_ENV.VITE_API_HEALTH || "/api/health",
  dataset: VITE_ENV.VITE_API_DATASET || "/api/dataset",
  sample: VITE_ENV.VITE_API_SAMPLE || "/api/dataset/sample",
  model: VITE_ENV.VITE_API_MODEL || "/api/model",
  train: VITE_ENV.VITE_API_TRAIN || "/api/model/train",
  predict: VITE_ENV.VITE_API_PREDICT || "/api/predict",
};
const API_ENABLED = Boolean(
  API_BASE_URL ||
    VITE_ENV.VITE_API_PROXY === "true" ||
    Object.values(API_ENDPOINTS).some((endpoint) => /^https?:\/\//i.test(endpoint)),
);

const LOCAL_SAMPLE_URL = VITE_ENV.VITE_LOCAL_SAMPLE_URL || "/onlinefraud-sample.csv";
const LOCAL_SAMPLE_NAME = "onlinefraud-sample.csv";
const LOCAL_ROW_LIMIT = 250000;
const LOCAL_UPLOAD_BYTE_LIMIT = 32 * 1024 * 1024;
const AMOUNT_BIN_COUNT = 8;
const LOCAL_MODEL_META_URL = VITE_ENV.VITE_LOCAL_MODEL_META || "/model/fraud-model.json";
const LOCAL_MODEL_BIN_URL = VITE_ENV.VITE_LOCAL_MODEL_BIN || "/model/trees.bin";
const FOREST_INT32_ARRAYS = new Set(["feature", "left", "right", "treeOffset"]);

const REQUIRED_COLUMNS = [
  "step",
  "type",
  "amount",
  "nameOrig",
  "oldbalanceOrg",
  "newbalanceOrig",
  "nameDest",
  "oldbalanceDest",
  "newbalanceDest",
  "isFraud",
  "isFlaggedFraud",
];
const VALID_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"];
const WORKFLOW = [
  { id: "upload", label: "UPLOAD", section: "dataset", detail: "Load a PaySim CSV" },
  { id: "understand", label: "UNDERSTAND", section: "intelligence", detail: "Inspect data quality" },
  { id: "train", label: "TRAIN", section: "training", detail: "Fit the fraud engine" },
  { id: "explore", label: "EXPLORE", section: "analytics", detail: "Review model evidence" },
  { id: "analyze", label: "ANALYZE", section: "analyzer", detail: "Score a transaction" },
  { id: "risk", label: "RISK", section: "risk", detail: "Decide with context" },
];
const TRAINING_STAGES = [
  "Preparing data",
  "Preprocessing",
  "Feature engineering",
  "Training model",
  "Probability calibration",
  "Evaluating model",
  "Model ready",
];
const METHODOLOGY = [
  { label: "DATA", title: "Transaction evidence", text: "PaySim-format payment records with the required raw fields." },
  { label: "FEATURES", title: "Signal preparation", text: "Validated transaction fields are transformed by the connected training pipeline." },
  { label: "PREPROCESS", title: "Structured inputs", text: "Numeric scaling and categorical encoding keep model inputs consistent." },
  { label: "MODEL", title: "Fraud classifier", text: "The connected service trains the configured tree-based fraud model." },
  { label: "PROBABILITY", title: "Calibrated signal", text: "The model returns a fraud probability for decision support." },
  { label: "RISK", title: "Operational context", text: "A tunable threshold maps probability into an auditable risk band." },
];
const DEFAULT_TRANSACTION = {
  type: "TRANSFER",
  amount: 10000,
  step: 100,
  oldbalanceOrg: 10000,
  newbalanceOrig: 0,
  oldbalanceDest: 0,
  newbalanceDest: 10000,
};
const DEFAULT_THRESHOLD = 0.5;
const COLOR_MAP = {
  LOW: "#16a34a",
  MEDIUM: "#d97706",
  HIGH: "#e05260",
  CRITICAL: "#b91c1c",
};
const NUMBER_FORMAT = new Intl.NumberFormat("en-US");
const DECIMAL_FORMAT = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });

const THEME_STORAGE_KEY = "fraud-detection-theme";
const DARK_QUERY = "(prefers-color-scheme: dark)";

function readStoredTheme() {
  try {
    const stored = window.localStorage.getItem(THEME_STORAGE_KEY);
    return stored === "dark" || stored === "light" ? stored : null;
  } catch {
    return null;
  }
}

function systemTheme() {
  if (typeof window === "undefined" || !window.matchMedia) return "light";
  return window.matchMedia(DARK_QUERY).matches ? "dark" : "light";
}

function initialTheme() {
  return readStoredTheme() || systemTheme();
}

const FEATURE_LABELS = {
  step: "Step",
  amount: "Amount",
  oldbalanceOrg: "Sender old balance",
  newbalanceOrig: "Sender new balance",
  oldbalanceDest: "Receiver old balance",
  newbalanceDest: "Receiver new balance",
  type_CASH_OUT: "Type = CASH_OUT",
  type_DEBIT: "Type = DEBIT",
  type_PAYMENT: "Type = PAYMENT",
  type_TRANSFER: "Type = TRANSFER",
};

let localForestPromise = null;

function decodeForest(arrayBuffer) {
  if (!arrayBuffer || arrayBuffer.byteLength < 4) throw new Error("The model artifact is empty or truncated.");
  const view = new DataView(arrayBuffer);
  const bytes = new Uint8Array(arrayBuffer);
  const headerLength = view.getUint32(0, true);
  if (headerLength <= 0 || 4 + headerLength + 8 > arrayBuffer.byteLength) {
    throw new Error("The model artifact header could not be read.");
  }
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(4, 4 + headerLength)));
  const base = 4 + headerLength;
  const arrays = {};
  for (const [name, spec] of Object.entries(header.arrays)) {
    const start = base + spec.offset;
    const slice = bytes.subarray(start, start + spec.length);
    if (slice.byteLength !== spec.length) throw new Error(`Model array "${name}" is incomplete.`);
    arrays[name] = FOREST_INT32_ARRAYS.has(name) || spec.dtype === "int32"
      ? new Int32Array(slice.buffer, slice.byteOffset, spec.length / 4)
      : new Float32Array(slice.buffer, slice.byteOffset, spec.length / 4);
  }
  return { trees: header.trees, nodeCount: header.nodeCount, ...arrays };
}

function forestProbability(forest, vector) {
  let total = 0;
  for (let tree = 0; tree < forest.trees; tree += 1) {
    let node = forest.treeOffset[tree];
    for (let depth = 0; depth < 256; depth += 1) {
      const feature = forest.feature[node];
      if (feature < 0) {
        total += forest.leaf[node];
        break;
      }
      node = vector[feature] <= forest.threshold[node] ? forest.left[node] : forest.right[node];
    }
  }
  return total / forest.trees;
}

function attributeByBaselineSubstitution(forest, meta, vector) {
  const baseline = meta.features.map((name) => numberValue(meta.baseline_vector?.[name]) ?? 0);
  const reference = forestProbability(forest, baseline);
  const groups = [];
  meta.features.forEach((name, index) => {
    if (name.startsWith("type_")) {
      const existing = groups.find((group) => group.key === "__type");
      if (existing) existing.indexes.push(index);
      else groups.push({ key: "__type", label: "Transaction type", indexes: [index] });
      return;
    }
    groups.push({ key: name, label: FEATURE_LABELS[name] || name, indexes: [index] });
  });
  const activeType = meta.features.reduce((found, name, index) => {
    if (found || !name.startsWith("type_") || vector[index] !== 1) return found;
    return name.slice(5);
  }, null);
  return groups
    .map((group) => {
      const substituted = vector.slice();
      group.indexes.forEach((index) => { substituted[index] = 0; });
      return {
        feature: group.label,
        label: group.label,
        delta: reference - forestProbability(forest, substituted),
        rawValue: group.key === "__type" ? activeType || "CASH_IN" : vector[group.indexes[0]],
      };
    })
    .filter((item) => item.delta !== 0)
    .sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta));
}

function localFeatureVector(meta, transaction) {
  const numeric = {
    step: numberValue(transaction.step) ?? 0,
    amount: numberValue(transaction.amount) ?? 0,
    oldbalanceOrg: numberValue(transaction.oldbalanceOrg) ?? 0,
    newbalanceOrig: numberValue(transaction.newbalanceOrig) ?? 0,
    oldbalanceDest: numberValue(transaction.oldbalanceDest) ?? 0,
    newbalanceDest: numberValue(transaction.newbalanceDest) ?? 0,
  };
  return meta.features.map((name) => {
    if (Object.prototype.hasOwnProperty.call(numeric, name)) return numeric[name];
    if (name.startsWith("type_")) return name.slice(5) === transaction.type ? 1 : 0;
    return 0;
  });
}

function loadLocalForest(onStage) {
  if (localForestPromise) return localForestPromise;
  localForestPromise = (async () => {
    onStage?.("Preparing data");
    const metaResponse = await fetch(LOCAL_MODEL_META_URL, { cache: "no-store" });
    if (!metaResponse.ok) throw new Error("No trained model artifact was found. Run tools/export_browser_model.py.");
    const meta = await metaResponse.json();
    onStage?.("Preprocessing");
    onStage?.("Feature engineering");
    const binaryResponse = await fetch(LOCAL_MODEL_BIN_URL, { cache: "no-store" });
    if (!binaryResponse.ok) throw new Error("The exported forest could not be downloaded.");
    onStage?.("Training model");
    const buffer = await binaryResponse.arrayBuffer();
    const forest = decodeForest(buffer);
    if (!forest.treeOffset || forest.treeOffset.length !== forest.trees) {
      throw new Error("The exported forest is missing its tree index.");
    }
    onStage?.("Probability calibration");
    onStage?.("Evaluating model");
    return { forest, meta };
  })().catch((error) => {
    localForestPromise = null;
    throw error;
  });
  return localForestPromise;
}

function numberValue(value) {
  if (typeof value === "number") return Number.isFinite(value) ? value : null;
  if (typeof value === "string" && value.trim() !== "") {
    const parsed = Number(value.replace(/%/g, "").replace(/,/g, ""));
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function percentageValue(value) {
  const parsed = numberValue(value);
  if (parsed === null) return null;
  return parsed >= 0 && parsed <= 1 ? parsed * 100 : parsed;
}

function probabilityValue(value) {
  const parsed = numberValue(value);
  if (parsed === null) return null;
  return parsed > 1 ? parsed / 100 : parsed;
}

function unwrapPayload(payload) {
  let value = payload;
  if (value && typeof value === "object" && !Array.isArray(value)) {
    if (value.data !== undefined) value = value.data;
    if (value && typeof value === "object" && value.result !== undefined) value = value.result;
  }
  return value || {};
}

function firstValue(source, keys) {
  if (!source || typeof source !== "object") return undefined;
  for (const key of keys) {
    if (source[key] !== undefined && source[key] !== null) return source[key];
  }
  return undefined;
}

function normalizeBoolean(value) {
  if (typeof value === "boolean") return value;
  if (typeof value === "number") return value !== 0;
  if (typeof value === "string") {
    return ["true", "fraud", "fraudulent", "1", "yes"].includes(value.toLowerCase());
  }
  return null;
}

function normalizeStats(root) {
  const stats = root.stats || root.summary || root.dataset_stats || root;
  const shape = stats.shape || root.shape;
  const shapeRows = Array.isArray(shape) ? numberValue(shape[0]) : numberValue(firstValue(shape, ["rows", "height"]));
  const shapeColumns = Array.isArray(shape) ? numberValue(shape[1]) : numberValue(firstValue(shape, ["columns", "width", "features"]));
  const missingRaw = firstValue(stats, ["missing", "missing_values", "missing_value_count", "null_count"]);
  const missingObject = missingRaw && typeof missingRaw === "object" && !Array.isArray(missingRaw)
    ? Object.values(missingRaw).reduce((total, value) => total + (numberValue(value) || 0), 0)
    : numberValue(missingRaw);
  const distribution = stats.fraud_distribution || stats.fraudDistribution || {};
  const fraud = numberValue(firstValue(stats, ["fraud", "fraudulent", "fraud_count", "fraudulent_count", "fraud_transactions"]))
    ?? numberValue(firstValue(distribution, ["1", "fraud", "fraudulent"]));
  const legitimate = numberValue(firstValue(stats, ["legitimate", "legit", "legitimate_count", "legit_count", "non_fraud"]))
    ?? numberValue(firstValue(distribution, ["0", "legitimate", "legit", "non_fraud"]));
  const reportedFraudPercent = numberValue(firstValue(stats, ["fraud_pct", "fraud_percentage", "fraud_percent"]));
  const reportedFraudRate = probabilityValue(firstValue(stats, ["fraud_rate"]));
  const reportedFraudPct = reportedFraudPercent ?? (reportedFraudRate === null ? null : reportedFraudRate * 100);
  const classTotal = fraud !== null && legitimate !== null ? fraud + legitimate : null;
  const fraudPct = reportedFraudPct ?? (classTotal && classTotal > 0 ? (fraud / classTotal) * 100 : null);
  return {
    rows: numberValue(firstValue(stats, ["rows", "transactions", "total_rows", "row_count", "count"])) ?? shapeRows,
    columns: numberValue(firstValue(stats, ["columns", "features", "column_count"])) ?? (Array.isArray(stats.features) ? stats.features.length : shapeColumns),
    missing: missingObject,
    duplicates: numberValue(firstValue(stats, ["duplicates", "duplicate_rows", "duplicate_count"])),
    fraud,
    legitimate,
    fraudPct,
    sampleSize: numberValue(firstValue(stats, ["sample_size", "sample_used", "sampled_rows", "training_rows"])),
  };
}

function normalizeBarSeries(input) {
  if (Array.isArray(input)) {
    return input
      .map((item, index) => {
        if (Array.isArray(item)) {
          return { label: String(item[0] ?? `Item ${index + 1}`), value: numberValue(item[1]) };
        }
        const label = firstValue(item, ["label", "name", "type", "key", "category", "feature"]);
        const value = numberValue(firstValue(item, ["value", "count", "total", "amount", "importance", "transactions"]));
        return { label: String(label ?? `Item ${index + 1}`), value };
      })
      .filter((item) => item.value !== null);
  }
  if (input && typeof input === "object") {
    if (Array.isArray(input.data)) return normalizeBarSeries(input.data);
    return Object.entries(input)
      .map(([label, value]) => ({ label, value: numberValue(value) }))
      .filter((item) => item.value !== null);
  }
  return [];
}

function normalizePoints(input) {
  if (Array.isArray(input)) {
    return input
      .map((item) => {
        if (Array.isArray(item)) return { x: numberValue(item[0]), y: numberValue(item[1]) };
        return {
          x: numberValue(firstValue(item, ["x", "fpr", "recall", "predicted", "bin"])),
          y: numberValue(firstValue(item, ["y", "tpr", "precision", "actual"])),
        };
      })
      .filter((item) => item.x !== null && item.y !== null);
  }
  if (input && typeof input === "object") {
    const xs = input.x || input.fpr || input.recall || input.predicted || input.bin;
    const ys = input.y || input.tpr || input.precision || input.actual;
    if (Array.isArray(xs) && Array.isArray(ys)) {
      return xs
        .map((x, index) => ({ x: numberValue(x), y: numberValue(ys[index]) }))
        .filter((item) => item.x !== null && item.y !== null);
    }
  }
  return [];
}

function normalizeFeatureItems(input) {
  return normalizeBarSeries(input)
    .map((item) => ({ feature: item.label, importance: item.value }))
    .filter((item) => item.importance !== null);
}

function normalizeExplanation(input) {
  if (!Array.isArray(input)) return [];
  return input
    .map((item) => {
      if (!item || typeof item !== "object") return null;
      const feature = firstValue(item, ["feature", "name", "key", "factor"]);
      const delta = numberValue(firstValue(item, ["prob_delta", "probability_delta", "delta", "risk_change"]));
      const shap = numberValue(firstValue(item, ["shap_value", "shap", "sv", "contribution", "value"]));
      const rawValue = firstValue(item, ["value", "input_value", "transaction_value", "input"]);
      if (!feature || (delta === null && shap === null)) return null;
      return {
        feature: String(feature),
        delta,
        shap,
        rawValue: rawValue === undefined ? null : rawValue,
        unit: delta === null ? "SHAP contribution" : "probability points",
      };
    })
    .filter(Boolean);
}

function normalizeMatrix(input) {
  if (!Array.isArray(input) || input.length === 0 || !Array.isArray(input[0])) return null;
  return input.map((row) => row.map((value) => numberValue(value)));
}

function normalizeMetrics(input) {
  const source = input && typeof input === "object" ? input : {};
  const aliases = {
    Accuracy: ["Accuracy", "accuracy"],
    Precision: ["Precision", "precision"],
    Recall: ["Recall", "recall"],
    "F1 Score": ["F1", "f1", "F1 Score", "f1_score"],
    "ROC-AUC": ["ROC-AUC", "roc_auc", "rocAuc", "auc"],
    "PR-AUC": ["PR-AUC", "pr_auc", "prAuc", "average_precision"],
    Brier: ["Brier", "brier", "brier_score"],
  };
  return Object.entries(aliases).reduce((result, [label, keys]) => {
    const value = numberValue(firstValue(source, keys));
    if (value !== null) result[label] = value;
    return result;
  }, {});
}

function normalizeDatasetResponse(payload, file) {
  const root = unwrapPayload(payload);
  const stats = normalizeStats(root);
  const chartSource = root.charts || root.distributions || root.analytics || root.dataset_intelligence || {};
  const charts = {
    typeDistribution: normalizeBarSeries(
      firstValue(chartSource, ["typeDistribution", "type_distribution", "transactionTypes", "transaction_types", "volumeByType"]) || root.type_distribution,
    ),
    amountDistribution: normalizeBarSeries(
      firstValue(chartSource, ["amountDistribution", "amount_distribution", "amountHistogram", "amount_histogram"]) || root.amount_distribution,
    ),
    fraudByType: normalizeBarSeries(
      firstValue(chartSource, ["fraudByType", "fraud_by_type", "fraudCountByType"]) || root.fraud_by_type,
    ),
    missingByColumn: normalizeBarSeries(
      firstValue(chartSource, ["missingByColumn", "missing_by_column", "missingValues"]) || root.missing_by_column,
    ),
  };
  const ready = [stats.rows, stats.columns, stats.fraud, stats.legitimate, stats.fraudPct].some((value) => value !== null);
  return {
    id: firstValue(root, ["dataset_id", "id", "datasetId"]) || null,
    name: firstValue(root, ["name", "filename", "file_name", "dataset_name"]) || file?.name || "Connected dataset",
    source: firstValue(root, ["source", "origin"]) || (file ? "upload" : "sample"),
    stats,
    charts,
    raw: root,
    ready,
  };
}

function riskBandsForThreshold(threshold, stored) {
  const value = Math.max(0, Math.min(1, numberValue(threshold) ?? DEFAULT_THRESHOLD));
  const source = stored && typeof stored === "object" ? stored : {};
  let high = numberValue(firstValue(source, ["high", "medium", "medium_threshold"]));
  let critical = numberValue(firstValue(source, ["critical", "high_threshold"]));
  if (high === null || high <= value || high >= 1) high = Math.max(0.75, value);
  if (critical === null || critical <= high || critical > 1) critical = Math.max(0.9, high);
  return { threshold: value, high, critical };
}

function riskFromProbability(probability, threshold, stored) {
  const bands = riskBandsForThreshold(threshold, stored);
  if (probability < bands.threshold) return "LOW";
  if (probability < bands.high) return "MEDIUM";
  if (probability < bands.critical) return "HIGH";
  return "CRITICAL";
}

function normalizeModelResponse(payload) {
  const root = unwrapPayload(payload);
  const nestedModel = root.model && typeof root.model === "object" ? root.model : null;
  const source = nestedModel ? { ...root, ...nestedModel } : root;
  const evaluation = source.evaluation || source.metrics_data || {};
  const metrics = normalizeMetrics(source.metrics || evaluation.metrics || evaluation);
  const curves = source.curves || evaluation.curves || {};
  const threshold = numberValue(firstValue(source, ["threshold", "decision_threshold", "recommended_threshold"]));
  const riskBands = firstValue(source, ["risk_bands", "riskBands", "bands"]) || null;
  const featureImportance = normalizeFeatureItems(
    source.feature_importance || source.featureImportance || source.explainability?.feature_importance,
  );
  const confusionMatrix = normalizeMatrix(
    source.confusion_matrix || source.confusionMatrix || evaluation.confusion_matrix,
  );
  const rocCurve = normalizePoints(curves.roc || curves.roc_curve || source.roc_curve || source.rocCurve);
  const precisionRecallCurve = normalizePoints(curves.pr || curves.precision_recall || source.precision_recall_curve || source.pr_curve);
  const calibrationCurve = normalizePoints(curves.calibration || source.calibration_curve);
  const probabilityDistribution = normalizeBarSeries(
    curves.probability_distribution || source.probability_distribution || curves.probabilityDistribution,
  );
  const status = String(firstValue(source, ["status", "state"]) || "").toLowerCase();
  const ready = source.ready === true || source.model_ready === true || ["ready", "trained", "active", "complete", "completed"].includes(status) || Object.keys(metrics).length > 0 || Boolean(source.trained_at || source.trainedAt || source.model_id);
  return {
    id: firstValue(source, ["model_id", "id", "modelId"]) || null,
    name: firstValue(source, ["model_name", "modelName", "model_type", "modelType", "name"]) || "Random Forest classifier",
    description: firstValue(source, ["description", "model_description", "modelDescription"]) || "Class-balanced tree ensemble with probability calibration and structured preprocessing.",
    trainedAt: firstValue(source, ["trained_at", "trainedAt", "created_at"]) || null,
    threshold: threshold ?? DEFAULT_THRESHOLD,
    recommendedThreshold: threshold ?? DEFAULT_THRESHOLD,
    hasTunedThreshold: threshold !== null,
    riskBands,
    metrics,
    featureImportance,
    confusionMatrix,
    rocCurve,
    precisionRecallCurve,
    calibrationCurve,
    probabilityDistribution,
    raw: source,
    ready,
  };
}

function normalizePredictionResponse(payload, threshold, model) {
  const root = unwrapPayload(payload);
  const nested = root.prediction && typeof root.prediction === "object" ? root.prediction : null;
  const source = nested ? { ...root, ...nested } : root;
  const probability = probabilityValue(
    firstValue(source, ["proba", "probability", "fraud_probability", "fraudProbability", "risk_probability"]),
  );
  const riskScore = numberValue(firstValue(source, ["risk_score", "riskScore"]));
  const resolvedProbability = probability ?? (riskScore === null ? null : Math.max(0, Math.min(1, riskScore / 100)));
  if (resolvedProbability === null) throw new Error("The prediction service did not return a fraud probability.");
  const explanation = normalizeExplanation(
    firstValue(source, ["explanation", "explanations", "shap", "shap_values", "contributions", "factors"]),
  );
  const declaredMethod = firstValue(source, ["explanation_method", "explanationMethod", "method"]);
  const explanationMethod = String(
    declaredMethod || (explanation.length && explanation.every((item) => item.shap !== null && item.delta === null) ? "SHAP" : explanation.length ? "Baseline substitution" : "None"),
  );
  const returnedClass = normalizeBoolean(firstValue(source, ["is_fraud", "isFraud", "fraudulent", "predicted_fraud"]));
  const predictedClass = firstValue(source, ["predicted_class", "predictedClass", "classification"]);
  const classFromText = typeof predictedClass === "string" ? normalizeBoolean(predictedClass) : null;
  return {
    probability: Math.max(0, Math.min(1, resolvedProbability)),
    riskScore: riskScore ?? Math.round(resolvedProbability * 100),
    riskLevel: String(firstValue(source, ["risk_level", "riskLevel"]) || riskFromProbability(resolvedProbability, threshold, model?.riskBands)).toUpperCase(),
    isFraud: returnedClass ?? classFromText ?? resolvedProbability >= threshold,
    threshold: numberValue(firstValue(source, ["threshold", "decision_threshold"])) ?? threshold,
    baseRisk: percentageValue(firstValue(source, ["base_risk", "baseRisk", "expected_risk"])),
    explanation,
    explanationMethod,
    explanationText: firstValue(source, ["explanation_text", "explanationText", "summary"]) || null,
    raw: source,
  };
}

function buildApiUrl(path) {
  if (/^https?:\/\//i.test(path)) return path;
  return `${API_BASE_URL}${path.startsWith("/") ? path : `/${path}`}`;
}

async function request(endpoint, options = {}) {
  if (!API_ENABLED) throw new Error("No API connection is configured. Set VITE_API_BASE_URL or enable the Vite proxy.");
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), options.timeout || 60000);
  const headers = { Accept: "application/json", ...(options.headers || {}) };
  const isFormData = typeof FormData !== "undefined" && options.body instanceof FormData;
  if (options.body && !isFormData && !headers["Content-Type"]) headers["Content-Type"] = "application/json";
  try {
    const response = await fetch(buildApiUrl(endpoint), { ...options, headers, signal: controller.signal });
    const text = await response.text();
    let payload = text;
    try {
      payload = text ? JSON.parse(text) : {};
    } catch {
      payload = { message: text };
    }
    if (!response.ok) {
      const message = payload?.detail || payload?.message || payload?.error || `Request failed with status ${response.status}.`;
      throw new Error(String(message));
    }
    return payload;
  } catch (error) {
    if (error.name === "AbortError") throw new Error("The backend request timed out. Please try again.", { cause: error });
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}

function splitCsvRow(line) {
  const cells = [];
  let value = "";
  let quoted = false;
  for (let position = 0; position < line.length; position += 1) {
    const char = line[position];
    if (quoted) {
      if (char === '"') {
        if (line[position + 1] === '"') {
          value += '"';
          position += 1;
        } else {
          quoted = false;
        }
      } else {
        value += char;
      }
    } else if (char === '"') {
      quoted = true;
    } else if (char === ",") {
      cells.push(value);
      value = "";
    } else {
      value += char;
    }
  }
  cells.push(value);
  return cells.map((cell) => cell.trim());
}

function parseCsvHeader(line) {
  return splitCsvRow(line.replace(/^\uFEFF/, ""));
}

function missingColumnMessage(missing) {
  return `Missing required column${missing.length > 1 ? "s" : ""}: ${missing.join(", ")}.`;
}

async function inspectCsvFile(file) {
  const text = await file.slice(0, 131072).text();
  const firstLine = text.split(/\r?\n/).find((line) => line.trim()) || "";
  const columns = parseCsvHeader(firstLine);
  const missing = REQUIRED_COLUMNS.filter((column) => !columns.includes(column));
  if (!firstLine || columns.length < 2) throw new Error("The file is empty or does not contain a readable CSV header.");
  if (missing.length) throw new Error(missingColumnMessage(missing));
  return { columns };
}

function describeSeries(counts) {
  return [...counts.entries()]
    .sort((left, right) => right[1] - left[1])
    .map(([label, value]) => ({ label, value }));
}

function formatAmountBin(value) {
  if (value >= 1000000) return `${(value / 1000000).toFixed(1)}M`;
  if (value >= 1000) return `${(value / 1000).toFixed(1)}k`;
  return String(Math.round(value * 100) / 100);
}

function buildAmountBins(amounts) {
  if (amounts.length === 0) return [];
  const sorted = [...amounts].sort((left, right) => left - right);
  const binCount = Math.min(AMOUNT_BIN_COUNT, sorted.length);
  const counts = new Array(binCount).fill(0);
  const lowerEdges = [];
  for (let bin = 0; bin < binCount; bin += 1) {
    const start = Math.floor((bin / binCount) * sorted.length);
    const end = Math.floor(((bin + 1) / binCount) * sorted.length);
    lowerEdges.push(sorted[Math.min(start, sorted.length - 1)]);
    for (let position = start; position < end; position += 1) counts[bin] += 1;
  }
  const maxAmount = sorted[sorted.length - 1];
  return counts.map((value, bin) => {
    const low = lowerEdges[bin];
    const high = bin === binCount - 1 ? maxAmount : lowerEdges[bin + 1];
    return { label: `${formatAmountBin(low)}-${formatAmountBin(high)}`, value };
  });
}

function buildLocalDatasetPayload(text, name) {
  const lines = text.split(/\r?\n/);
  const headerAt = lines.findIndex((line) => line.trim());
  if (headerAt === -1) throw new Error("The dataset is empty.");
  const columns = parseCsvHeader(lines[headerAt]);
  const missing = REQUIRED_COLUMNS.filter((column) => !columns.includes(column));
  if (columns.length < 2) throw new Error("The dataset does not contain a readable CSV header.");
  if (missing.length) throw new Error(missingColumnMessage(missing));
  const columnAt = Object.fromEntries(columns.map((column, position) => [column, position]));
  const typeCounts = new Map();
  const fraudTypeCounts = new Map();
  const missingCounts = new Map();
  const seenRows = new Set();
  const amounts = [];
  let rows = 0;
  let fraud = 0;
  let missingCells = 0;
  let duplicates = 0;
  let malformed = 0;
  let truncated = false;
  for (let lineAt = headerAt + 1; lineAt < lines.length; lineAt += 1) {
    const line = lines[lineAt];
    if (!line.trim()) continue;
    if (rows >= LOCAL_ROW_LIMIT) {
      truncated = true;
      break;
    }
    const cells = splitCsvRow(line);
    if (cells.length < columns.length) {
      malformed += 1;
      continue;
    }
    rows += 1;
    const type = cells[columnAt.type] || "UNKNOWN";
    typeCounts.set(type, (typeCounts.get(type) || 0) + 1);
    const flag = cells[columnAt.isFraud].toLowerCase();
    const isFraud = flag === "1" || flag === "true" || flag === "yes";
    if (isFraud) {
      fraud += 1;
      fraudTypeCounts.set(type, (fraudTypeCounts.get(type) || 0) + 1);
    }
    const amount = numberValue(cells[columnAt.amount]);
    if (amount !== null) amounts.push(amount);
    for (const column of columns) {
      const cell = cells[columnAt[column]];
      if (cell === undefined || cell === "") {
        missingCells += 1;
        missingCounts.set(column, (missingCounts.get(column) || 0) + 1);
      }
    }
    const signature = cells.join("\u0001");
    if (seenRows.has(signature)) duplicates += 1;
    else seenRows.add(signature);
  }
  if (rows === 0) throw new Error("The dataset has a valid header but no readable transaction rows.");
  return {
    source: "local",
    name: name || LOCAL_SAMPLE_NAME,
    stats: {
      rows,
      columns: columns.length,
      missing: missingCells,
      duplicates,
      fraud,
      legitimate: rows - fraud,
      fraud_pct: (fraud / rows) * 100,
      sample_size: rows,
    },
    charts: {
      typeDistribution: describeSeries(typeCounts),
      amountDistribution: buildAmountBins(amounts),
      fraudByType: describeSeries(fraudTypeCounts),
      missingByColumn: describeSeries(missingCounts).slice(0, REQUIRED_COLUMNS.length),
    },
    local: { truncated, rowLimit: LOCAL_ROW_LIMIT, malformedRows: malformed, rowLimitReached: rows >= LOCAL_ROW_LIMIT },
  };
}

async function loadLocalSample() {
  let response;
  try {
    response = await fetch(LOCAL_SAMPLE_URL, { cache: "no-store" });
  } catch (error) {
    throw new Error(`The bundled sample at ${LOCAL_SAMPLE_URL} could not be read. Restart the Vite dev server.`, { cause: error });
  }
  if (!response.ok) throw new Error(`The bundled sample at ${LOCAL_SAMPLE_URL} returned HTTP ${response.status}.`);
  const payload = buildLocalDatasetPayload(await response.text(), LOCAL_SAMPLE_NAME);
  const normalized = normalizeDatasetResponse(payload);
  if (!normalized.ready) throw new Error("The bundled sample did not produce usable dataset statistics.");
  return normalized;
}

function useReducedMotion() {
  const [reduced, setReduced] = useState(false);
  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return undefined;
    const query = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setReduced(query.matches);
    update();
    query.addEventListener?.("change", update);
    return () => query.removeEventListener?.("change", update);
  }, []);
  return reduced;
}

function useTheme() {
  const [theme, setTheme] = useState(initialTheme);
  const hasStoredTheme = useRef(readStoredTheme() !== null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.documentElement.style.colorScheme = theme;
  }, [theme]);

  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return undefined;
    const query = window.matchMedia(DARK_QUERY);
    const update = () => {
      if (hasStoredTheme.current) return;
      setTheme(query.matches ? "dark" : "light");
    };
    query.addEventListener?.("change", update);
    return () => query.removeEventListener?.("change", update);
  }, []);

  const toggleTheme = useCallback(() => {
    const next = theme === "dark" ? "light" : "dark";
    hasStoredTheme.current = true;
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, next);
    } catch {
      // storage unavailable, theme still applies for this session
    }
    setTheme(next);
  }, [theme]);

  return [theme, toggleTheme];
}

function useReveal() {
  const ref = useRef(null);
  const [visible, setVisible] = useState(false);
  useEffect(() => {
    const node = ref.current;
    if (!node || typeof IntersectionObserver === "undefined") {
      setVisible(true);
      return undefined;
    }
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setVisible(true);
          observer.disconnect();
        }
      },
      { threshold: 0.12 },
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  return [ref, visible];
}

function Reveal({ children, className = "", delayMs = 0 }) {
  const [ref, visible] = useReveal();
  return (
    <div ref={ref} className={`reveal ${visible ? "is-visible" : ""} ${className}`} style={{ "--reveal-delay": `${delayMs}ms` }}>
      {children}
    </div>
  );
}

function AnimatedNumber({ value, decimals = 0, prefix = "", suffix = "" }) {
  const reduced = useReducedMotion();
  const [display, setDisplay] = useState(null);
  const previous = useRef(null);
  const target = numberValue(value);
  useEffect(() => {
    if (target === null) {
      previous.current = null;
      return undefined;
    }
    if (reduced) {
      previous.current = target;
      return undefined;
    }
    const from = previous.current ?? 0;
    const start = typeof performance === "undefined" ? Date.now() : performance.now();
    let frame;
    const tick = (now) => {
      const elapsed = now - start;
      const progress = Math.min(1, elapsed / 900);
      const eased = 1 - Math.pow(1 - progress, 3);
      setDisplay(from + (target - from) * eased);
      if (progress < 1) frame = requestAnimationFrame(tick);
      else previous.current = target;
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [target, reduced]);
  const current = reduced ? target : display;
  if (target === null || current === null || current === undefined) return <span>—</span>;
  const formatted = decimals > 0 ? current.toFixed(decimals) : NUMBER_FORMAT.format(Math.round(current));
  return <span>{prefix}{formatted}{suffix}</span>;
}

const ICONS = {
  shield: <><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10Z" /><path d="m9 12 2 2 4-4" /></>,
  grid: <><rect x="3" y="3" width="7" height="7" rx="1" /><rect x="14" y="3" width="7" height="7" rx="1" /><rect x="3" y="14" width="7" height="7" rx="1" /><rect x="14" y="14" width="7" height="7" rx="1" /></>,
  database: <><ellipse cx="12" cy="5" rx="8" ry="3" /><path d="M4 5v7c0 1.7 3.6 3 8 3s8-1.3 8-3V5" /><path d="M4 12v7c0 1.7 3.6 3 8 3s8-1.3 8-3v-7" /></>,
  brain: <><path d="M9.5 4.5A3.5 3.5 0 0 0 6 8v.3A3.5 3.5 0 0 0 4.5 15 3.5 3.5 0 0 0 9 19h1.5" /><path d="M14.5 4.5A3.5 3.5 0 0 1 18 8v.3a3.5 3.5 0 0 1 1.5 6.7A3.5 3.5 0 0 1 15 19h-1.5" /><path d="M12 4v16M8 8h2M14 11h2M8 14h2" /></>,
  activity: <path d="M3 12h4l2-7 4 14 2-7h6" />,
  upload: <><path d="M12 16V4" /><path d="m7 9 5-5 5 5" /><path d="M5 20h14" /></>,
  file: <><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z" /><path d="M14 2v6h6M8 13h8M8 17h5" /></>,
  check: <path d="m5 12 4 4L19 6" />,
  checkCircle: <><circle cx="12" cy="12" r="9" /><path d="m8 12 2.5 2.5L16 9" /></>,
  alert: <><path d="m12 3 9 17H3L12 3Z" /><path d="M12 9v4M12 16h.01" /></>,
  lock: <><rect x="5" y="10" width="14" height="11" rx="2" /><path d="M8 10V7a4 4 0 0 1 8 0v3" /></>,
  spark: <><path d="m12 3-1.5 5.5L5 10l5.5 1.5L12 17l1.5-5.5L19 10l-5.5-1.5L12 3Z" /><path d="m19 16-.7 2.3L16 19l2.3.7L19 22l.7-2.3L22 19l-2.3-.7L19 16Z" /></>,
  arrow: <><path d="M5 12h14" /><path d="m13 6 6 6-6 6" /></>,
  chevron: <path d="m6 9 6 6 6-6" />,
  download: <><path d="M12 3v12" /><path d="m7 10 5 5 5-5" /><path d="M4 20h16" /></>,
  search: <><circle cx="11" cy="11" r="7" /><path d="m20 20-4-4" /></>,
  sliders: <><path d="M4 6h16M4 12h16M4 18h16" /><circle cx="9" cy="6" r="2" /><circle cx="15" cy="12" r="2" /><circle cx="11" cy="18" r="2" /></>,
  zap: <path d="m13 2-9 12h7l-1 8 9-12h-7l1-8Z" />,
  chart: <><path d="M4 19V5M4 19h16" /><path d="m7 15 3-4 3 2 4-6" /></>,
  layers: <><path d="m12 3 9 5-9 5-9-5 9-5Z" /><path d="m3 12 9 5 9-5M3 16l9 5 9-5" /></>,
  eye: <><path d="M2.5 12s3.5-6 9.5-6 9.5 6 9.5 6-3.5 6-9.5 6-9.5-6-9.5-6Z" /><circle cx="12" cy="12" r="2.5" /></>,
  x: <><path d="m6 6 12 12M18 6 6 18" /></>,
  refresh: <><path d="M20 11a8 8 0 0 0-14.9-3L3 11" /><path d="M3 5v6h6M4 13a8 8 0 0 0 14.9 3L21 13" /><path d="M21 19v-6h-6" /></>,
  cpu: <><rect x="6" y="6" width="12" height="12" rx="2" /><rect x="9" y="9" width="6" height="6" /><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M18 9h4M2 15h4M18 15h4" /></>,
  target: <><circle cx="12" cy="12" r="8" /><circle cx="12" cy="12" r="3" /><path d="M12 2v3M12 19v3M2 12h3M19 12h3" /></>,
  scan: <><path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3" /><path d="M7 12h10" /></>,
  info: <><circle cx="12" cy="12" r="9" /><path d="M12 11v5M12 8h.01" /></>,
  code: <><path d="m8 9-3 3 3 3M16 9l3 3-3 3M14 5l-4 14" /></>,
  menu: <><path d="M4 6h16M4 12h16M4 18h16" /></>,
  sun: <><circle cx="12" cy="12" r="4.2" /><path d="M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5.2 5.2l1.6 1.6M17.2 17.2l1.6 1.6M18.8 5.2l-1.6 1.6M6.8 17.2l-1.6 1.6" /></>,
  moon: <path d="M20.4 14.6A8.6 8.6 0 0 1 9.4 3.6a8.6 8.6 0 1 0 11 11Z" />,
};

function Icon({ name, size = 20, strokeWidth = 1.8, className = "" }) {
  return (
    <svg className={className} width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={strokeWidth} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {ICONS[name] || ICONS.spark}
    </svg>
  );
}

function scrollToSection(id, reduced) {
  document.getElementById(id)?.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "start" });
}

function statusTone(value) {
  if (["ready", "online", "active", "result", "complete", "clean", "local"].includes(value)) return "good";
  if (["training", "loading", "uploading", "validating", "analyzing", "processing", "warning", "checking"].includes(value)) return "warn";
  if (["error", "danger", "fraud", "critical"].includes(value)) return "danger";
  return "neutral";
}

function StatusDot({ tone = "neutral", pulse = false }) {
  return <span className={`status-dot status-${tone} ${pulse ? "is-pulsing" : ""}`} aria-hidden="true" />;
}

function StatusBar({ apiStatus, datasetState, modelState, analysisState, onRefresh }) {
  const items = [
    { label: "System", value: "Online", tone: "online", pulse: true, icon: "activity" },
    { label: "Dataset", value: datasetState === "ready" ? "Ready" : datasetState === "validated" ? "Structure checked" : datasetState === "error" ? "Error" : "Awaiting data", tone: datasetState === "ready" ? "ready" : datasetState === "error" ? "error" : datasetState === "validated" ? "processing" : "standby", pulse: ["uploading", "loading", "validating"].includes(datasetState), icon: "database" },
    { label: "Model", value: modelState === "ready" ? "Ready" : modelState === "training" ? "Training" : modelState === "error" ? "Error" : "Not trained", tone: modelState === "ready" ? "ready" : modelState === "training" ? "processing" : modelState === "error" ? "error" : "standby", pulse: modelState === "training", icon: "brain" },
    { label: "Fraud Engine", value: modelState === "ready" ? "Active" : analysisState === "analyzing" ? "Scanning" : "Standby", tone: modelState === "ready" ? "active" : analysisState === "analyzing" ? "processing" : "standby", pulse: analysisState === "analyzing" || modelState === "ready", icon: "shield" },
  ];
  return (
    <div className="status-strip panel" aria-label="System status">
      {items.map((item) => (
        <div className="status-item" key={item.label}>
          <div className={`status-icon status-icon-${statusTone(item.tone)}`}><Icon name={item.icon} size={17} /></div>
          <div className="status-copy"><span>{item.label}</span><strong>{item.value}</strong></div>
          <StatusDot tone={statusTone(item.tone)} pulse={item.pulse} />
        </div>
      ))}
      <button type="button" className={`api-status ${statusTone(apiStatus.tone)}`} onClick={onRefresh} aria-label="Recheck service connection" title="Recheck service connection"><StatusDot tone={statusTone(apiStatus.tone)} pulse={apiStatus.tone === "online"} /><span>{apiStatus.label}</span><Icon name="refresh" size={13} className="api-status-refresh" /></button>
    </div>
  );
}

function WorkflowTimeline({ activeIndex, onNavigate }) {
  return (
    <section className="workflow-section section-block" aria-labelledby="workflow-title">
      <div className="workflow-heading">
        <div><span className="eyebrow">OPERATING WORKFLOW</span><h2 id="workflow-title">From raw transactions to a defensible decision</h2></div>
        <span className="workflow-caption">Follow the evidence at every stage</span>
      </div>
      <div className="workflow-track panel">
        {WORKFLOW.map((step, index) => {
          const completed = index < activeIndex;
          const active = index === activeIndex;
          return (
            <Fragment key={step.id}>
              <button type="button" className={`workflow-step ${completed ? "is-complete" : ""} ${active ? "is-active" : ""}`} onClick={() => onNavigate(step.section)} aria-current={active ? "step" : undefined}>
                <span className="workflow-number">{completed ? <Icon name="check" size={15} strokeWidth={2.4} /> : String(index + 1).padStart(2, "0")}</span>
                <span className="workflow-label">{step.label}</span>
                <span className="workflow-detail">{step.detail}</span>
              </button>
              {index < WORKFLOW.length - 1 && <span className={`workflow-connector ${index < activeIndex ? "is-complete" : ""}`} aria-hidden="true" />}
            </Fragment>
          );
        })}
      </div>
    </section>
  );
}

function SectionHeading({ eyebrow, title, description, icon = "grid", aside, titleId }) {
  return (
    <div className="section-heading">
      <div className="section-heading-main">
        <div className="section-icon"><Icon name={icon} size={21} /></div>
        <div><span className="eyebrow">{eyebrow}</span><h2 id={titleId}>{title}</h2>{description && <p>{description}</p>}</div>
      </div>
      {aside && <div className="section-aside">{aside}</div>}
    </div>
  );
}

function PanelTitle({ title, subtitle, badge, icon = "chart" }) {
  return (
    <div className="panel-title-row">
      <div className="panel-title-main"><div className="mini-icon"><Icon name={icon} size={16} /></div><div><h3>{title}</h3>{subtitle && <span>{subtitle}</span>}</div></div>
      {badge && <span className="panel-badge">{badge}</span>}
    </div>
  );
}

function MetricCard({ icon, label, value, decimals = 0, suffix = "", prefix = "", text, accent = "blue", detail, bar }) {
  return (
    <div className={`metric-card panel metric-${accent}`}>
      <div className="metric-top"><div className="metric-icon"><Icon name={icon} size={18} /></div>{detail && <span className="metric-detail">{detail}</span>}</div>
      <span className="metric-label">{label}</span>
      <strong className="metric-value">{text || <AnimatedNumber value={value} decimals={decimals} prefix={prefix} suffix={suffix} />}</strong>
      {bar !== undefined && bar !== null && <div className="metric-progress"><span style={{ width: `${Math.max(0, Math.min(100, numberValue(bar) || 0))}%` }} /></div>}
    </div>
  );
}

function EmptyState({ icon = "database", title, message, action }) {
  return (
    <div className="empty-state panel">
      <div className="empty-icon"><Icon name={icon} size={24} /></div>
      <div><strong>{title}</strong><p>{message}</p></div>
      {action}
    </div>
  );
}

function ChartCard({ title, subtitle, badge, icon, children, empty, emptyMessage = "Chart data will appear once a dataset is loaded." }) {
  return (
    <div className="chart-card panel">
      <PanelTitle title={title} subtitle={subtitle} badge={badge} icon={icon} />
      {empty ? <div className="chart-empty"><Icon name="chart" size={22} /><span>{emptyMessage}</span></div> : children}
    </div>
  );
}

function DonutChart({ fraud, legitimate }) {
  const fraudValue = numberValue(fraud);
  const legitimateValue = numberValue(legitimate);
  const total = (fraudValue || 0) + (legitimateValue || 0);
  if (fraudValue === null || legitimateValue === null || total <= 0) return <div className="chart-empty small"><Icon name="chart" size={20} /><span>Fraud distribution is not available.</span></div>;
  const fraudPercent = (fraudValue / total) * 100;
  const circumference = 2 * Math.PI * 54;
  const fraudLength = (fraudPercent / 100) * circumference;
  return (
    <div className="donut-layout">
      <div className="donut-visual" role="img" aria-label={`${fraudPercent.toFixed(3)} percent fraudulent transactions`}>
        <svg viewBox="0 0 140 140" aria-hidden="true">
          <circle className="donut-track" cx="70" cy="70" r="54" />
          <circle className="donut-segment" cx="70" cy="70" r="54" style={{ "--segment-length": `${fraudLength}px`, "--circumference": `${circumference}px`, "--target-offset": `${-circumference + fraudLength}px` }} />
        </svg>
        <div className="donut-center"><strong><AnimatedNumber value={fraudPercent} decimals={3} suffix="%" /></strong><span>fraud rate</span></div>
      </div>
      <div className="donut-legend">
        <div><span className="legend-dot dot-red" /><span>Fraudulent</span><strong><AnimatedNumber value={fraudValue} /></strong></div>
        <div><span className="legend-dot dot-blue" /><span>Legitimate</span><strong><AnimatedNumber value={legitimateValue} /></strong></div>
        <div><span className="legend-dot dot-muted" /><span>Total sample</span><strong><AnimatedNumber value={total} /></strong></div>
      </div>
    </div>
  );
}

function VerticalBars({ data, valueLabel = "Transactions", emptyMessage = "No distribution data returned." }) {
  if (!data.length) return <div className="chart-empty small"><Icon name="chart" size={20} /><span>{emptyMessage}</span></div>;
  const max = Math.max(...data.map((item) => item.value), 1);
  return (
    <div className="vertical-chart" role="img" aria-label={valueLabel}>
      <div className="bar-grid" aria-hidden="true"><span /><span /><span /><span /></div>
      <div className="bar-columns">
        {data.map((item, index) => (
          <div className="bar-column" key={`${item.label}-${index}`} title={`${item.label}: ${NUMBER_FORMAT.format(item.value)}`}>
            <span className="bar-tooltip"><AnimatedNumber value={item.value} /></span>
            <div className="bar-track"><span className="bar-fill" style={{ height: `${Math.max(3, (item.value / max) * 100)}%`, "--bar-delay": `${index * 70}ms` }} /></div>
            <span className="bar-label">{item.label}</span>
          </div>
        ))}
      </div>
      <div className="axis-caption">{valueLabel}</div>
    </div>
  );
}

function HistogramChart({ data }) {
  return <VerticalBars data={data} valueLabel="Amount observations" emptyMessage="Amount distribution will appear from the loaded dataset." />;
}

function QualityPanel({ stats }) {
  const missing = numberValue(stats.missing);
  const duplicates = numberValue(stats.duplicates);
  const known = missing !== null || duplicates !== null;
  const clean = missing !== null && duplicates !== null && missing === 0 && duplicates === 0;
  const columns = numberValue(stats.columns);
  return (
    <div className="quality-panel">
      <div className={`quality-orb ${clean ? "is-clean" : known ? "is-warning" : "is-pending"}`}><Icon name={clean ? "checkCircle" : known ? "alert" : "info"} size={24} /></div>
      <div className="quality-copy"><strong>{clean ? "Dataset quality is clean" : known ? "Review dataset quality" : "Quality report pending"}</strong><span>{known ? "Validation signals are derived from the loaded dataset." : "Load a dataset to inspect missing values and duplicates."}</span></div>
      <div className="quality-stats">
        <div><span>Missing values</span><strong>{missing === null ? "—" : <AnimatedNumber value={missing} />}</strong></div>
        <div><span>Duplicate rows</span><strong>{duplicates === null ? "—" : <AnimatedNumber value={duplicates} />}</strong></div>
        <div><span>Columns</span><strong>{columns === null ? "—" : <AnimatedNumber value={columns} />}</strong></div>
      </div>
    </div>
  );
}

function MissingValuesChart({ data, missing }) {
  if (data.length) return <VerticalBars data={data} valueLabel="Missing values by column" />;
  const value = numberValue(missing);
  if (value === null) return <div className="chart-empty small"><Icon name="chart" size={20} /><span>Missing-value detail is not available.</span></div>;
  return <div className="single-stat-visual"><div className="single-stat-number"><AnimatedNumber value={value} /></div><span>missing values in the source response</span><div className="quality-track"><span style={{ width: "0%" }} /></div></div>;
}

function DatasetIntelligence({ dataset }) {
  const { stats, charts } = dataset;
  return (
    <div className="intelligence-block">
      <div className="subsection-heading"><div><span className="eyebrow">DATASET INTELLIGENCE</span><h3>Understand the signal before modeling</h3></div><span className="live-chip"><span className="live-chip-dot" />{dataset.source === "local" ? "Browser evidence" : "Backend evidence"}</span></div>
      <div className="chart-grid chart-grid-two">
        <Reveal delayMs={20}><ChartCard title="Fraud vs legitimate" subtitle="Class balance in the processed sample" icon="target" badge="Distribution"><DonutChart fraud={stats.fraud} legitimate={stats.legitimate} /></ChartCard></Reveal>
        <Reveal delayMs={80}><ChartCard title="Fraud rate" subtitle="Observed share of fraudulent transactions" icon="activity" badge="Quality">{stats.fraudPct === null ? <div className="chart-empty small"><Icon name="chart" size={20} /><span>Fraud rate is not available.</span></div> : <div className="rate-visual"><div className="rate-ring" style={{ "--rate": `${Math.max(0, Math.min(100, stats.fraudPct))}%` }}><div><strong><AnimatedNumber value={stats.fraudPct} decimals={3} suffix="%" /></strong><span>of sample</span></div></div><p>Class balance is calculated from the dataset response, not a placeholder score.</p></div>}</ChartCard></Reveal>
        <Reveal delayMs={140}><ChartCard title="Transaction type distribution" subtitle="Volume grouped by PaySim transaction type" icon="layers" badge="Volume"><VerticalBars data={charts.typeDistribution} /></ChartCard></Reveal>
        <Reveal delayMs={200}><ChartCard title="Transaction amount distribution" subtitle={dataset.source === "local" ? "Equal-frequency bins computed in this browser" : "Binned from the loaded dataset"} icon="chart" badge="Histogram"><HistogramChart data={charts.amountDistribution} /></ChartCard></Reveal>
        <Reveal delayMs={260}><ChartCard title="Fraud count by type" subtitle="Observed fraud volume by category" icon="alert" badge="Signal"><VerticalBars data={charts.fraudByType} valueLabel="Fraudulent transactions" /></ChartCard></Reveal>
        <Reveal delayMs={320}><ChartCard title="Missing values" subtitle="Data completeness signals" icon="database" badge="Quality"><MissingValuesChart data={charts.missingByColumn} missing={stats.missing} /></ChartCard></Reveal>
      </div>
      <Reveal delayMs={380}><QualityPanel stats={stats} /></Reveal>
    </div>
  );
}

function datasetSourceLabel(source) {
  if (source === "local") return "Local sample";
  if (source === "sample") return "Sample source";
  return "Uploaded source";
}

function DatasetReady({ dataset, onReset }) {
  const { stats } = dataset;
  const localSummary = Boolean(dataset.raw?.local);
  return (
    <div className="dataset-ready-block">
      <Reveal>
        <div className="dataset-ready panel">
          <div className="dataset-ready-icon"><Icon name="checkCircle" size={25} /></div>
          <div className="dataset-ready-copy"><span className="eyebrow">DATASET READY</span><h3>{dataset.name}</h3><p>{localSummary ? `Summarized in this browser from ${stats.rows.toLocaleString("en-US")} real rows. No data was uploaded.` : "Validated and available for the connected analysis pipeline."}</p></div>
          <div className="dataset-ready-meta"><span><StatusDot tone="good" />{datasetSourceLabel(dataset.source)}</span><span><Icon name="lock" size={14} />{localSummary ? "Stays in this browser" : "Private session"}</span></div>
          <button type="button" className="icon-button" onClick={onReset} aria-label="Remove dataset"><Icon name="x" size={18} /></button>
        </div>
      </Reveal>
      <div className="metric-grid dataset-metrics">
        <Reveal delayMs={20}><MetricCard icon="database" label="Transactions" value={stats.rows} accent="blue" detail="rows" /></Reveal>
        <Reveal delayMs={60}><MetricCard icon="layers" label="Columns" value={stats.columns} accent="teal" detail="fields" /></Reveal>
        <Reveal delayMs={100}><MetricCard icon="alert" label="Missing values" value={stats.missing} accent="amber" detail="source" /></Reveal>
        <Reveal delayMs={140}><MetricCard icon="refresh" label="Duplicates" value={stats.duplicates} accent="slate" detail="rows" /></Reveal>
        <Reveal delayMs={180}><MetricCard icon="shield" label="Fraudulent" value={stats.fraud} accent="red" detail="sample" /></Reveal>
        <Reveal delayMs={220}><MetricCard icon="checkCircle" label="Legitimate" value={stats.legitimate} accent="green" detail="sample" /></Reveal>
        <Reveal delayMs={260}><MetricCard icon="target" label="Fraud rate" value={stats.fraudPct} decimals={3} suffix="%" accent="coral" detail="observed" /></Reveal>
        <Reveal delayMs={300}><MetricCard icon="cpu" label="Sample used" value={stats.sampleSize} accent="indigo" detail="rows" /></Reveal>
      </div>
      <DatasetIntelligence dataset={dataset} />
    </div>
  );
}

function DropZone({ file, dragActive, datasetState, uploadProgress, onBrowse, onDrop, onDragEnter, onDragLeave }) {
  const stateLabel = datasetState === "uploading" ? "Uploading securely" : datasetState === "validating" ? "Validating structure" : datasetState === "validated" ? "Structure checked" : datasetState === "error" ? "Upload needs attention" : "Drop a transaction dataset here";
  return (
    <div className={`dropzone ${dragActive ? "is-dragging" : ""} ${datasetState === "error" ? "has-error" : ""}`} onDragEnter={onDragEnter} onDragOver={onDragEnter} onDragLeave={onDragLeave} onDrop={(event) => { event.preventDefault(); event.stopPropagation(); onDrop(event.dataTransfer?.files?.[0]); }} onClick={onBrowse} onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); onBrowse(); } }} role="button" tabIndex={0} aria-label="Upload a PaySim CSV dataset">
      <div className="dropzone-glow" aria-hidden="true" />
      <div className="dropzone-icon"><Icon name={datasetState === "uploading" ? "upload" : datasetState === "validating" ? "scan" : "database"} size={27} /></div>
      <strong>{stateLabel}</strong>
      <span>PaySim CSV · {API_ENABLED ? "processed by the connected service" : `summarized in this browser up to ${Math.round(LOCAL_UPLOAD_BYTE_LIMIT / 1024 / 1024)} MB`}</span>
      {file && <div className="selected-file"><Icon name="file" size={15} /><span>{file.name}</span><small>{(file.size / 1024).toFixed(1)} KB</small></div>}
      <div className="dropzone-actions"><button type="button" className="secondary-button" onClick={(event) => { event.stopPropagation(); onBrowse(); }}><Icon name="upload" size={16} />Browse files</button><span className="dropzone-or">or drag and drop</span></div>
      {["uploading", "validating", "loading"].includes(datasetState) && <div className="upload-progress-wrap"><div className="progress-track"><span style={{ width: `${uploadProgress}%` }} /></div><span>{uploadProgress}% · {API_ENABLED ? "connecting to validation" : "reading rows in this browser"}</span></div>}
    </div>
  );
}

function DatasetSection({ dataset, datasetState, datasetError, selectedFile, dragActive, uploadProgress, onBrowse, onDrop, onDragEnter, onDragLeave, onSample, onReset }) {
  return (
    <section id="dataset" className="section-block" aria-labelledby="dataset-title">
      <SectionHeading eyebrow="01 / DATA FOUNDATION" title="Dataset upload & readiness" description="Bring a raw PaySim-format CSV into a controlled, auditable analysis session." icon="database" titleId="dataset-title" aside={<span className="secure-label"><Icon name="lock" size={14} />Session-scoped processing</span>} />
      <div className="upload-layout">
        <Reveal><DropZone file={selectedFile} dragActive={dragActive} datasetState={datasetState} uploadProgress={uploadProgress} onBrowse={onBrowse} onDrop={onDrop} onDragEnter={onDragEnter} onDragLeave={onDragLeave} /></Reveal>
        <Reveal delayMs={90}>
          <div className="requirements-panel panel">
            <div className="requirements-heading"><div className="mini-icon"><Icon name="file" size={16} /></div><div><span className="eyebrow">PAYSIM SCHEMA</span><h3>Required transaction fields</h3></div></div>
            <p>Validation checks the raw schema before any model or analytics state is unlocked.</p>
            <div className="column-pills">{REQUIRED_COLUMNS.map((column) => <span key={column}>{column}</span>)}</div>
            <div className="requirements-rule" />
            <div className="sample-callout"><div className="sample-icon"><Icon name="spark" size={18} /></div><div><strong>No CSV at hand?</strong><span>Load 200,000 real rows from this project’s PaySim dataset — no backend required.</span></div><button type="button" className="text-button" onClick={onSample} disabled={datasetState === "loading"}>{datasetState === "loading" ? "Loading…" : "Try Sample Dataset"}<Icon name="arrow" size={15} /></button></div>
          </div>
        </Reveal>
      </div>
      {datasetError && <div className="inline-alert error" role="alert"><Icon name="alert" size={18} /><div><strong>Dataset operation failed</strong><span>{datasetError}</span></div></div>}
      {datasetState === "validated" && <div className="inline-alert info" role="status"><Icon name="info" size={18} /><div><strong>CSV structure validated locally</strong><span>Connect the API service to process the rows of a file this large and unlock model-backed analytics.</span></div></div>}
      {dataset ? <DatasetReady dataset={dataset} onReset={onReset} /> : <EmptyState icon="database" title="No dataset loaded" message="Upload a dataset or try the sample dataset to begin." />}
    </section>
  );
}

function TrainingPanel({ dataset, model, modelState, trainingStage, trainingProgress, trainingError, onTrain }) {
  const hasDataset = Boolean(dataset);
  const ready = modelState === "ready" && model;
  return (
    <section id="training" className="section-block" aria-labelledby="training-title">
      <SectionHeading eyebrow="03 / MODEL OPERATIONS" title="Train the fraud detection model" description={API_ENABLED ? "Run the existing preprocessing, class-balanced modeling, calibration, and evaluation workflow through the API." : "Load the Random Forest that was trained offline on this project’s PaySim pipeline and run inference here in the browser."} icon="brain" titleId="training-title" />
      <div className="training-layout">
        <Reveal>
          <div className="model-spec-card panel">
            <div className="model-spec-top"><div className="model-orbit"><Icon name="cpu" size={25} /></div><span className={`state-pill ${ready ? "state-ready" : modelState === "training" ? "state-training" : "state-idle"}`}><StatusDot tone={ready ? "good" : modelState === "training" ? "warn" : "neutral"} pulse={modelState === "training"} />{ready ? "MODEL READY" : modelState === "training" ? "TRAINING" : "NOT TRAINED"}</span></div>
            <span className="eyebrow">ACTIVE MODEL PROFILE</span>
            <h3>{model?.name || "Random Forest classifier"}</h3>
            <p>{model?.description || "The connected training service preserves the project’s class-balanced Random Forest, preprocessing, and isotonic probability calibration path."}</p>
            <div className="model-spec-list">
              <div><Icon name="layers" size={16} /><span>Preprocessing</span><strong>Structured pipeline</strong></div>
              <div><Icon name="target" size={16} /><span>Class handling</span><strong>Balanced training</strong></div>
              <div><Icon name="activity" size={16} /><span>Probability</span><strong>Raw forest average</strong></div>
              <div><Icon name="scan" size={16} /><span>Evidence</span><strong>{API_ENABLED ? "SHAP-ready" : "Baseline attribution"}</strong></div>
            </div>
            {model?.trainedAt && <div className="model-trained"><StatusDot tone="good" />Trained {String(model.trainedAt)}</div>}
          </div>
        </Reveal>
        <Reveal delayMs={100}>
          <div className="training-console panel">
            <div className="console-heading"><div><span className="eyebrow">PIPELINE STATUS</span><h3>{ready ? "Fraud engine is ready" : modelState === "training" ? "Building the fraud engine" : "Ready when your data is"}</h3></div><div className="console-progress-label">{ready ? "100%" : `${trainingProgress}%`}</div></div>
            <div className="stage-list" aria-live="polite">
              {TRAINING_STAGES.map((stage, index) => {
                const done = ready || index < trainingStage;
                const active = modelState === "training" && index === trainingStage;
                return <div className={`training-stage ${done ? "is-done" : ""} ${active ? "is-active" : ""}`} key={stage}><span className="stage-marker">{done ? <Icon name="check" size={13} strokeWidth={2.5} /> : active ? <span className="stage-spinner" /> : String(index + 1).padStart(2, "0")}</span><span>{stage}</span>{active && <small>working</small>}</div>;
              })}
            </div>
            <div className="console-progress"><div className="progress-track"><span style={{ width: `${ready ? 100 : trainingProgress}%` }} /></div><span>{ready ? (API_ENABLED ? "Backend confirmed model readiness." : `Offline-trained model loaded · ${model?.name || "Random Forest"}.`) : modelState === "training" ? (API_ENABLED ? "Waiting for the training service to confirm each completed stage." : "Loading the exported forest and confirming each pipeline stage.") : API_ENABLED ? "No model result is displayed until the backend confirms training." : "Load the offline-trained model artifact to enable analysis."}</span></div>
            {trainingError && <div className="inline-alert error compact" role="alert"><Icon name="alert" size={17} /><span>{trainingError}</span></div>}
            <button type="button" className="primary-button full-width" onClick={onTrain} disabled={!hasDataset || modelState === "training"}><Icon name={modelState === "training" ? "refresh" : "spark"} size={18} />{modelState === "training" ? "TRAINING MODEL…" : ready ? "RETRAIN FRAUD DETECTION MODEL" : "TRAIN FRAUD DETECTION MODEL"}</button>
            {!hasDataset && <span className="button-hint"><Icon name="info" size={14} />Upload a valid dataset to enable training.</span>}
            {hasDataset && !API_ENABLED && <span className="button-hint"><Icon name="info" size={14} />Loads the model exported by tools/export_browser_model.py and scores transactions in this browser.</span>}
          </div>
        </Reveal>
      </div>
    </section>
  );
}

function MetricAnalytics({ metrics }) {
  const definitions = [
    ["Accuracy", "target", "blue"],
    ["Precision", "shield", "teal"],
    ["Recall", "search", "coral"],
    ["F1 Score", "chart", "indigo"],
    ["ROC-AUC", "activity", "green"],
    ["PR-AUC", "layers", "amber"],
  ];
  return <div className="metric-grid model-metrics">{definitions.filter(([label]) => metrics[label] !== undefined).map(([label, icon, accent], index) => <Reveal key={label} delayMs={index * 45}><MetricCard icon={icon} label={label} value={metrics[label]} decimals={3} accent={accent} bar={metrics[label] <= 1 ? metrics[label] * 100 : metrics[label]} /></Reveal>)}</div>;
}

function ConfusionMatrix({ matrix }) {
  if (!matrix || matrix.length < 2 || !matrix[0]?.length) return <div className="chart-empty small"><Icon name="grid" size={20} /><span>Confusion matrix unavailable.</span></div>;
  const max = Math.max(...matrix.flat().map((value) => value || 0), 1);
  const labels = ["True legitimate", "True fraud"];
  const columns = ["Pred legitimate", "Pred fraud"];
  return <div className="confusion-wrap" role="img" aria-label="Confusion matrix"><div className="confusion-y-labels">{labels.map((label) => <span key={label}>{label}</span>)}</div><div className="confusion-grid">{matrix.flatMap((row, rowIndex) => row.map((value, columnIndex) => <div className="confusion-cell" key={`${rowIndex}-${columnIndex}`} style={{ "--cell-strength": `${((value || 0) / max) * 100}%`, "--cell-delay": `${(rowIndex * 2 + columnIndex) * 80}ms` }}><strong>{value === null ? "—" : NUMBER_FORMAT.format(value)}</strong><small>{columns[columnIndex]}</small></div>))}</div></div>;
}

function LineChart({ points, color = "#2563eb", label, xLabel = "X axis", yLabel = "Y axis", baseline = false }) {
  if (!points || points.length < 2) return <div className="chart-empty small"><Icon name="activity" size={20} /><span>{label} will appear when curve data is returned.</span></div>;
  const xs = points.map((point) => point.x);
  const ys = points.map((point) => point.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const width = 520;
  const height = 230;
  const x = (value) => maxX === minX ? 0 : ((value - minX) / (maxX - minX)) * width;
  const y = (value) => maxY === minY ? height / 2 : height - ((value - minY) / (maxY - minY)) * height;
  const path = points.map((point, index) => `${index === 0 ? "M" : "L"}${x(point.x).toFixed(2)},${y(point.y).toFixed(2)}`).join(" ");
  return <div className="line-chart" role="img" aria-label={label}><div className="line-y-label">{yLabel}</div><div className="line-plot"><div className="line-grid" aria-hidden="true"><span /><span /><span /><span /></div><svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none">{baseline && <path className="line-baseline" d={`M0,${height} L${width},0`} />}<path className="line-path" d={path} style={{ stroke: color }} /></svg>
<div className="line-x-label">{xLabel}</div></div></div>;
}

function FeatureImportance({ items }) {
  if (!items.length) return <div className="chart-empty small"><Icon name="layers" size={20} /><span>Feature importance will appear from the trained model.</span></div>;
  const max = Math.max(...items.map((item) => Math.abs(item.importance)), 0.000001);
  return <div className="importance-list" role="img" aria-label="Feature importance">{items.slice(0, 10).map((item, index) => <div className="importance-row" key={`${item.feature}-${index}`}><div className="importance-label"><span>{item.feature}</span><strong>{DECIMAL_FORMAT.format(item.importance)}</strong></div><div className="importance-track"><span style={{ width: `${Math.max(2, (Math.abs(item.importance) / max) * 100)}%`, "--importance-delay": `${index * 80}ms` }} /></div></div>)}</div>;
}

function ModelAnalytics({ model }) {
  if (!model) return <EmptyState icon="chart" title="Model analytics are locked" message="Train the model to unlock evaluation metrics, curves, and feature importance." />;
  const hasMetrics = Object.keys(model.metrics).length > 0;
  return (
    <div className="analytics-content">
      <div className="subsection-heading"><div><span className="eyebrow">MODEL ANALYTICS</span><h3>Evidence from the held-out evaluation</h3></div><span className="threshold-chip"><Icon name="target" size={14} />Threshold {model.threshold.toFixed(3)}</span></div>
      {!hasMetrics && <EmptyState icon="chart" title="Evaluation metrics pending" message="The model is marked ready, but the backend has not returned evaluation metrics yet." />}
      {hasMetrics && <MetricAnalytics metrics={model.metrics} />}
      <div className="chart-grid chart-grid-two analytics-charts">
        <Reveal delayMs={20}><ChartCard title="Confusion matrix" subtitle="Observed class outcomes at the tuned threshold" icon="grid" badge="Evaluation"><ConfusionMatrix matrix={model.confusionMatrix} /></ChartCard></Reveal>
        <Reveal delayMs={80}><ChartCard title="ROC curve" subtitle="True-positive rate by false-positive rate" icon="activity" badge="Ranking"><LineChart points={model.rocCurve} color="#2563eb" label="ROC curve" xLabel="False positive rate" yLabel="True positive rate" baseline /></ChartCard></Reveal>
        <Reveal delayMs={140}><ChartCard title="Precision–recall curve" subtitle="Precision at each recall level" icon="target" badge="Ranking"><LineChart points={model.precisionRecallCurve} color="#d97706" label="Precision recall curve" xLabel="Recall" yLabel="Precision" /></ChartCard></Reveal>
        <Reveal delayMs={200}><ChartCard title="Fraud probability distribution" subtitle="Predicted scores across the evaluation set" icon="chart" badge="Scores"><VerticalBars data={model.probabilityDistribution} valueLabel="Evaluation observations" /></ChartCard></Reveal>
        <Reveal delayMs={260}><ChartCard title="Feature importance" subtitle={API_ENABLED ? "Model-level contribution from the connected estimator" : "Model-level importance measured on the held-out test split"} icon="layers" badge="Explainability"><FeatureImportance items={model.featureImportance} /></ChartCard></Reveal>
        <Reveal delayMs={320}><ChartCard title="Calibration curve" subtitle="Predicted probability versus observed frequency" icon="sliders" badge="Probability"><LineChart points={model.calibrationCurve} color="#0d9488" label="Calibration curve" xLabel="Predicted probability" yLabel="Observed frequency" baseline /></ChartCard></Reveal>
      </div>
      <div className="model-note"><Icon name="info" size={16} /><span>Metrics are rendered only from the backend response. Missing curves remain explicitly unavailable rather than being filled with illustrative values.</span></div>
    </div>
  );
}

function SecurityIllustration({ state = "idle", compact = false, heroVideo = false }) {
  const safe = state === "safe";
  const fraud = state === "fraud";
  const analyzing = state === "analyzing";
  const caption = safe ? "Transaction signal verified" : fraud ? "Risk signal elevated" : analyzing ? "Scanning transaction signals" : "Payment security intelligence";
  return <div className={`security-visual security-${state} ${compact ? "is-compact" : ""}`} role="img" aria-label={caption}>
    <div className="visual-halo halo-one" aria-hidden="true" /><div className="visual-halo halo-two" aria-hidden="true" />
    <div className="visual-orbit orbit-one" aria-hidden="true" /><div className="visual-orbit orbit-two" aria-hidden="true" />
    {heroVideo && <><video className="panel-bg-video" src="/background/website-background.mp4" poster="/background/website-background-poster.jpg" autoPlay muted loop playsInline preload="auto" tabIndex={-1} /><span className="panel-bg-veil" aria-hidden="true" /></>}
    <svg viewBox="0 0 420 300" aria-hidden="true">
      <defs><linearGradient id={`card-gradient-${state}`} x1="0" x2="1"><stop offset="0" stopColor={fraud ? "#b91c1c" : safe ? "#0f766e" : "#1d4ed8"} /><stop offset="1" stopColor={fraud ? "#e05260" : safe ? "#14b8a6" : "#06b6d4"} /></linearGradient></defs>
      <path className="visual-network-line line-a" d="M28 228 108 178 176 210 256 118 350 152 396 82" />
      <path className="visual-network-line line-b" d="M58 74 128 118 204 78 278 140 372 110" />
      <circle className="network-node node-a" cx="108" cy="178" r="4" /><circle className="network-node node-b" cx="256" cy="118" r="4" /><circle className="network-node node-c" cx="350" cy="152" r="4" />
      <g className="payment-card-art"><rect x="111" y="73" width="198" height="135" rx="18" fill={`url(#card-gradient-${state})`} /><path d="M111 112h198" stroke="rgba(255,255,255,.24)" /><path d="M139 145h34M139 160h58" stroke="rgba(255,255,255,.85)" strokeWidth="6" strokeLinecap="round" /><circle cx="272" cy="177" r="15" fill="rgba(255,255,255,.18)" /><circle cx="260" cy="177" r="15" fill="rgba(255,255,255,.28)" /><path className="contactless-wave wave-one" d="M325 109c13 11 13 35 0 46" /><path className="contactless-wave wave-two" d="M338 96c23 20 23 52 0 72" /><path className="contactless-wave wave-three" d="M351 83c33 29 33 75 0 104" /></g>
      <g className="shield-art"><path className="shield-body" d="M210 34 271 51v45c0 35-24 57-61 72-37-15-61-37-61-72V51l61-17Z" /><path className="shield-inner" d="M210 47 258 60v36c0 26-17 43-48 56-31-13-48-30-48-56V60l48-13Z" /><path className={`shield-check ${safe ? "is-visible" : ""}`} d="m187 93 15 15 29-33" />{fraud && <path className="shield-alert" d="M210 70v31M210 118h.01" />}{analyzing && <path className="scan-line" d="M168 100h84" />}</g>
      {safe && <g className="result-check"><circle cx="330" cy="226" r="24" /><path d="m318 226 8 8 16-18" /></g>}
      {fraud && <g className="result-alert"><circle cx="330" cy="226" r="24" /><path d="M330 211v19M330 240h.01" /></g>}
    </svg>
    <div className="visual-caption"><span className="visual-caption-dot" />{caption}</div>
  </div>;
}

function TransactionField({ id, label, value, onChange, step = "any", min = "0", helper, icon = "sliders" }) {
  return <label className="field" htmlFor={id}><span className="field-label"><span className="field-icon"><Icon name={icon} size={15} /></span>{label}</span><input id={id} type="number" value={value} min={min} step={step} onChange={(event) => onChange(event.target.value === "" ? "" : Number(event.target.value))} />{helper && <small>{helper}</small>}</label>;
}

function AnalyzerPanel({ model, form, onFormChange, threshold, onThresholdChange, analysisState, analysisError, onAnalyze, onNavigate }) {
  const enabled = Boolean(model);
  return (
    <section id="analyzer" className="section-block" aria-labelledby="analyzer-title">
      <SectionHeading eyebrow="05 / REAL-TIME DECISIONING" title="Analyze a transaction" description="Enter payment context, tune the decision threshold, and request a model-backed fraud signal." icon="zap" titleId="analyzer-title" aside={<span className={`availability-chip ${enabled ? "is-ready" : "is-locked"}`}><StatusDot tone={enabled ? "good" : "neutral"} />{enabled ? "Analyzer online" : "Model required"}</span>} />
      {!enabled ? <EmptyState icon="lock" title="Transaction analyzer locked" message="Train the model to unlock prediction." action={<button type="button" className="secondary-button" onClick={() => onNavigate("training")}>Go to model training <Icon name="arrow" size={15} /></button>} /> : <div className="analyzer-layout">
        <Reveal>
          <div className="analyzer-form panel">
            <div className="form-heading"><div><span className="eyebrow">TRANSACTION CONTEXT</span><h3>Describe the payment event</h3></div><div className="form-badge"><Icon name="lock" size={14} />Secure input</div></div>
            <div className="form-grid">
              <label className="field" htmlFor="transaction-type"><span className="field-label"><span className="field-icon"><Icon name="layers" size={15} /></span>Transaction type</span><select id="transaction-type" value={form.type} onChange={(event) => onFormChange("type", event.target.value)}>{VALID_TYPES.map((type) => <option value={type} key={type}>{type.replace("_", " ")}</option>)}</select><small>PaySim transaction category</small></label>
              <TransactionField id="transaction-amount" label="Amount" value={form.amount} onChange={(value) => onFormChange("amount", value)} helper="Non-negative payment value" icon="chart" />
              <TransactionField id="transaction-step" label="Step" value={form.step} onChange={(value) => onFormChange("step", value)} step="1" helper="Time step in the simulation" icon="activity" />
              <TransactionField id="old-balance-origin" label="Old balance origin" value={form.oldbalanceOrg} onChange={(value) => onFormChange("oldbalanceOrg", value)} helper="Sender balance before payment" icon="database" />
              <TransactionField id="new-balance-origin" label="New balance origin" value={form.newbalanceOrig} onChange={(value) => onFormChange("newbalanceOrig", value)} helper="Sender balance after payment" icon="arrow" />
              <TransactionField id="old-balance-destination" label="Old balance destination" value={form.oldbalanceDest} onChange={(value) => onFormChange("oldbalanceDest", value)} helper="Receiver balance before payment" icon="database" />
              <TransactionField id="new-balance-destination" label="New balance destination" value={form.newbalanceDest} onChange={(value) => onFormChange("newbalanceDest", value)} helper="Receiver balance after payment" icon="target" />
            </div>
            <div className="threshold-panel">
              <div className="threshold-heading"><div><span className="eyebrow">DECISION POLICY</span><h3>Decision threshold</h3></div><div className="threshold-value"><strong>{threshold.toFixed(2)}</strong><span>{model.hasTunedThreshold ? `tuned ${model.recommendedThreshold.toFixed(2)}` : "not tuned"}</span></div></div>
              <input className="threshold-range" type="range" min="0" max="1" step="0.01" value={threshold} onChange={(event) => onThresholdChange(Number(event.target.value))} aria-label="Decision threshold" style={{ "--range-progress": `${threshold * 100}%` }} />
              <div className="threshold-scale"><span>More sensitive</span><span>More conservative</span></div>
              <div className="threshold-explainer"><Icon name="info" size={15} /><span>Lower thresholds catch more fraud and can increase false positives. Higher thresholds reduce false alarms but may miss suspicious activity.</span></div>
            </div>
            {analysisError && <div className="inline-alert error compact" role="alert"><Icon name="alert" size={17} /><span>{analysisError}</span></div>}
            <button type="button" className="primary-button analyze-button" onClick={onAnalyze} disabled={analysisState === "analyzing"}><Icon name={analysisState === "analyzing" ? "refresh" : "zap"} size={19} />{analysisState === "analyzing" ? "ANALYZING TRANSACTION…" : "ANALYZE TRANSACTION"}<span className="button-arrow"><Icon name="arrow" size={16} /></span></button>
          </div>
        </Reveal>
        <Reveal delayMs={100}><div className="analyzer-side"><SecurityIllustration state={analysisState === "analyzing" ? "analyzing" : "idle"} compact /><div className="analyzer-side-note panel"><div className="mini-icon"><Icon name="cpu" size={16} /></div><div><strong>{API_ENABLED ? "Model-backed only" : "Real model, no backend"}</strong><span>{API_ENABLED ? "This form sends the entered context to the configured prediction endpoint." : "The Random Forest exported by this project runs here, so the score comes from the trained trees and not a placeholder."}</span></div></div><div className="analyzer-side-note panel"><div className="mini-icon"><Icon name="eye" size={16} /></div><div><strong>Explainability ready</strong><span>{API_ENABLED ? "SHAP factors appear only when the backend returns per-transaction contributions." : "Browser mode reports per-feature probability changes from a baseline-substitution pass, not SHAP."}</span></div></div></div></Reveal>
      </div>}
    </section>
  );
}

function ProbabilityGauge({ score, riskLevel }) {
  const value = Math.max(0, Math.min(100, numberValue(score) ?? 0));
  const color = COLOR_MAP[riskLevel] || "#2563eb";
  const center = 160;
  const radius = 116;
  const point = (percentage) => {
    const angle = Math.PI * (1 - percentage / 100);
    return { x: center + radius * Math.cos(angle), y: center - radius * Math.sin(angle) };
  };
  const start = point(0);
  const end = point(100);
  return <div className="gauge-card panel"><div className="gauge-heading"><div><span className="eyebrow">FRAUD PROBABILITY</span><h3>Risk signal strength</h3></div><span className="gauge-live"><StatusDot tone={riskLevel === "LOW" ? "good" : "warn"} pulse />model output</span></div><div className="gauge-wrap"><svg viewBox="0 0 320 215" role="img" aria-label={`Fraud probability ${value.toFixed(2)} percent`}><path className="gauge-segment gauge-low" d="M44 160 A116 116 0 0 1 87 64" /><path className="gauge-segment gauge-medium" d="M87 64 A116 116 0 0 1 160 44" /><path className="gauge-segment gauge-high" d="M160 44 A116 116 0 0 1 233 64" /><path className="gauge-segment gauge-critical" d="M233 64 A116 116 0 0 1 276 160" /><path pathLength="100" className="gauge-progress" d={`M${start.x} ${start.y} A${radius} ${radius} 0 0 1 ${end.x} ${end.y}`} style={{ stroke: color, "--gauge-offset": `${100 - value}` }} /><line className="gauge-needle" x1={center} y1={center} x2={end.x} y2={end.y} style={{ stroke: color, "--needle-angle": `${value * 1.8 - 180}deg` }} /><circle className="gauge-hub" cx={center} cy={center} r="8" style={{ fill: color }} /><text x="30" y="190">0</text><text x="151" y="201">50</text><text x="278" y="190">100</text></svg><div className="gauge-value" style={{ color }}><strong><AnimatedNumber value={value} decimals={2} suffix="%" /></strong><span>probability</span></div></div><div className="gauge-zones"><span className="zone-low">LOW</span><span className="zone-medium">MEDIUM</span><span className="zone-high">HIGH</span><span className="zone-critical">CRITICAL</span></div></div>;
}

function ExplanationPanel({ prediction }) {
  const all = prediction.explanation || [];
  const peak = Math.max(...all.map((item) => Math.abs(item.delta ?? item.shap ?? 0)), 0);
  const items = all.filter((item) => Math.abs(item.delta ?? item.shap ?? 0) >= peak * 0.02).slice(0, 8);
  const max = Math.max(...items.map((item) => Math.abs(item.delta ?? item.shap ?? 0)), 0.000001);
  const method = prediction.explanationMethod || "None";
  const isShap = method.toUpperCase().includes("SHAP");
  return <div className="explanation-card panel"><div className="explanation-heading"><div className="mini-icon"><Icon name="search" size={17} /></div><div><span className="eyebrow">REAL-TIME EXPLAINABILITY</span><h3>Why was this transaction flagged?</h3></div><span className="panel-badge">{method}</span></div>{items.length ? <><p className="explanation-intro">{isShap ? "Per-feature SHAP contributions returned by the prediction service. Positive values push the model toward fraud; negative values push it away." : "Each bar is the change in fraud probability when that one feature is reset to its dataset average while the rest of the transaction is held fixed. Features interact, so treat these as ranked signals rather than independent causes."}</p><div className="explanation-list">{items.map((item, index) => { const value = item.delta ?? item.shap; const positive = (value || 0) >= 0; return <div className="explanation-row" key={`${item.feature}-${index}`}><div className="explanation-label"><span>{item.feature}</span><small>{item.rawValue !== null && item.rawValue !== undefined ? `Input ${String(item.rawValue)}` : item.unit}</small></div><div className="explanation-track"><span className={positive ? "is-positive" : "is-negative"} style={{ width: `${Math.max(2, (Math.abs(value) / max) * 100)}%`, "--explanation-delay": `${index * 90}ms` }} /></div><strong className={positive ? "positive-text" : "negative-text"}>{positive ? "+" : ""}{DECIMAL_FORMAT.format(value)}</strong></div>; })}</div><div className="explanation-footnote"><Icon name="info" size={15} /><span>{isShap ? "Contributions are additive and sum to the model output. " : "These single-feature resets are not additive. "}The model probability is authoritative; these values are explanatory context.</span></div></> : <div className="explanation-empty"><div className="empty-icon"><Icon name="eye" size={23} /></div><strong>No per-transaction factors available</strong><span>The probability is real, but no per-feature contributions could be computed for this event.</span></div>}</div>;
}

function TechnicalDetails({ prediction }) {
  if (!prediction) return null;
  let details;
  try {
    details = JSON.stringify(prediction.raw, null, 2).slice(0, 7000);
  } catch {
    details = "The technical response could not be serialized.";
  }
  return <details className="technical-details panel"><summary><span><Icon name="code" size={16} />Technical details</span><Icon name="chevron" size={16} /></summary><div className="technical-content"><p>Raw fields returned by the prediction service. This panel is for engineering review and does not change the model decision.</p><pre>{details}</pre></div></details>;
}

function PredictionResult({ prediction, livePrediction, analysisState, analysisError, model, onNavigate }) {
  if (analysisState === "analyzing") return <section id="risk" className="section-block result-section" aria-live="polite"><SectionHeading eyebrow="06 / DECISION OUTPUT" title="Transaction is being analyzed" description="The connected fraud engine is evaluating the entered context." icon="activity" /><div className="analysis-loading panel"><div className="analysis-loader"><span /><span /><span /></div><div><strong>Computing fraud probability</strong><p>Waiting for a verified response from the model service. No result is displayed during processing.</p></div></div></section>;
  if (analysisState === "error" && !prediction) return <section id="risk" className="section-block result-section"><SectionHeading eyebrow="06 / DECISION OUTPUT" title="Analysis could not be completed" description="Resolve the connection or input issue and try again." icon="alert" /><div className="inline-alert error"><Icon name="alert" size={18} /><div><strong>Prediction request failed</strong><span>{analysisError}</span></div></div></section>;
  if (!prediction) return <section id="risk" className="section-block result-section"><SectionHeading eyebrow="06 / DECISION OUTPUT" title="Fraud risk result" description="A clear, model-backed decision will appear here after analysis." icon="shield" /><EmptyState icon="zap" title="No analysis yet" message="Analyze a transaction to see its fraud risk." action={model ? null : <button type="button" className="secondary-button" onClick={() => onNavigate("analyzer")}>Open analyzer <Icon name="arrow" size={15} /></button>} /></section>;
  const isFraud = livePrediction.isFraud;
  const risk = livePrediction.riskLevel;
  const resultCopy = isFraud ? "Potential fraud detected" : "Transaction appears safe";
  const resultDescription = isFraud ? "This payment crossed the configured decision threshold and should enter the review path." : "This payment remains below the configured decision threshold for the current policy.";
  const riskDescription = risk === "LOW" ? "Fraud probability is below the configured decision threshold." : risk === "MEDIUM" ? "The model returned a signal above the decision threshold; review is recommended." : risk === "HIGH" ? "Multiple characteristics are associated with elevated fraud risk." : "The model returned a critical fraud signal requiring immediate review.";
  return (
    <section id="risk" className="section-block result-section" aria-labelledby="result-title" aria-live="polite">
      <SectionHeading eyebrow="06 / DECISION OUTPUT" title="Fraud risk result" description="A clear, model-backed decision with the context needed to act." icon="shield" />
      <Reveal>
        <div className={`result-banner ${isFraud ? "result-fraud" : "result-safe"}`}>
          <div className="result-banner-icon"><Icon name={isFraud ? "alert" : "checkCircle"} size={30} /></div>
          <div className="result-banner-copy"><span className="eyebrow">{isFraud ? "ACTION REQUIRED" : "SECURITY CHECK PASSED"}</span><h2 id="result-title">{resultCopy}</h2><p>{resultDescription}</p></div>
          <div className="result-banner-score"><span>Current policy threshold</span><strong>{thresholdLabel(livePrediction.threshold)}</strong><small>{risk} risk band</small></div>
        </div>
      </Reveal>
      <div className="result-grid">
        <Reveal delayMs={60}><MetricCard icon={isFraud ? "alert" : "checkCircle"} label="Prediction" text={isFraud ? "Fraudulent" : "Legitimate"} accent={isFraud ? "red" : "green"} detail="decision" /></Reveal>
        <Reveal delayMs={100}><MetricCard icon="activity" label="Fraud probability" value={livePrediction.probability * 100} decimals={2} suffix="%" accent={isFraud ? "coral" : "teal"} detail="model" /></Reveal>
        <Reveal delayMs={140}><MetricCard icon="target" label="Risk level" text={risk} accent={risk === "LOW" ? "green" : risk === "MEDIUM" ? "amber" : "red"} detail="band" /></Reveal>
      </div>
      <div className="result-visual-grid">
        <Reveal delayMs={80}><ProbabilityGauge score={livePrediction.probability * 100} riskLevel={risk} /></Reveal>
        <Reveal delayMs={140}><div className={`risk-card panel risk-${risk.toLowerCase()}`}><div className="risk-card-top"><div className="risk-icon"><Icon name={risk === "LOW" ? "shield" : "alert"} size={22} /></div><span className="risk-badge">{risk}</span></div><span className="eyebrow">DECISION CONTEXT</span><h3>{risk === "LOW" ? "Transaction appears consistent with legitimate behavior" : "Transaction shows characteristics associated with fraud risk"}</h3><p>{riskDescription}</p><div className="risk-card-footer"><StatusDot tone={risk === "LOW" ? "good" : "danger"} pulse={risk !== "LOW"} /><span>{isFraud ? "Review recommended" : "No review signal"}</span></div></div></Reveal>
      </div>
      <Reveal delayMs={180}><SecurityIllustration state={isFraud ? "fraud" : "safe"} /></Reveal>
      <Reveal delayMs={220}><ExplanationPanel prediction={livePrediction} /></Reveal>
      <Reveal delayMs={260}><TechnicalDetails prediction={livePrediction} /></Reveal>
    </section>
  );
}

function thresholdLabel(value) {
  const parsed = numberValue(value);
  return parsed === null ? "—" : parsed.toFixed(2);
}

function Methodology({ onNavigate }) {
  return (
    <section id="methodology" className="section-block methodology-section" aria-labelledby="methodology-title">
      <SectionHeading eyebrow="07 / GOVERNANCE" title="Methodology & responsible use" description="A transparent path from payment data to an auditable risk signal." icon="layers" titleId="methodology-title" />
      <div className="methodology-flow">
        {METHODOLOGY.map((step, index) => <Fragment key={step.label}><Reveal delayMs={index * 55}><button type="button" className="methodology-card panel" onClick={() => onNavigate(index < 3 ? "dataset" : index < 5 ? "training" : "analyzer")}><span className="methodology-number">0{index + 1}</span><span className="methodology-icon"><Icon name={index === 0 ? "database" : index === 1 ? "sliders" : index === 2 ? "layers" : index === 3 ? "brain" : index === 4 ? "activity" : "target"} size={19} /></span><strong>{step.label}</strong><span>{step.title}</span><p>{step.text}</p></button></Reveal>{index < METHODOLOGY.length - 1 && <span className="methodology-connector" aria-hidden="true" />}</Fragment>)}
      </div>
      <Reveal delayMs={360}><div className="about-panel panel"><div className="about-heading"><div className="section-icon"><Icon name="info" size={20} /></div><div><span className="eyebrow">ABOUT THIS PLATFORM</span><h3>Decision support, not a guarantee</h3></div></div><div className="about-grid"><p><strong>Dataset.</strong> The connected workflow accepts the PaySim schema used by this project. Uploaded values are validated before model-backed processing.</p><p><strong>Model.</strong> The project contains a calibrated Random Forest path and a separate stacked research path. The active service response determines which trained model is displayed.</p><p><strong>Explainability.</strong> {API_ENABLED ? "Per-transaction SHAP contributions are shown when the backend returns them." : "Per-transaction signals come from a baseline-substitution pass over the exported forest."} The model probability remains the authoritative output.</p><p><strong>Disclaimer.</strong> Predictions are probabilistic and intended for analytical and decision-support use. They are not a guaranteed determination of fraud.</p></div></div></Reveal>
    </section>
  );
}

function Toast({ toast, onClose }) {
  if (!toast) return null;
  return <div className={`toast toast-${toast.tone}`} role="status"><div className="toast-icon"><Icon name={toast.tone === "error" ? "alert" : toast.tone === "success" ? "checkCircle" : "info"} size={17} /></div><span>{toast.message}</span><button type="button" onClick={onClose} aria-label="Dismiss notification"><Icon name="x" size={15} /></button></div>;
}

function App() {
  const reducedMotion = useReducedMotion();
  const [theme, toggleTheme] = useTheme();
  const fileInputRef = useRef(null);
  const toastTimerRef = useRef(null);
  const [apiStatus, setApiStatus] = useState(API_ENABLED ? { tone: "checking", label: "Checking API" } : { tone: "local", label: "Browser inference" });
  const [dataset, setDataset] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [datasetState, setDatasetState] = useState("idle");
  const [datasetError, setDatasetError] = useState("");
  const [uploadProgress, setUploadProgress] = useState(0);
  const [dragActive, setDragActive] = useState(false);
  const [model, setModel] = useState(null);
  const [modelState, setModelState] = useState("not-trained");
  const [trainingStage, setTrainingStage] = useState(0);
  const [trainingProgress, setTrainingProgress] = useState(0);
  const [trainingError, setTrainingError] = useState("");
  const [transaction, setTransaction] = useState(DEFAULT_TRANSACTION);
  const [threshold, setThreshold] = useState(DEFAULT_THRESHOLD);
  const [analysisState, setAnalysisState] = useState("idle");
  const [analysisError, setAnalysisError] = useState("");
  const [prediction, setPrediction] = useState(null);
  const [toast, setToast] = useState(null);
  const [activeSection, setActiveSection] = useState("dataset");

  const showToast = useCallback((message, tone = "info") => {
    setToast({ message, tone });
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    toastTimerRef.current = setTimeout(() => setToast(null), 5200);
  }, []);

  const navigate = useCallback((id) => {
    scrollToSection(id, reducedMotion);
    setActiveSection(id);
  }, [reducedMotion]);

  const resetDataset = useCallback(() => {
    setDataset(null);
    setSelectedFile(null);
    setDatasetState("idle");
    setDatasetError("");
    setUploadProgress(0);
    setDragActive(false);
    setModel(null);
    setModelState("not-trained");
    setTrainingError("");
    setTrainingProgress(0);
    setTrainingStage(0);
    setPrediction(null);
    setAnalysisState("idle");
    setAnalysisError("");
    setThreshold(DEFAULT_THRESHOLD);
  }, []);

  const handleDrop = useCallback(async (file) => {
    if (!file) return;
    setSelectedFile(file);
    setDragActive(false);
    setDatasetError("");
    setDataset(null);
    setModel(null);
    setModelState("not-trained");
    setPrediction(null);
    setAnalysisState("idle");
    setUploadProgress(8);
    setDatasetState("uploading");
    const progressTimer = setInterval(() => setUploadProgress((value) => Math.min(88, value + 9)), 320);
    try {
      if (!file.name.toLowerCase().endsWith(".csv")) throw new Error("Please choose a CSV file.");
      setDatasetState("validating");
      setUploadProgress(36);
      if (!API_ENABLED && file.size <= LOCAL_UPLOAD_BYTE_LIMIT) {
        const local = normalizeDatasetResponse(buildLocalDatasetPayload(await file.text(), file.name), file);
        if (!local.ready) throw new Error("No usable transaction rows were found in that file.");
        setDataset(local);
        setDatasetState("ready");
        setUploadProgress(100);
        showToast(`Dataset summarized in the browser · ${local.stats.rows.toLocaleString("en-US")} rows, no backend used.`, "success");
        return;
      }
      await inspectCsvFile(file);
      if (!API_ENABLED) {
        setUploadProgress(100);
        setDatasetState("validated");
        showToast(`CSV structure validated locally. Files above ${Math.round(LOCAL_UPLOAD_BYTE_LIMIT / 1024 / 1024)} MB need the API service to be processed.`, "info");
        return;
      }
      const formData = new FormData();
      formData.append("file", file);
      const payload = await request(API_ENDPOINTS.dataset, { method: "POST", body: formData, timeout: 120000 });
      const normalized = normalizeDatasetResponse(payload, file);
      if (!normalized.ready) throw new Error("The dataset service returned no usable dataset statistics.");
      setDataset(normalized);
      setDatasetState("ready");
      setUploadProgress(100);
      showToast("Dataset validated and ready for analysis.", "success");
    } catch (error) {
      setDatasetState("error");
      setUploadProgress(0);
      setDatasetError(error.message || "The dataset could not be processed.");
      showToast("Dataset operation failed.", "error");
    } finally {
      clearInterval(progressTimer);
    }
  }, [showToast]);

  const handleBrowse = useCallback(() => {
    const input = fileInputRef.current;
    if (!input) return;
    input.value = "";
    input.click();
  }, []);

  const handleSample = useCallback(async () => {
    setDataset(null);
    setSelectedFile(null);
    setDatasetError("");
    setDatasetState("loading");
    setUploadProgress(24);
    setModel(null);
    setModelState("not-trained");
    setTrainingError("");
    setTrainingProgress(0);
    setTrainingStage(0);
    setPrediction(null);
    setAnalysisState("idle");
    setAnalysisError("");
    try {
      if (!API_ENABLED) {
        const local = await loadLocalSample();
        setDataset(local);
        setSelectedFile(null);
        setDatasetState("ready");
        setUploadProgress(100);
        showToast(`Real PaySim sample loaded in the browser · ${local.stats.rows.toLocaleString("en-US")} rows, no backend used.`, "success");
        return;
      }
      const payload = await request(API_ENDPOINTS.sample, { method: "POST", body: JSON.stringify({}) });
      const normalized = normalizeDatasetResponse(payload);
      if (!normalized.ready) throw new Error("The sample service returned no usable dataset statistics.");
      setDataset(normalized);
      setSelectedFile(null);
      setDatasetState("ready");
      setUploadProgress(100);
      showToast("PaySim sample loaded from the connected service.", "success");
    } catch (error) {
      setDatasetState("error");
      setUploadProgress(0);
      setDatasetError(error.message || "The sample dataset could not be loaded.");
      showToast("Sample dataset is unavailable.", "error");
    }
  }, [showToast]);

  const handleTrain = useCallback(async () => {
    if (!dataset || modelState === "training") return;
    setModelState("training");
    setTrainingError("");
    setTrainingStage(0);
    setTrainingProgress(4);
    setPrediction(null);
    setAnalysisState("idle");
    if (!API_ENABLED) {
      try {
        const { meta } = await loadLocalForest((stageName) => {
          const index = Math.max(0, TRAINING_STAGES.indexOf(stageName));
          setTrainingStage(index);
          setTrainingProgress(Math.round(((index + 1) / TRAINING_STAGES.length) * 100));
        });
        const normalized = normalizeModelResponse(meta);
        if (!normalized.ready) throw new Error("The exported model artifact did not report a ready model.");
        setTrainingStage(TRAINING_STAGES.length - 1);
        setTrainingProgress(100);
        setModel(normalized);
        setModelState("ready");
        setThreshold(normalized.recommendedThreshold);
        showToast("Offline-trained Random Forest loaded for browser inference.", "success");
      } catch (error) {
        setModelState("error");
        setTrainingProgress(0);
        setTrainingStage(0);
        setTrainingError(error.message || "The exported model artifact could not be loaded.");
        showToast("Model artifact could not be loaded.", "error");
      }
      return;
    }
    try {
      const body = { dataset_id: dataset.id, source: dataset.source, sample_size: dataset.stats.sampleSize };
      const payload = await request(API_ENDPOINTS.train, { method: "POST", body: JSON.stringify(body), timeout: 180000 });
      const normalized = normalizeModelResponse(payload);
      if (!normalized.ready) throw new Error("The training service did not confirm a ready model.");
      setTrainingStage(TRAINING_STAGES.length - 1);
      setTrainingProgress(100);
      setModel(normalized);
      setModelState("ready");
      setThreshold(normalized.recommendedThreshold);
      showToast("Fraud detection model confirmed by the backend.", "success");
    } catch (error) {
      setModelState("error");
      setTrainingProgress(0);
      setTrainingStage(0);
      setTrainingError(error.message || "The model could not be trained.");
      showToast("Model training did not complete.", "error");
    }
  }, [dataset, modelState, showToast]);

  const handleAnalyze = useCallback(async () => {
    if (!model || analysisState === "analyzing") return;
    const errors = [];
    const numericFields = ["amount", "step", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"];
    for (const key of numericFields) {
      const value = numberValue(transaction[key]);
      if (value === null || value < 0) errors.push(`${key} must be a non-negative number.`);
    }
    if (Number.isInteger(transaction.step) === false) errors.push("Step must be a whole number.");
    if (!VALID_TYPES.includes(transaction.type)) errors.push("Choose a valid PaySim transaction type.");
    if (errors.length) {
      setAnalysisError(errors.join(" "));
      setAnalysisState("error");
      showToast("Review the highlighted transaction fields.", "error");
      return;
    }
    setAnalysisError("");
    setAnalysisState("analyzing");
    setPrediction(null);
    const row = {
      ...transaction,
      balanceDiffOrig: transaction.oldbalanceOrg - transaction.amount - transaction.newbalanceOrig,
      balanceDiffDest: transaction.oldbalanceDest + transaction.amount - transaction.newbalanceDest,
    };
    try {
      let payload;
      if (!API_ENABLED) {
        const { forest, meta } = await loadLocalForest();
        const vector = localFeatureVector(meta, transaction);
        const probability = forestProbability(forest, vector);
        const factors = attributeByBaselineSubstitution(forest, meta, vector)
          .slice(0, 8)
          .map((item) => ({
            feature: item.label,
            prob_delta: item.delta,
            value: item.rawValue,
          }));
        payload = {
          probability,
          is_fraud: probability >= threshold,
          predicted_class: probability >= threshold ? "fraud" : "legitimate",
          risk_score: Math.round(probability * 100),
          explanation_method: "Baseline substitution",
          explanation: factors,
        };
      } else {
        payload = await request(API_ENDPOINTS.predict, { method: "POST", body: JSON.stringify({ row, transaction, threshold }), timeout: 90000 });
      }
      const normalized = normalizePredictionResponse(payload, threshold, model);
      setPrediction(normalized);
      setAnalysisState("result");
      showToast("Transaction analysis completed.", "success");
      setTimeout(() => scrollToSection("risk", reducedMotion), 120);
    } catch (error) {
      setAnalysisState("error");
      setAnalysisError(error.message || "The transaction could not be analyzed.");
      showToast("Prediction service returned an error.", "error");
    }
  }, [analysisState, model, reducedMotion, showToast, threshold, transaction]);

  const updateTransaction = useCallback((key, value) => {
    setTransaction((current) => ({ ...current, [key]: value }));
  }, []);

  const refreshConnection = useCallback(async () => {
    if (!API_ENABLED) {
      setApiStatus({ tone: "local", label: "Browser inference" });
      showToast("Dataset analytics, model inference, and explanations all run in this browser. Set VITE_API_BASE_URL to use a live Python service instead.", "info");
      return;
    }
    setApiStatus({ tone: "checking", label: "Checking API" });
    try {
      await request(API_ENDPOINTS.health, { timeout: 12000 });
      setApiStatus({ tone: "online", label: "API connected" });
      showToast("Connected to the fraud service.", "success");
    } catch (error) {
      setApiStatus({ tone: "error", label: "API unavailable" });
      showToast(error.message || "The API is unavailable.", "error");
    }
  }, [showToast]);

  useEffect(() => {
    let mounted = true;
    const connect = async () => {
      if (!API_ENABLED) return;
      setApiStatus({ tone: "checking", label: "Checking API" });
      const [healthResult, modelResult] = await Promise.allSettled([
        request(API_ENDPOINTS.health, { timeout: 12000 }),
        request(API_ENDPOINTS.model, { timeout: 12000 }),
      ]);
      if (!mounted) return;
      if (healthResult.status === "fulfilled") setApiStatus({ tone: "online", label: "API connected" });
      else setApiStatus({ tone: "error", label: "API unavailable" });
      if (modelResult.status === "fulfilled") {
        const normalized = normalizeModelResponse(modelResult.value);
        if (normalized.ready) {
          setModel(normalized);
          setModelState("ready");
          setThreshold(normalized.recommendedThreshold);
        }
      }
    };
    connect();
    return () => { mounted = false; };
  }, []);

  useEffect(() => {
    const nodes = ["dashboard", "dataset", "intelligence", "training", "analytics", "analyzer", "risk", "methodology"].map((id) => document.getElementById(id)).filter(Boolean);
    if (typeof IntersectionObserver === "undefined") return undefined;
    const observer = new IntersectionObserver((entries) => {
      const visible = entries.filter((entry) => entry.isIntersecting).sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
      if (visible) setActiveSection(visible.target.id);
    }, { rootMargin: "-20% 0px -60% 0px", threshold: [0.05, 0.25, 0.6] });
    nodes.forEach((node) => observer.observe(node));
    return () => observer.disconnect();
  }, [dataset, model, prediction]);

  const livePrediction = useMemo(() => {
    if (!prediction) return null;
    return {
      ...prediction,
      threshold,
      isFraud: prediction.isFraud ?? prediction.probability >= threshold,
      riskLevel: riskFromProbability(prediction.probability, threshold, model?.riskBands || prediction.riskBands),
    };
  }, [model, prediction, threshold]);

  const activeWorkflowIndex = !dataset
    ? 0
    : modelState === "training"
      ? 2
      : !model
        ? 1
        : analysisState === "analyzing"
          ? 4
          : !prediction
            ? 3
            : 5;
  const illustrationState = analysisState === "analyzing" ? "analyzing" : livePrediction ? (livePrediction.isFraud ? "fraud" : "safe") : "idle";

  return (
    <div className={`app-shell ${reducedMotion ? "reduced-motion" : ""}`}>
      <style>{STYLES}</style>
      <div className="ambient" aria-hidden="true">{reducedMotion ? <img className="ambient-video" src="/background/website-background-poster.jpg" alt="" /> : <video className="ambient-video" src="/background/website-background.mp4" poster="/background/website-background-poster.jpg" autoPlay muted loop playsInline preload="auto" />}<span className="ambient-veil" /><span className="ambient-blob blob-one" /><span className="ambient-blob blob-two" /><span className="ambient-blob blob-three" /><span className="ambient-grid-lines" /><span className="ambient-particle particle-one" /><span className="ambient-particle particle-two" /><span className="ambient-particle particle-three" /><span className="ambient-particle particle-four" /></div>
      <a className="skip-link" href="#main-content">Skip to dashboard content</a>
      <header className="topbar">
        <div className="topbar-inner">
          <button type="button" className="brand" onClick={() => navigate("dashboard")} aria-label="Go to dashboard"><span className="brand-mark"><Icon name="shield" size={20} /></span><span className="brand-copy"><strong>Fraud Detection</strong><small>Risk intelligence platform</small></span></button>
          <nav className="topnav" aria-label="Primary navigation"><button type="button" className={activeSection === "dashboard" ? "active" : ""} onClick={() => navigate("dashboard")}>Dashboard</button><button type="button" className={activeSection === "dataset" ? "active" : ""} onClick={() => navigate("dataset")}>Dataset</button><button type="button" className={activeSection === "training" || activeSection === "analytics" ? "active" : ""} onClick={() => navigate("training")}>Model</button><button type="button" className={activeSection === "analyzer" ? "active" : ""} onClick={() => navigate("analyzer")}>Analyzer</button><button type="button" className={activeSection === "risk" ? "active" : ""} onClick={() => navigate("risk")}>Risk</button></nav>
          <div className="topbar-actions"><button type="button" className="theme-toggle" onClick={toggleTheme} aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`} title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}><span className="theme-toggle-icon"><Icon name="sun" size={16} className="theme-toggle-sun" /><Icon name="moon" size={16} className="theme-toggle-moon" /></span><span>{theme === "dark" ? "Light" : "Dark"}</span></button><span className="topbar-date">PaySim · secure session</span></div>
        </div>
      </header>
      <main id="main-content" className="page">
        <section id="dashboard" className="hero section-block">
          <div className="hero-copy"><div className="hero-kicker"><span className="kicker-line" /><span>AI-POWERED PAYMENT SECURITY</span><span className="kicker-line" /></div><h1>Online payment<br /><span className="gradient-text">fraud detection</span></h1><p>Detect suspicious transactions with intelligent machine learning and real-time risk analysis.</p><div className="hero-actions"><button type="button" className="primary-button" onClick={() => navigate(dataset ? "analyzer" : "dataset")}><Icon name="zap" size={18} />{dataset ? "Open transaction analyzer" : "Start with your dataset"}<Icon name="arrow" size={16} /></button><button type="button" className="quiet-button" onClick={() => navigate("methodology")}><Icon name="layers" size={17} />View methodology</button></div><div className="hero-signals"><span><Icon name="checkCircle" size={15} />PaySim schema</span><span><Icon name="activity" size={15} />Calibrated risk engine</span><span><Icon name="scan" size={15} />{API_ENABLED ? "SHAP-ready evidence" : "Browser-side attribution"}</span></div></div><div className="hero-visual-wrap"><SecurityIllustration state={illustrationState} heroVideo={!reducedMotion && theme === "light"} /><div className="hero-visual-caption"><span className="caption-line" /><span>Protection layer 01</span><strong>Decision intelligence</strong></div></div>
        </section>
        <StatusBar apiStatus={apiStatus} datasetState={datasetState} modelState={modelState} analysisState={analysisState} onRefresh={refreshConnection} />
        <WorkflowTimeline activeIndex={activeWorkflowIndex} onNavigate={navigate} />
        <DatasetSection dataset={dataset} datasetState={datasetState} datasetError={datasetError} selectedFile={selectedFile} dragActive={dragActive} uploadProgress={uploadProgress} onBrowse={handleBrowse} onDrop={handleDrop} onDragEnter={(event) => { event.preventDefault(); setDragActive(true); }} onDragLeave={(event) => { event.preventDefault(); setDragActive(false); }} onSample={handleSample} onReset={resetDataset} />
        <section id="intelligence" className="section-block intelligence-anchor" aria-label="Dataset intelligence">{dataset ? <DatasetIntelligence dataset={dataset} /> : <EmptyState icon="chart" title="Dataset intelligence is locked" message="Load a valid dataset to unlock distribution and quality analytics." />}</section>
        <TrainingPanel dataset={dataset} model={model} modelState={modelState} trainingStage={trainingStage} trainingProgress={trainingProgress} trainingError={trainingError} onTrain={handleTrain} />
        <section id="analytics" className="section-block" aria-labelledby="analytics-title"><SectionHeading eyebrow="04 / MODEL EVIDENCE" title="Model analytics" description="Inspect the held-out evaluation before using the engine for transaction decisions." icon="chart" titleId="analytics-title" /><ModelAnalytics model={model} /></section>
        <AnalyzerPanel model={model} form={transaction} onFormChange={updateTransaction} threshold={threshold} onThresholdChange={setThreshold} analysisState={analysisState} analysisError={analysisError} onAnalyze={handleAnalyze} onNavigate={navigate} />
        <PredictionResult prediction={prediction} livePrediction={livePrediction} analysisState={analysisState} analysisError={analysisError} model={model} onNavigate={navigate} />
        <Methodology onNavigate={navigate} />
      </main>
      <footer className="footer"><div className="footer-inner"><span><Icon name="shield" size={15} />Fraud Detection Risk Intelligence</span><span>Real dataset evidence · no fabricated model output</span><span>© {new Date().getFullYear()}</span></div></footer>
      <Toast toast={toast} onClose={() => setToast(null)} />
      <input ref={fileInputRef} type="file" accept=".csv,text/csv" hidden onChange={(event) => handleDrop(event.target.files?.[0])} />
    </div>
  );
}

const STYLES = `
:root {
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  color: #17243a;
  background: var(--page-bg);
  font-synthesis: none;
  text-rendering: optimizeLegibility;
  --ink: #17243a;
  --ink-soft: #53637a;
  --muted: #7b8ba1;
  --line: #dce7f1;
  --line-strong: #c5d5e5;
  --surface: rgba(255, 255, 255, .88);
  --surface-solid: #ffffff;
  --surface-blue: #f3f8ff;
  --surface-teal: #effbfa;
  --navy: #102744;
  --blue: #2563eb;
  --blue-deep: #1d4ed8;
  --teal: #0d9488;
  --cyan: #06b6d4;
  --green: #16a34a;
  --amber: #d97706;
  --coral: #e05260;
  --red: #c6283d;
  --shadow-sm: 0 5px 18px rgba(30, 66, 102, .06);
  --shadow: 0 14px 34px rgba(30, 66, 102, .09);
  --shadow-lg: 0 25px 60px rgba(30, 66, 102, .15);
  --radius: 18px;
  --radius-sm: 11px;
  --page-bg: #f3f8fc;
  --shell-gradient: linear-gradient(135deg, #edf5fc 0%, #f8fbfd 43%, #eefafa 100%);
  --focus-ring: rgba(37, 99, 235, .28);
  --topbar-bg: rgba(255, 255, 255, .76);
  --hover-line: #9ec0de;
  --grid-line: rgba(62, 116, 166, .06);
}
[data-theme="dark"] {
  color: #e8eefb;
  background: #070b14;
  --ink: #e8eefb;
  --ink-soft: #a9b7cd;
  --muted: #7d8ba3;
  --line: #22304a;
  --line-strong: #33456a;
  --surface: rgba(19, 27, 44, .88);
  --surface-solid: #131b2c;
  --surface-blue: #16203a;
  --surface-teal: #10222c;
  --navy: #cfe0f7;
  --blue: #60a5fa;
  --blue-deep: #93c5fd;
  --teal: #2dd4bf;
  --cyan: #22d3ee;
  --green: #4ade80;
  --amber: #fbbf24;
  --coral: #fb7185;
  --red: #f87171;
  --shadow-sm: 0 5px 18px rgba(0, 0, 0, .34);
  --shadow: 0 14px 34px rgba(0, 0, 0, .46);
  --shadow-lg: 0 25px 60px rgba(0, 0, 0, .58);
  --page-bg: #070b14;
  --shell-gradient: linear-gradient(135deg, #0a1120 0%, #0b1424 43%, #08161c 100%);
  --focus-ring: rgba(96, 165, 250, .45);
  --topbar-bg: rgba(15, 22, 38, .78);
  --hover-line: #3d5a86;
  --grid-line: rgba(148, 176, 220, .05);
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body { margin: 0; min-width: 320px; background: var(--page-bg); color: var(--ink); }
body, button, input, select { font-family: inherit; }
button, input, select { font-size: inherit; }
button { cursor: pointer; }
button:disabled { cursor: not-allowed; }
button, a, input, select, summary { -webkit-tap-highlight-color: transparent; }
button:focus-visible, a:focus-visible, input:focus-visible, select:focus-visible, summary:focus-visible { outline: 3px solid var(--focus-ring); outline-offset: 3px; }
.app-shell { min-height: 100vh; position: relative; overflow: hidden; background: var(--shell-gradient); }
.ambient { position: fixed; inset: 0; z-index: 0; pointer-events: none; overflow: hidden; }
.ambient-video { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; opacity: .42; }
.ambient-veil { position: absolute; inset: 0; background: linear-gradient(180deg, rgba(243, 248, 252, .8), rgba(243, 248, 252, .64)); }
.ambient-blob { position: absolute; display: block; border-radius: 50%; filter: blur(2px); opacity: .42; mix-blend-mode: multiply; }
.blob-one { width: 42vw; height: 42vw; max-width: 620px; max-height: 620px; left: -15vw; top: 9vh; background: radial-gradient(circle, rgba(67, 151, 255, .2), rgba(67, 151, 255, 0) 68%); animation: ambient-drift-one 20s ease-in-out infinite alternate; }
.blob-two { width: 38vw; height: 38vw; max-width: 560px; max-height: 560px; right: -12vw; top: 22vh; background: radial-gradient(circle, rgba(15, 185, 170, .18), rgba(15, 185, 170, 0) 68%); animation: ambient-drift-two 24s ease-in-out infinite alternate; }
.blob-three { width: 32vw; height: 32vw; max-width: 480px; max-height: 480px; left: 42vw; bottom: -15vh; background: radial-gradient(circle, rgba(106, 171, 255, .14), rgba(106, 171, 255, 0) 70%); animation: ambient-drift-three 18s ease-in-out infinite alternate; }
.ambient-grid-lines { position: absolute; inset: 0; opacity: .23; background-image: linear-gradient(var(--grid-line) 1px, transparent 1px), linear-gradient(90deg, var(--grid-line) 1px, transparent 1px); background-size: 72px 72px; mask-image: linear-gradient(to bottom, black, transparent 78%); }
.ambient-particle { position: absolute; width: 5px; height: 5px; border-radius: 50%; background: #4aa5dc; box-shadow: 0 0 15px 4px rgba(74, 165, 220, .35); opacity: .45; animation: particle-float 9s ease-in-out infinite; }
.particle-one { left: 16%; top: 31%; animation-delay: -2s; }
.particle-two { left: 78%; top: 19%; width: 3px; height: 3px; background: #0ea5a4; animation-delay: -5s; }
.particle-three { left: 63%; top: 71%; width: 4px; height: 4px; background: #618cf0; animation-delay: -7s; }
.particle-four { left: 35%; top: 82%; width: 3px; height: 3px; background: #3bb8b1; animation-delay: -1s; }
@keyframes ambient-drift-one { from { transform: translate3d(-3%, -2%, 0) scale(.96); } to { transform: translate3d(8%, 7%, 0) scale(1.08); } }
@keyframes ambient-drift-two { from { transform: translate3d(4%, 0, 0) scale(1); } to { transform: translate3d(-8%, 9%, 0) scale(1.1); } }
@keyframes ambient-drift-three { from { transform: translate3d(3%, 4%, 0) scale(1); } to { transform: translate3d(-10%, -8%, 0) scale(1.12); } }
@keyframes particle-float { 0%, 100% { transform: translate3d(0, 0, 0); opacity: .25; } 50% { transform: translate3d(14px, -24px, 0); opacity: .7; } }
.skip-link { position: fixed; top: -50px; left: 20px; z-index: 100; padding: 10px 14px; border-radius: 8px; background: var(--navy); color: #fff; text-decoration: none; transition: top .2s ease; }
.skip-link:focus { top: 16px; }
.topbar { position: sticky; top: 0; z-index: 30; width: 100%; border-bottom: 1px solid var(--line); background: var(--topbar-bg); backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px); }
.topbar-inner { width: min(calc(100% - 48px), 1440px); min-height: 70px; margin: 0 auto; display: flex; align-items: center; gap: 28px; }
.brand { border: 0; padding: 0; background: transparent; color: var(--ink); display: inline-flex; align-items: center; gap: 11px; text-align: left; }
.brand-mark { width: 37px; height: 37px; display: inline-grid; place-items: center; border-radius: 11px; color: #fff; background: linear-gradient(135deg, #2563eb, #0d9488); box-shadow: 0 7px 18px rgba(37, 99, 235, .22); }
.brand-copy { display: grid; gap: 1px; }
.brand-copy strong { font-size: .95rem; letter-spacing: -.02em; }
.brand-copy small { font-size: .68rem; color: var(--muted); letter-spacing: .04em; text-transform: uppercase; }
.topnav { display: flex; align-items: center; gap: 4px; margin-left: auto; overflow-x: auto; scrollbar-width: none; }
.topnav::-webkit-scrollbar { display: none; }
.topnav button { position: relative; border: 0; border-radius: 8px; padding: 9px 11px; background: transparent; color: var(--ink-soft); font-size: .78rem; font-weight: 700; white-space: nowrap; transition: color .2s ease, background .2s ease, transform .2s ease; }
.topnav button:hover { color: var(--blue); background: rgba(37, 99, 235, .07); transform: translateY(-1px); }
.topnav button.active { color: var(--blue-deep); background: rgba(37, 99, 235, .1); }
.topnav button.active::after { position: absolute; content: ""; left: 11px; right: 11px; bottom: 4px; height: 2px; border-radius: 2px; background: linear-gradient(90deg, var(--blue), var(--teal)); }
.topbar-actions { display: flex; align-items: center; gap: 14px; }
.theme-toggle { position: relative; display: inline-flex; align-items: center; gap: 7px; border: 1px solid var(--line); border-radius: 999px; padding: 7px 12px 7px 9px; background: var(--topbar-bg); color: var(--ink-soft); font-size: .7rem; font-weight: 800; white-space: nowrap; transition: border .2s ease, transform .2s ease, box-shadow .2s ease, color .2s ease; }
.theme-toggle:hover { border-color: var(--hover-line); transform: translateY(-1px); box-shadow: var(--shadow-sm); color: var(--ink); }
.theme-toggle-icon { position: relative; width: 16px; height: 16px; flex: 0 0 auto; display: grid; place-items: center; }
.theme-toggle-icon svg { position: absolute; transition: transform .32s ease, opacity .32s ease; }
.theme-toggle-sun { opacity: 1; transform: rotate(0) scale(1); }
.theme-toggle-moon { opacity: 0; transform: rotate(70deg) scale(.5); }
[data-theme="light"] .theme-toggle-sun { opacity: 0; transform: rotate(-70deg) scale(.5); }
[data-theme="light"] .theme-toggle-moon { opacity: 1; transform: rotate(0) scale(1); }
.topbar-date { color: var(--muted); font-size: .68rem; white-space: nowrap; }
.status-dot { width: 7px; height: 7px; display: inline-block; flex: 0 0 auto; border-radius: 50%; background: #9baabd; }
.status-good { background: var(--green); box-shadow: 0 0 0 3px rgba(22, 163, 74, .12); }
.status-warn { background: var(--amber); box-shadow: 0 0 0 3px rgba(217, 119, 6, .12); }
.status-danger { background: var(--red); box-shadow: 0 0 0 3px rgba(198, 40, 61, .12); }
.status-neutral { background: #9baabd; }
.status-dot.is-pulsing { animation: status-pulse 2.1s ease-in-out infinite; }
@keyframes status-pulse { 0%, 100% { box-shadow: 0 0 0 3px rgba(37, 99, 235, .12); } 50% { box-shadow: 0 0 0 6px rgba(37, 99, 235, .02); } }
.page { position: relative; z-index: 1; width: min(calc(100% - 48px), 1440px); margin: 0 auto; padding: 0 0 70px; }
.section-block { scroll-margin-top: 92px; }
.hero { min-height: 545px; display: grid; grid-template-columns: minmax(0, 1.02fr) minmax(420px, .98fr); align-items: center; gap: 50px; padding: 72px 0 52px; }
.hero-copy { min-width: 0; }
.hero-kicker, .eyebrow { display: flex; align-items: center; gap: 9px; color: var(--blue-deep); font-size: .68rem; font-weight: 900; letter-spacing: .14em; line-height: 1.4; text-transform: uppercase; }
.kicker-line { width: 28px; height: 1px; background: linear-gradient(90deg, var(--blue), var(--teal)); }
.hero h1 { max-width: 720px; margin: 20px 0 19px; color: var(--navy); font-size: clamp(2.55rem, 5.2vw, 5.25rem); font-weight: 850; letter-spacing: -.065em; line-height: .98; text-wrap: balance; }
.gradient-text { background: linear-gradient(105deg, #1d4ed8 5%, #0d9488 58%, #2563eb 100%); -webkit-background-clip: text; background-clip: text; color: transparent; }
.hero-copy > p { max-width: 590px; margin: 0; color: var(--ink-soft); font-size: clamp(1rem, 1.5vw, 1.16rem); line-height: 1.7; }
.hero-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 11px; margin-top: 30px; }
.primary-button, .secondary-button, .quiet-button, .text-button, .icon-button { border: 0; display: inline-flex; align-items: center; justify-content: center; gap: 9px; transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease, background .2s ease, color .2s ease; }
.primary-button { min-height: 45px; padding: 0 17px; border-radius: 11px; background: linear-gradient(135deg, #1d4ed8, #087f8c); color: #fff; font-size: .77rem; font-weight: 850; letter-spacing: .035em; box-shadow: 0 9px 20px rgba(37, 99, 235, .2); }
.primary-button:hover:not(:disabled) { transform: translateY(-2px); box-shadow: 0 14px 28px rgba(37, 99, 235, .28); }
.primary-button:active:not(:disabled), .secondary-button:active:not(:disabled), .quiet-button:active:not(:disabled) { transform: translateY(1px) scale(.99); }
.primary-button:disabled { opacity: .48; box-shadow: none; }
.secondary-button { min-height: 39px; padding: 0 13px; border: 1px solid #c8d9e9; border-radius: 9px; background: rgba(255, 255, 255, .82); color: var(--blue-deep); font-size: .74rem; font-weight: 800; }
.secondary-button:hover:not(:disabled) { border-color: #8fb6d8; background: #fff; transform: translateY(-2px); box-shadow: var(--shadow-sm); }
.quiet-button { min-height: 40px; padding: 0 11px; background: transparent; color: var(--ink-soft); font-size: .77rem; font-weight: 800; }
.quiet-button:hover { color: var(--blue); transform: translateY(-2px); }
.text-button { padding: 7px 0; background: transparent; color: var(--blue-deep); font-size: .72rem; font-weight: 850; white-space: nowrap; }
.text-button:hover:not(:disabled) { color: var(--teal); transform: translateX(3px); }
.icon-button { width: 33px; height: 33px; border: 1px solid var(--line); border-radius: 9px; background: rgba(255, 255, 255, .74); color: var(--muted); }
.icon-button:hover { color: var(--red); border-color: #f0b6be; background: #fff5f6; transform: rotate(5deg); }
.hero-signals { display: flex; flex-wrap: wrap; gap: 9px 17px; margin-top: 28px; color: var(--ink-soft); font-size: .71rem; font-weight: 700; }
.hero-signals span { display: inline-flex; align-items: center; gap: 6px; }
.hero-signals svg { color: var(--teal); }
.hero-visual-wrap { position: relative; min-width: 0; }
.hero-visual-wrap::before { position: absolute; content: ""; width: 74%; height: 76%; left: 13%; top: 10%; border-radius: 50%; background: radial-gradient(circle, rgba(37, 99, 235, .13), rgba(13, 148, 136, .04) 47%, transparent 70%); filter: blur(8px); }
.security-visual { position: relative; min-height: 365px; display: grid; place-items: center; overflow: hidden; border: 1px solid rgba(179, 205, 228, .68); border-radius: 30px; background: linear-gradient(145deg, rgba(255, 255, 255, .72), rgba(231, 244, 252, .58)); box-shadow: inset 0 1px 0 rgba(255, 255, 255, .9), var(--shadow-lg); }
.security-visual::before { position: absolute; content: ""; inset: 14px; border: 1px dashed rgba(94, 151, 192, .23); border-radius: 22px; pointer-events: none; }
.security-visual svg { position: relative; z-index: 2; width: 94%; max-width: 530px; height: auto; overflow: visible; }
.security-visual .panel-bg-video { position: absolute; inset: 0; z-index: 0; width: 100%; height: 100%; object-fit: cover; opacity: .5; border-radius: inherit; }
.security-visual .panel-bg-veil { position: absolute; inset: 0; z-index: 0; background: linear-gradient(180deg, rgba(247, 251, 255, .74), rgba(243, 248, 252, .58)); }
.visual-halo { position: absolute; border-radius: 50%; border: 1px solid rgba(37, 99, 235, .13); animation: halo-breathe 6s ease-in-out infinite; }
.halo-one { width: 260px; height: 260px; }
.halo-two { width: 390px; height: 390px; animation-delay: -2.5s; opacity: .65; }
.visual-orbit { position: absolute; z-index: 1; border: 1px solid rgba(13, 148, 136, .16); border-radius: 50%; transform: rotate(-21deg); }
.orbit-one { width: 355px; height: 150px; animation: orbit-drift 9s ease-in-out infinite alternate; }
.orbit-two { width: 290px; height: 230px; transform: rotate(52deg); animation: orbit-drift-two 11s ease-in-out infinite alternate; }
@keyframes halo-breathe { 0%, 100% { transform: scale(.96); opacity: .45; } 50% { transform: scale(1.04); opacity: .9; } }
@keyframes orbit-drift { from { transform: rotate(-21deg) translateY(0); } to { transform: rotate(-11deg) translateY(10px); } }
@keyframes orbit-drift-two { from { transform: rotate(52deg) translateY(0); } to { transform: rotate(64deg) translateY(-9px); } }
.visual-network-line { fill: none; stroke: #73a8d3; stroke-width: 1.5; stroke-dasharray: 4 8; opacity: .42; animation: network-flow 8s linear infinite; }
.line-b { animation-delay: -3s; }
@keyframes network-flow { to { stroke-dashoffset: -80; } }
.network-node { fill: #3e96c5; opacity: .6; animation: node-pulse 3.4s ease-in-out infinite; }
.node-b { animation-delay: -1.2s; }.node-c { animation-delay: -2.1s; }
@keyframes node-pulse { 0%, 100% { opacity: .25; transform: scale(.8); transform-origin: center; } 50% { opacity: .85; transform: scale(1.2); transform-origin: center; } }
.payment-card-art { transform-origin: 210px 140px; animation: card-float 5s ease-in-out infinite; }
@keyframes card-float { 0%, 100% { transform: translateY(0) rotate(-1deg); } 50% { transform: translateY(-8px) rotate(1deg); } }
.contactless-wave { fill: none; stroke: #fff; stroke-width: 4; stroke-linecap: round; opacity: .9; animation: wave-expand 2.6s ease-out infinite; }
.wave-two { animation-delay: .65s; }.wave-three { animation-delay: 1.3s; }
@keyframes wave-expand { 0% { opacity: 0; transform: scale(.7); transform-origin: 340px 132px; } 35% { opacity: .9; } 100% { opacity: 0; transform: scale(1.12); transform-origin: 340px 132px; } }
.shield-body { fill: rgba(12, 47, 80, .95); stroke: rgba(255, 255, 255, .9); stroke-width: 2; filter: drop-shadow(0 8px 13px rgba(19, 67, 110, .24)); }
.shield-inner { fill: none; stroke: #73d9d0; stroke-width: 2; opacity: .9; }
.shield-check { fill: none; stroke: #8ce6c2; stroke-width: 6; stroke-linecap: round; stroke-linejoin: round; opacity: 0; stroke-dasharray: 70; stroke-dashoffset: 70; }
.shield-check.is-visible { animation: draw-check .8s .2s ease forwards; }
@keyframes draw-check { to { opacity: 1; stroke-dashoffset: 0; } }
.shield-alert { fill: none; stroke: #ffb3a5; stroke-width: 6; stroke-linecap: round; }
.scan-line { fill: none; stroke: #75e4e0; stroke-width: 3; stroke-linecap: round; stroke-dasharray: 90; animation: scan-sweep 2.2s ease-in-out infinite; }
@keyframes scan-sweep { 0% { transform: translateY(-16px); opacity: 0; } 30%, 70% { opacity: 1; } 100% { transform: translateY(18px); opacity: 0; } }
.result-check circle, .result-alert circle { fill: #fff; stroke: #b9ead4; stroke-width: 2; }
.result-check path { fill: none; stroke: var(--green); stroke-width: 5; stroke-linecap: round; stroke-linejoin: round; }
.result-alert path { fill: none; stroke: var(--coral); stroke-width: 5; stroke-linecap: round; }
.result-check, .result-alert { animation: result-pop .7s cubic-bezier(.2, .8, .2, 1) both; }
@keyframes result-pop { from { opacity: 0; transform: scale(.5); transform-origin: 330px 226px; } to { opacity: 1; transform: scale(1); transform-origin: 330px 226px; } }
.visual-caption { position: absolute; z-index: 3; right: 20px; bottom: 17px; display: inline-flex; align-items: center; gap: 7px; color: var(--ink-soft); font-size: .68rem; font-weight: 800; }
.visual-caption-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--teal); box-shadow: 0 0 0 4px rgba(13, 148, 136, .12); }
.security-fraud .visual-caption-dot { background: var(--coral); box-shadow: 0 0 0 4px rgba(224, 82, 96, .12); }
.security-safe .visual-caption-dot { background: var(--green); box-shadow: 0 0 0 4px rgba(22, 163, 74, .12); }
.security-analyzing .visual-caption-dot { background: var(--blue); animation: status-pulse 1.5s ease-in-out infinite; }
.security-analyzing .payment-card-art { animation: card-float 2.2s ease-in-out infinite, scan-card 2.2s ease-in-out infinite; }
@keyframes scan-card { 0%, 100% { filter: brightness(1); } 50% { filter: brightness(1.22) saturate(1.18); } }
.hero-visual-caption { display: flex; align-items: center; gap: 8px; margin: 12px 20px 0; color: var(--muted); font-size: .66rem; font-weight: 800; letter-spacing: .04em; text-transform: uppercase; }
.caption-line { width: 32px; height: 1px; background: var(--teal); }
.hero-visual-caption strong { color: var(--ink-soft); }
.status-strip { position: relative; display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)) auto; align-items: stretch; overflow: hidden; }
.status-strip::before, .panel::before { position: absolute; content: ""; top: 0; left: 22px; right: 22px; height: 2px; background: linear-gradient(90deg, var(--blue), var(--teal), transparent); opacity: .8; }
.status-item { min-width: 0; display: flex; align-items: center; gap: 10px; padding: 16px 18px; border-right: 1px solid var(--line); }
.status-icon { width: 31px; height: 31px; display: grid; place-items: center; flex: 0 0 auto; border-radius: 9px; }
.status-icon-good { color: var(--green); background: #edfaf2; }.status-icon-warn { color: var(--amber); background: #fff8e8; }.status-icon-danger { color: var(--red); background: #fff1f2; }.status-icon-neutral { color: var(--muted); background: #f1f5f9; }
.status-copy { min-width: 0; display: grid; gap: 2px; }
.status-copy span { color: var(--muted); font-size: .67rem; font-weight: 700; }
.status-copy strong { overflow: hidden; color: var(--ink); font-size: .76rem; font-weight: 850; text-overflow: ellipsis; white-space: nowrap; }
.api-status { min-width: 132px; display: flex; align-items: center; justify-content: center; gap: 7px; padding: 12px; border: 0; background: none; color: var(--ink-soft); font-family: inherit; font-size: .65rem; font-weight: 850; text-align: center; transition: background .2s ease, color .2s ease; }
.api-status:hover { background: var(--surface-blue); }
.api-status-refresh { flex: 0 0 auto; opacity: .5; transition: opacity .2s ease, transform .4s ease; }
.api-status:hover .api-status-refresh { opacity: 1; transform: rotate(90deg); }
.api-status.status-good { color: var(--green); }.api-status.status-warn { color: var(--amber); }.api-status.status-danger { color: var(--red); }
.workflow-section { margin-top: 40px; }
.workflow-heading, .subsection-heading { display: flex; align-items: end; justify-content: space-between; gap: 20px; margin-bottom: 15px; }
.workflow-heading h2, .subsection-heading h3 { margin: 5px 0 0; color: var(--navy); font-size: clamp(1.15rem, 2vw, 1.48rem); letter-spacing: -.035em; line-height: 1.18; }
.workflow-caption { color: var(--muted); font-size: .72rem; font-weight: 700; }
.workflow-track { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 0; padding: 13px; overflow-x: auto; }
.workflow-step { position: relative; min-width: 112px; display: grid; justify-items: center; gap: 6px; padding: 10px 6px 9px; border: 0; border-radius: 13px; background: transparent; color: var(--muted); text-align: center; transition: background .2s ease, color .2s ease, transform .2s ease; }
.workflow-step:hover { color: var(--blue); background: rgba(37, 99, 235, .06); transform: translateY(-2px); }
.workflow-step.is-active { color: var(--blue-deep); background: linear-gradient(180deg, rgba(37, 99, 235, .12), rgba(13, 148, 136, .04)); }
.workflow-step.is-complete { color: var(--teal); }
.workflow-number { width: 34px; height: 34px; display: grid; place-items: center; border: 1px solid #c9d8e7; border-radius: 50%; background: #fff; color: var(--muted); font-size: .65rem; font-weight: 900; box-shadow: 0 4px 9px rgba(30, 66, 102, .06); transition: border .2s ease, color .2s ease, box-shadow .2s ease, transform .2s ease; }
.workflow-step.is-active .workflow-number { border-color: transparent; background: linear-gradient(135deg, var(--blue), var(--teal)); color: #fff; box-shadow: 0 7px 17px rgba(37, 99, 235, .25); animation: active-orb 2.5s ease-in-out infinite; }
.workflow-step.is-complete .workflow-number { border-color: #a6ddd1; background: #eafaf6; color: var(--green); }
@keyframes active-orb { 0%, 100% { box-shadow: 0 7px 17px rgba(37, 99, 235, .25), 0 0 0 0 rgba(37, 99, 235, .18); } 50% { box-shadow: 0 7px 17px rgba(37, 99, 235, .25), 0 0 0 8px rgba(37, 99, 235, 0); } }
.workflow-label { font-size: .67rem; font-weight: 900; letter-spacing: .06em; }
.workflow-detail { color: #8c9bad; font-size: .61rem; line-height: 1.25; }
.workflow-connector { align-self: center; width: 100%; height: 1px; margin: 0 -8px; background: #d5e1ec; transform: translateY(-12px); transition: background .5s ease, transform .5s ease; }
.workflow-connector.is-complete { background: linear-gradient(90deg, #91d8ca, var(--blue)); transform: translateY(-12px) scaleX(1.08); }
.section-heading { display: flex; align-items: end; justify-content: space-between; gap: 20px; margin-bottom: 23px; }
.section-heading-main { display: flex; align-items: flex-start; gap: 13px; min-width: 0; }
.section-icon { width: 42px; height: 42px; display: grid; place-items: center; flex: 0 0 auto; border: 1px solid #cfe0ef; border-radius: 12px; background: linear-gradient(145deg, #edf5ff, #effbf9); color: var(--blue); box-shadow: 0 5px 12px rgba(45, 105, 160, .08); }
.section-heading h2 { margin: 5px 0 0; color: var(--navy); font-size: clamp(1.35rem, 2.6vw, 2rem); letter-spacing: -.045em; line-height: 1.1; }
.section-heading p { max-width: 700px; margin: 8px 0 0; color: var(--ink-soft); font-size: .84rem; line-height: 1.55; }
.section-aside { flex: 0 0 auto; }
.secure-label, .live-chip, .threshold-chip, .availability-chip, .form-badge, .panel-badge { display: inline-flex; align-items: center; gap: 6px; border: 1px solid #cfe0ef; border-radius: 999px; padding: 7px 10px; background: rgba(255, 255, 255, .72); color: var(--ink-soft); font-size: .66rem; font-weight: 850; white-space: nowrap; }
.secure-label svg, .live-chip svg, .threshold-chip svg { color: var(--teal); }
.live-chip { border-color: #b9e1da; color: var(--teal); background: #f0fbf9; }
.live-chip-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--teal); box-shadow: 0 0 0 4px rgba(13, 148, 136, .12); }
.panel { position: relative; border: 1px solid rgba(211, 225, 238, .88); border-radius: var(--radius); background: var(--surface); box-shadow: var(--shadow-sm); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px); }
.panel:hover { box-shadow: var(--shadow); }
.panel-title-row { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; min-width: 0; }
.panel-title-main { display: flex; align-items: flex-start; gap: 9px; min-width: 0; }
.mini-icon { width: 28px; height: 28px; display: grid; place-items: center; flex: 0 0 auto; border-radius: 8px; background: #edf5ff; color: var(--blue); }
.panel-title-main h3 { margin: 1px 0 0; color: var(--ink); font-size: .86rem; letter-spacing: -.015em; }
.panel-title-main span { display: block; margin-top: 3px; color: var(--muted); font-size: .67rem; line-height: 1.35; }
.panel-badge { padding: 5px 8px; border-color: #d8e5f0; background: #f8fbfe; color: var(--muted); font-size: .59rem; }
.empty-state { min-height: 118px; display: flex; align-items: center; gap: 14px; padding: 20px; }
.empty-icon { width: 44px; height: 44px; display: grid; place-items: center; flex: 0 0 auto; border: 1px solid #d3e3f0; border-radius: 13px; background: linear-gradient(145deg, #f0f6ff, #effbf9); color: var(--blue); }
.empty-state strong { color: var(--ink); font-size: .88rem; }
.empty-state p { margin: 4px 0 0; color: var(--muted); font-size: .76rem; line-height: 1.5; }
.empty-state .secondary-button { margin-left: auto; }
.inline-alert { display: flex; align-items: flex-start; gap: 10px; margin-top: 15px; padding: 13px 15px; border: 1px solid; border-radius: 12px; font-size: .75rem; line-height: 1.45; }
.inline-alert > div { display: grid; gap: 3px; min-width: 0; }
.inline-alert strong { font-size: .76rem; }.inline-alert span { color: inherit; opacity: .82; }
.inline-alert.error { border-color: #f1c2c8; background: #fff5f6; color: var(--red); }.inline-alert.info { border-color: #bcdcf4; background: #f2f9ff; color: #23649a; }.inline-alert.compact { align-items: center; margin-top: 12px; padding: 10px 12px; }
.reveal { opacity: 0; transform: translateY(18px); transition: opacity .65s ease var(--reveal-delay, 0ms), transform .65s cubic-bezier(.2, .7, .2, 1) var(--reveal-delay, 0ms); }
.reveal.is-visible { opacity: 1; transform: translateY(0); }
.upload-layout { display: grid; grid-template-columns: minmax(0, 1.07fr) minmax(360px, .93fr); gap: 17px; }
.dropzone { position: relative; min-height: 310px; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 10px; padding: 28px; overflow: hidden; border: 1.5px dashed #a9c6de; border-radius: var(--radius); background: linear-gradient(145deg, rgba(247, 252, 255, .95), rgba(235, 249, 249, .74)); color: var(--ink-soft); text-align: center; transition: border .25s ease, background .25s ease, transform .25s ease, box-shadow .25s ease; }
.dropzone:hover, .dropzone.is-dragging { border-color: var(--blue); background: linear-gradient(145deg, #f3f9ff, #e7faf8); transform: translateY(-2px); box-shadow: 0 16px 32px rgba(37, 99, 235, .12); }
.dropzone.has-error { border-color: #e9aeb8; background: linear-gradient(145deg, #fff9fa, #fff4f5); }
.dropzone-glow { position: absolute; width: 230px; height: 130px; left: 50%; top: 6%; border-radius: 50%; background: radial-gradient(circle, rgba(37, 99, 235, .13), transparent 68%); transform: translateX(-50%); pointer-events: none; }
.dropzone-icon { position: relative; z-index: 1; width: 61px; height: 61px; display: grid; place-items: center; border: 1px solid #c7def0; border-radius: 18px; background: #fff; color: var(--blue); box-shadow: 0 12px 25px rgba(37, 99, 235, .12); }
.dropzone strong { position: relative; z-index: 1; color: var(--ink); font-size: 1rem; letter-spacing: -.02em; }
.dropzone > span { position: relative; z-index: 1; max-width: 330px; color: var(--muted); font-size: .72rem; line-height: 1.45; }
.dropzone-actions { position: relative; z-index: 1; display: flex; align-items: center; gap: 10px; margin-top: 4px; }.dropzone-or { color: var(--muted); font-size: .7rem; }
.selected-file { position: relative; z-index: 1; max-width: min(100%, 390px); display: flex; align-items: center; gap: 7px; padding: 7px 10px; border: 1px solid #cde0ee; border-radius: 9px; background: rgba(255, 255, 255, .8); color: var(--blue-deep); font-size: .68rem; font-weight: 800; }.selected-file span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }.selected-file small { color: var(--muted); font-size: .62rem; white-space: nowrap; }
.upload-progress-wrap { position: relative; z-index: 1; width: min(100%, 330px); display: grid; gap: 6px; margin-top: 3px; }.upload-progress-wrap > span { color: var(--muted); font-size: .63rem; }
.progress-track, .metric-progress, .threshold-range, .quality-track { height: 6px; overflow: hidden; border-radius: 999px; background: #e7eff6; }.progress-track > span, .metric-progress > span, .quality-track > span { display: block; height: 100%; border-radius: inherit; background: linear-gradient(90deg, var(--blue), var(--teal)); transition: width .6s ease; }
.requirements-panel { min-height: 310px; padding: 23px; }.requirements-heading { display: flex; align-items: center; gap: 10px; }.requirements-heading h3 { margin: 4px 0 0; color: var(--ink); font-size: .95rem; }.requirements-panel > p { margin: 17px 0 14px; color: var(--ink-soft); font-size: .74rem; line-height: 1.55; }
.column-pills { display: flex; flex-wrap: wrap; gap: 6px; }.column-pills span { padding: 5px 7px; border: 1px solid #d5e3ee; border-radius: 6px; background: #f7fbfe; color: #55708a; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: .61rem; }
.requirements-rule { height: 1px; margin: 20px 0 15px; background: var(--line); }.sample-callout { display: flex; align-items: center; gap: 10px; }.sample-icon { width: 35px; height: 35px; display: grid; place-items: center; flex: 0 0 auto; border-radius: 10px; background: linear-gradient(135deg, #eaf2ff, #e8fbf8); color: var(--blue); }.sample-callout > div:nth-child(2) { min-width: 0; display: grid; gap: 3px; }.sample-callout strong { color: var(--ink); font-size: .76rem; }.sample-callout span { color: var(--muted); font-size: .65rem; line-height: 1.35; }.sample-callout .text-button { margin-left: auto; }
.dataset-ready-block { margin-top: 26px; }.dataset-ready { display: flex; align-items: center; gap: 14px; padding: 19px 20px; }.dataset-ready-icon { width: 46px; height: 46px; display: grid; place-items: center; flex: 0 0 auto; border-radius: 13px; background: #eafaf2; color: var(--green); }.dataset-ready-copy { min-width: 0; }.dataset-ready-copy h3 { overflow: hidden; margin: 4px 0 3px; color: var(--ink); font-size: .92rem; text-overflow: ellipsis; white-space: nowrap; }.dataset-ready-copy p { margin: 0; color: var(--muted); font-size: .68rem; }.dataset-ready-meta { display: flex; align-items: center; gap: 12px; margin-left: auto; color: var(--muted); font-size: .64rem; font-weight: 800; white-space: nowrap; }.dataset-ready-meta span { display: inline-flex; align-items: center; gap: 5px; }.dataset-ready-meta svg { color: var(--teal); }
.metric-grid { display: grid; gap: 12px; }.dataset-metrics { grid-template-columns: repeat(4, minmax(0, 1fr)); margin-top: 14px; }.model-metrics { grid-template-columns: repeat(6, minmax(0, 1fr)); margin: 18px 0 22px; }.metric-card { min-width: 0; min-height: 136px; display: flex; flex-direction: column; padding: 16px; overflow: hidden; transition: transform .25s ease, box-shadow .25s ease, border .25s ease; }.metric-card:hover { transform: translateY(-4px); box-shadow: var(--shadow); border-color: #bed3e4; }.metric-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }.metric-icon { width: 31px; height: 31px; display: grid; place-items: center; border-radius: 9px; background: #eef5ff; color: var(--blue); }.metric-detail { color: var(--muted); font-size: .59rem; font-weight: 800; text-transform: uppercase; }.metric-label { margin-top: 13px; color: var(--muted); font-size: .68rem; font-weight: 800; }.metric-value { overflow: hidden; margin-top: 4px; color: var(--navy); font-size: clamp(1.22rem, 2vw, 1.65rem); letter-spacing: -.04em; line-height: 1.1; text-overflow: ellipsis; white-space: nowrap; }.metric-progress { height: 4px; margin-top: auto; }.metric-blue .metric-icon { background: #edf4ff; color: var(--blue); }.metric-teal .metric-icon { background: #eafaf8; color: var(--teal); }.metric-amber .metric-icon { background: #fff7e7; color: var(--amber); }.metric-slate .metric-icon { background: #f0f4f8; color: #64748b; }.metric-red .metric-icon, .metric-coral .metric-icon { background: #fff0f2; color: var(--coral); }.metric-green .metric-icon { background: #eafaf2; color: var(--green); }.metric-indigo .metric-icon { background: #eef0ff; color: #4f46e5; }
.intelligence-block { margin-top: 24px; }.live-chip { align-self: center; }.chart-grid { display: grid; gap: 14px; }.chart-grid-two { grid-template-columns: repeat(2, minmax(0, 1fr)); }.chart-card { min-width: 0; min-height: 270px; padding: 19px; overflow: hidden; }.chart-card > .vertical-chart, .chart-card > .donut-layout, .chart-card > .rate-visual, .chart-card > .single-stat-visual, .chart-card > .quality-panel, .chart-card > .line-chart, .chart-card > .confusion-wrap, .chart-card > .importance-list { margin-top: 20px; }.chart-empty { min-height: 175px; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 8px; color: var(--muted); font-size: .7rem; text-align: center; }.chart-empty svg { color: #8fb2cc; }.chart-empty.small { min-height: 125px; font-size: .67rem; }
.donut-layout { display: grid; grid-template-columns: minmax(150px, .9fr) minmax(130px, 1.1fr); align-items: center; gap: 10px; min-height: 205px; }.donut-visual { position: relative; width: min(100%, 190px); aspect-ratio: 1; margin: 0 auto; }.donut-visual svg { width: 100%; height: 100%; transform: rotate(-90deg); overflow: visible; }.donut-track, .donut-segment { fill: none; stroke-width: 14; }.donut-track { stroke: #e5eef6; }.donut-segment { stroke: var(--coral); stroke-linecap: round; stroke-dasharray: 0 var(--circumference); animation: donut-sweep 1.25s .2s cubic-bezier(.2, .8, .2, 1) forwards; }.donut-center { position: absolute; inset: 0; display: grid; place-content: center; gap: 3px; text-align: center; }.donut-center strong { color: var(--navy); font-size: 1.18rem; letter-spacing: -.05em; }.donut-center span { color: var(--muted); font-size: .62rem; font-weight: 800; }.donut-legend { display: grid; gap: 12px; }.donut-legend > div { display: grid; grid-template-columns: 10px 1fr auto; align-items: center; gap: 7px; color: var(--ink-soft); font-size: .68rem; }.donut-legend strong { color: var(--ink); font-size: .71rem; }.legend-dot { width: 7px; height: 7px; border-radius: 50%; }.dot-red { background: var(--coral); }.dot-blue { background: var(--blue); }.dot-muted { background: #b7c5d2; }
@keyframes donut-sweep { from { stroke-dasharray: 0 var(--circumference); stroke-dashoffset: 0; } to { stroke-dasharray: var(--segment-length) var(--circumference); stroke-dashoffset: var(--target-offset); } }
.rate-visual { display: flex; flex-direction: column; align-items: center; justify-content: center; min-height: 205px; text-align: center; }.rate-ring { width: 150px; height: 150px; display: grid; place-items: center; border-radius: 50%; background: conic-gradient(var(--coral) var(--rate), #e7eef5 0); position: relative; }.rate-ring::before { position: absolute; content: ""; inset: 12px; border-radius: 50%; background: #fff; box-shadow: inset 0 0 0 1px #e2ebf3; }.rate-ring > div { position: relative; display: grid; gap: 3px; }.rate-ring strong { color: var(--navy); font-size: 1.2rem; letter-spacing: -.05em; }.rate-ring span { color: var(--muted); font-size: .62rem; font-weight: 800; }.rate-visual p { max-width: 260px; margin: 15px 0 0; color: var(--muted); font-size: .66rem; line-height: 1.45; }
.vertical-chart { position: relative; min-height: 205px; padding: 8px 3px 0; }.bar-grid { position: absolute; inset: 9px 0 30px; display: flex; flex-direction: column; justify-content: space-between; pointer-events: none; }.bar-grid span { display: block; height: 1px; background: #e7eef5; }.bar-columns { position: relative; z-index: 1; height: 174px; display: flex; align-items: stretch; justify-content: space-around; gap: 8px; padding: 0 4px; }.bar-column { min-width: 0; flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: end; gap: 7px; }.bar-track { width: min(32px, 72%); height: 145px; display: flex; align-items: end; border-radius: 8px 8px 3px 3px; background: #edf3f8; overflow: hidden; }.bar-fill { width: 100%; display: block; border-radius: 8px 8px 3px 3px; background: linear-gradient(180deg, #3c8df0, #2563eb 56%, #0d9488); transform-origin: bottom; animation: bar-grow .85s var(--bar-delay, 0ms) cubic-bezier(.2, .8, .2, 1) both; }.bar-column:nth-child(2n) .bar-fill { background: linear-gradient(180deg, #32bfb0, #0d9488); }.bar-label { width: 100%; overflow: hidden; color: var(--muted); font-size: .58rem; font-weight: 800; text-align: center; text-overflow: ellipsis; white-space: nowrap; }.bar-tooltip { position: absolute; opacity: 0; color: var(--blue-deep); font-size: .58rem; font-weight: 900; transform: translateY(4px); transition: opacity .2s ease, transform .2s ease; }.bar-column:hover .bar-tooltip { opacity: 1; transform: translateY(0); }.axis-caption { margin-top: 7px; color: #9aa9b8; font-size: .59rem; font-weight: 800; text-align: center; text-transform: uppercase; letter-spacing: .08em; }
@keyframes bar-grow { from { transform: scaleY(0); opacity: .3; } to { transform: scaleY(1); opacity: 1; } }
.quality-panel { display: flex; align-items: center; gap: 13px; padding: 17px 19px; border-radius: 14px; background: linear-gradient(110deg, rgba(239, 249, 247, .85), rgba(255, 255, 255, .78)); }.quality-orb { width: 44px; height: 44px; display: grid; place-items: center; flex: 0 0 auto; border-radius: 50%; }.quality-orb.is-clean { background: #dcf8e8; color: var(--green); }.quality-orb.is-warning { background: #fff0ce; color: var(--amber); }.quality-orb.is-pending { background: #e9f1f8; color: var(--muted); }.quality-copy { min-width: 0; display: grid; gap: 4px; }.quality-copy strong { color: var(--ink); font-size: .78rem; }.quality-copy span { color: var(--muted); font-size: .66rem; line-height: 1.4; }.quality-stats { display: flex; gap: 22px; margin-left: auto; }.quality-stats > div { display: grid; gap: 3px; text-align: right; }.quality-stats span { color: var(--muted); font-size: .6rem; }.quality-stats strong { color: var(--ink); font-size: .82rem; }
.single-stat-visual { min-height: 190px; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 8px; text-align: center; }.single-stat-number { color: var(--navy); font-size: 2rem; font-weight: 850; letter-spacing: -.06em; }.single-stat-visual > span { color: var(--muted); font-size: .67rem; }.quality-track { width: min(100%, 220px); height: 5px; margin-top: 5px; }
.training-layout { display: grid; grid-template-columns: minmax(300px, .8fr) minmax(0, 1.2fr); gap: 15px; }.model-spec-card, .training-console { min-height: 420px; padding: 23px; }.model-spec-card { overflow: hidden; background: linear-gradient(150deg, rgba(244, 249, 255, .94), rgba(239, 252, 249, .8)); }.model-spec-card::after { position: absolute; content: ""; width: 260px; height: 260px; right: -110px; bottom: -120px; border-radius: 50%; background: radial-gradient(circle, rgba(37, 99, 235, .12), transparent 68%); }.model-spec-top { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 33px; }.model-orbit { width: 52px; height: 52px; display: grid; place-items: center; border: 1px solid #bcd9ed; border-radius: 16px; background: #fff; color: var(--blue); box-shadow: 0 10px 22px rgba(37, 99, 235, .13); animation: model-orbit 5s ease-in-out infinite; }.state-pill { display: inline-flex; align-items: center; gap: 6px; padding: 6px 8px; border: 1px solid #d9e5ef; border-radius: 999px; background: #fff; color: var(--muted); font-size: .58rem; font-weight: 900; letter-spacing: .08em; }.state-ready { border-color: #b9e2d4; color: var(--green); }.state-training { border-color: #f2d59e; color: var(--amber); }.model-spec-card h3 { max-width: 330px; margin: 7px 0 10px; color: var(--navy); font-size: 1.45rem; letter-spacing: -.045em; line-height: 1.1; }.model-spec-card > p { max-width: 390px; margin: 0; color: var(--ink-soft); font-size: .75rem; line-height: 1.6; }.model-spec-list { display: grid; gap: 9px; margin-top: 28px; }.model-spec-list > div { display: grid; grid-template-columns: 22px 1fr auto; align-items: center; gap: 7px; padding: 9px 10px; border: 1px solid rgba(211, 229, 239, .8); border-radius: 9px; background: rgba(255, 255, 255, .65); color: var(--muted); font-size: .67rem; }.model-spec-list svg { color: var(--teal); }.model-spec-list strong { color: var(--ink-soft); font-size: .65rem; }.model-trained { display: flex; align-items: center; gap: 6px; margin-top: 19px; color: var(--green); font-size: .63rem; font-weight: 800; }
@keyframes model-orbit { 0%, 100% { transform: translateY(0) rotate(0); } 50% { transform: translateY(-5px) rotate(2deg); } }
.training-console { display: flex; flex-direction: column; }.console-heading { display: flex; align-items: flex-start; justify-content: space-between; gap: 15px; }.console-heading h3 { margin: 5px 0 0; color: var(--navy); font-size: 1.1rem; letter-spacing: -.035em; }.console-progress-label { color: var(--blue); font-size: 1.45rem; font-weight: 850; letter-spacing: -.05em; }.stage-list { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin: 23px 0 19px; }.training-stage { min-height: 38px; display: flex; align-items: center; gap: 8px; padding: 8px 9px; border: 1px solid #e2ebf3; border-radius: 9px; background: #fbfdff; color: #9aa8b6; font-size: .66rem; font-weight: 750; transition: border .25s ease, background .25s ease, color .25s ease, transform .25s ease; }.training-stage.is-done { border-color: #bfe5d8; background: #f0fbf7; color: var(--green); }.training-stage.is-active { border-color: #b9d4f0; background: #f0f6ff; color: var(--blue-deep); transform: translateX(3px); }.stage-marker { width: 22px; height: 22px; display: grid; place-items: center; flex: 0 0 auto; border-radius: 7px; background: #edf2f7; color: #9aa8b6; font-size: .58rem; font-weight: 900; }.is-done .stage-marker { background: #d7f5e8; color: var(--green); }.is-active .stage-marker { background: #dbeaff; color: var(--blue); }.stage-spinner { width: 11px; height: 11px; border: 2px solid rgba(37, 99, 235, .2); border-top-color: var(--blue); border-radius: 50%; animation: spin .8s linear infinite; }@keyframes spin { to { transform: rotate(360deg); } }.training-stage small { margin-left: auto; color: var(--blue); font-size: .54rem; font-weight: 800; }.console-progress { display: grid; gap: 7px; margin-top: auto; }.console-progress > span { color: var(--muted); font-size: .63rem; line-height: 1.4; }.full-width { width: 100%; margin-top: 18px; }.button-hint { display: inline-flex; align-items: center; justify-content: center; gap: 5px; margin-top: 9px; color: var(--muted); font-size: .63rem; }.button-hint svg { color: var(--amber); }
.analytics-content { min-width: 0; }.analytics-charts { margin-top: 0; }.model-note { display: flex; align-items: flex-start; gap: 8px; margin-top: 14px; padding: 12px 14px; border: 1px solid #cfe1ef; border-radius: 11px; background: rgba(243, 249, 255, .72); color: var(--ink-soft); font-size: .67rem; line-height: 1.45; }.model-note svg { flex: 0 0 auto; color: var(--blue); }.confusion-wrap { display: grid; grid-template-columns: 80px 1fr; gap: 8px; min-height: 210px; align-items: center; }.confusion-y-labels { display: grid; grid-template-rows: 1fr 1fr; gap: 7px; height: calc(100% - 10px); }.confusion-y-labels span { display: flex; align-items: center; justify-content: flex-end; color: var(--muted); font-size: .59rem; line-height: 1.2; text-align: right; }.confusion-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 7px; }.confusion-cell { min-height: 88px; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 5px; border: 1px solid rgba(196, 221, 238, .8); border-radius: 10px; background: rgba(37, 99, 235, var(--cell-strength)); color: var(--ink); animation: cell-in .6s var(--cell-delay) both; }.confusion-cell strong { color: var(--navy); font-size: 1.15rem; letter-spacing: -.04em; }.confusion-cell small { color: var(--muted); font-size: .56rem; }.confusion-cell::before { position: absolute; }.confusion-cell { position: relative; overflow: hidden; }.confusion-cell::after { position: absolute; content: ""; inset: 0; background: rgba(255, 255, 255, calc(.64 - var(--cell-strength))); pointer-events: none; }
@keyframes cell-in { from { opacity: 0; transform: scale(.75); } to { opacity: 1; transform: scale(1); } }
.line-chart { min-height: 225px; display: grid; grid-template-columns: 68px 1fr; gap: 7px; align-items: stretch; }.line-y-label, .line-x-label { color: var(--muted); font-size: .57rem; font-weight: 800; }.line-y-label { display: flex; align-items: center; justify-content: center; text-align: center; }.line-plot { position: relative; min-width: 0; padding-bottom: 23px; }.line-plot svg { position: absolute; inset: 0 0 24px; width: 100%; height: calc(100% - 24px); overflow: visible; }.line-grid { position: absolute; inset: 0 0 24px; display: flex; flex-direction: column; justify-content: space-between; }.line-grid span { height: 1px; background: #e6eef5; }.line-baseline { fill: none; stroke: #bac8d5; stroke-width: 1.3; stroke-dasharray: 5 6; opacity: .7; }.line-path { fill: none; stroke-width: 3; stroke-linecap: round; stroke-linejoin: round; stroke-dasharray: 900; stroke-dashoffset: 900; animation: draw-line 1.5s .1s ease forwards; }.line-x-label { position: absolute; right: 0; bottom: 0; left: 0; text-align: right; }
@keyframes draw-line { to { stroke-dashoffset: 0; } }
.importance-list { display: grid; gap: 12px; min-height: 205px; align-content: center; }.importance-row { display: grid; gap: 6px; }.importance-label { display: flex; align-items: center; justify-content: space-between; gap: 10px; color: var(--ink-soft); font-size: .64rem; }.importance-label strong { color: var(--blue-deep); font-size: .62rem; }.importance-track { height: 8px; overflow: hidden; border-radius: 999px; background: #e8eff6; }.importance-track span { display: block; height: 100%; border-radius: inherit; background: linear-gradient(90deg, #2d7df0, #10a99a); transform-origin: left; animation: importance-grow .85s var(--importance-delay, 0ms) cubic-bezier(.2, .8, .2, 1) both; }
@keyframes importance-grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
.availability-chip.is-ready { border-color: #b8e2d6; background: #f0fbf7; color: var(--green); }.availability-chip.is-locked { color: var(--muted); }
.analyzer-layout { display: grid; grid-template-columns: minmax(0, 1.12fr) minmax(300px, .88fr); gap: 16px; }.analyzer-form { padding: 23px; }.form-heading { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; margin-bottom: 21px; }.form-heading h3 { margin: 5px 0 0; color: var(--navy); font-size: 1.15rem; letter-spacing: -.04em; }.form-badge { padding: 6px 8px; border-color: #bfe1d9; background: #f0fbf7; color: var(--teal); font-size: .59rem; }.form-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px 13px; }.field { min-width: 0; display: grid; gap: 7px; }.field-label { display: flex; align-items: center; gap: 6px; color: var(--ink-soft); font-size: .68rem; font-weight: 850; }.field-icon { width: 21px; height: 21px; display: grid; place-items: center; border-radius: 6px; background: #eef5ff; color: var(--blue); }.field input, .field select { width: 100%; min-height: 42px; padding: 0 11px; border: 1px solid #cfdfed; border-radius: 9px; outline: none; background: rgba(255, 255, 255, .82); color: var(--ink); font-size: .78rem; font-weight: 700; transition: border .2s ease, box-shadow .2s ease, background .2s ease; }.field input:hover, .field select:hover { border-color: #9fbfda; }.field input:focus, .field select:focus { border-color: var(--blue); background: #fff; box-shadow: 0 0 0 4px rgba(37, 99, 235, .1); }.field small { color: var(--muted); font-size: .59rem; line-height: 1.25; }.threshold-panel { margin-top: 22px; padding: 17px; border: 1px solid #cfe1ee; border-radius: 13px; background: linear-gradient(135deg, #f4f9ff, #f0fbf9); }.threshold-heading { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; }.threshold-heading h3 { margin: 4px 0 0; color: var(--navy); font-size: .87rem; }.threshold-value { display: grid; justify-items: end; gap: 2px; }.threshold-value strong { color: var(--blue-deep); font-size: 1.1rem; letter-spacing: -.04em; }.threshold-value span { color: var(--muted); font-size: .59rem; }.threshold-range { width: 100%; height: 7px; margin: 21px 0 6px; appearance: none; background: linear-gradient(90deg, var(--coral) 0 var(--range-progress), #dfeaf2 var(--range-progress) 100%); cursor: pointer; }.threshold-range::-webkit-slider-thumb { width: 18px; height: 18px; appearance: none; border: 3px solid #fff; border-radius: 50%; background: var(--blue); box-shadow: 0 2px 8px rgba(37, 99, 235, .35); }.threshold-range::-moz-range-thumb { width: 13px; height: 13px; border: 3px solid #fff; border-radius: 50%; background: var(--blue); box-shadow: 0 2px 8px rgba(37, 99, 235, .35); }.threshold-scale { display: flex; justify-content: space-between; color: var(--muted); font-size: .58rem; }.threshold-explainer { display: flex; align-items: flex-start; gap: 7px; margin-top: 14px; color: var(--ink-soft); font-size: .63rem; line-height: 1.4; }.threshold-explainer svg { flex: 0 0 auto; color: var(--blue); }.analyze-button { width: 100%; min-height: 51px; margin-top: 18px; font-size: .8rem; }.button-arrow { width: 25px; height: 25px; display: grid; place-items: center; margin-left: auto; border-radius: 7px; background: rgba(255, 255, 255, .16); }.analyzer-side { display: grid; align-content: start; gap: 13px; }.analyzer-side .security-visual { min-height: 300px; }.security-visual.is-compact { min-height: 270px; }.security-visual.is-compact .visual-caption { right: 14px; bottom: 13px; font-size: .61rem; }.analyzer-side-note { display: flex; align-items: flex-start; gap: 9px; padding: 14px; }.analyzer-side-note > div:last-child { display: grid; gap: 4px; }.analyzer-side-note strong { color: var(--ink); font-size: .72rem; }.analyzer-side-note span { color: var(--muted); font-size: .63rem; line-height: 1.4; }
.result-section { margin-top: 36px; }.result-banner { display: flex; align-items: center; gap: 15px; padding: 21px 23px; border-radius: var(--radius); }.result-safe { border: 1px solid #b8e4d5; background: linear-gradient(110deg, #eefbf6, #f9fdfb); box-shadow: 0 14px 34px rgba(22, 163, 74, .09); }.result-fraud { border: 1px solid #f0b8bf; background: linear-gradient(110deg, #fff1f2, #fffafa); box-shadow: 0 14px 34px rgba(198, 40, 61, .1); }.result-banner-icon { width: 54px; height: 54px; display: grid; place-items: center; flex: 0 0 auto; border-radius: 15px; }.result-safe .result-banner-icon { background: #d8f7e8; color: var(--green); }.result-fraud .result-banner-icon { background: #ffdfe3; color: var(--red); animation: alert-breathe 2.4s ease-in-out infinite; }.result-banner-copy { min-width: 0; }.result-banner-copy h2 { margin: 4px 0 5px; color: var(--navy); font-size: clamp(1.1rem, 2.2vw, 1.55rem); letter-spacing: -.045em; }.result-banner-copy p { margin: 0; color: var(--ink-soft); font-size: .72rem; line-height: 1.45; }.result-banner-score { display: grid; justify-items: end; gap: 3px; margin-left: auto; text-align: right; }.result-banner-score span, .result-banner-score small { color: var(--muted); font-size: .61rem; }.result-banner-score strong { color: var(--navy); font-size: 1.25rem; letter-spacing: -.04em; }.result-fraud .result-banner-score strong { color: var(--red); }.result-fraud .result-banner-score small { color: var(--red); font-weight: 850; }
@keyframes alert-breathe { 0%, 100% { box-shadow: 0 0 0 0 rgba(198, 40, 61, .15); } 50% { box-shadow: 0 0 0 9px rgba(198, 40, 61, 0); } }
.result-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-top: 14px; }.result-grid .metric-card { min-height: 122px; }.result-visual-grid { display: grid; grid-template-columns: minmax(0, 1.05fr) minmax(280px, .95fr); gap: 14px; margin-top: 14px; }.gauge-card, .risk-card { min-height: 350px; padding: 20px; }.gauge-heading { display: flex; align-items: flex-start; justify-content: space-between; gap: 10px; }.gauge-heading h3 { margin: 5px 0 0; color: var(--navy); font-size: .95rem; }.gauge-live { display: inline-flex; align-items: center; gap: 6px; color: var(--muted); font-size: .6rem; font-weight: 800; }.gauge-wrap { position: relative; min-height: 245px; display: grid; place-items: center; margin-top: 5px; }.gauge-wrap svg { width: min(100%, 360px); height: auto; overflow: visible; }.gauge-segment { fill: none; stroke-width: 18; stroke-linecap: round; }.gauge-low { stroke: #bdebd4; }.gauge-medium { stroke: #f8df9c; }.gauge-high { stroke: #f4c0a1; }.gauge-critical { stroke: #ed9ca8; }.gauge-progress { fill: none; stroke-width: 18; stroke-linecap: round; stroke-dasharray: 100; stroke-dashoffset: 100; animation: gauge-sweep 1.35s .15s cubic-bezier(.2, .8, .2, 1) forwards; }.gauge-needle { stroke-width: 3; stroke-linecap: round; transform-box: view-box; transform-origin: 160px 160px; animation: needle-sweep 1.35s .15s cubic-bezier(.2, .8, .2, 1) both; }.gauge-hub { stroke: #fff; stroke-width: 3; }.gauge-wrap text { fill: #9aaaba; font-size: 10px; font-weight: 800; }.gauge-value { position: absolute; top: 54%; left: 50%; display: grid; justify-items: center; gap: 2px; transform: translate(-50%, -50%); }.gauge-value strong { font-size: 2rem; letter-spacing: -.07em; }.gauge-value span { color: var(--muted); font-size: .62rem; font-weight: 800; }.gauge-zones { display: grid; grid-template-columns: 1fr 1fr 1fr 1fr; gap: 4px; margin-top: -5px; }.gauge-zones span { padding: 5px 2px; border-radius: 6px; font-size: .54rem; font-weight: 900; text-align: center; }.zone-low { background: #edf9f1; color: var(--green); }.zone-medium { background: #fff8e8; color: var(--amber); }.zone-high, .zone-critical { background: #fff0f2; color: var(--red); }
@keyframes gauge-sweep { from { stroke-dashoffset: 100; } to { stroke-dashoffset: var(--gauge-offset); } }
@keyframes needle-sweep { from { transform: rotate(-180deg); } to { transform: rotate(var(--needle-angle)); } }
.risk-card { display: flex; flex-direction: column; }.risk-card-top { display: flex; align-items: center; justify-content: space-between; margin-bottom: 35px; }.risk-icon { width: 47px; height: 47px; display: grid; place-items: center; border-radius: 14px; }.risk-low .risk-icon { background: #e4f8ed; color: var(--green); }.risk-medium .risk-icon { background: #fff3d8; color: var(--amber); }.risk-high .risk-icon, .risk-critical .risk-icon { background: #ffe5e8; color: var(--red); }.risk-badge { padding: 7px 10px; border-radius: 999px; font-size: .64rem; font-weight: 900; letter-spacing: .08em; }.risk-low .risk-badge { background: #e5f8ed; color: var(--green); }.risk-medium .risk-badge { background: #fff2d5; color: var(--amber); }.risk-high .risk-badge, .risk-critical .risk-badge { background: #ffe2e6; color: var(--red); }.risk-card h3 { max-width: 380px; margin: 7px 0 10px; color: var(--navy); font-size: 1.15rem; letter-spacing: -.04em; line-height: 1.2; }.risk-card p { max-width: 390px; margin: 0; color: var(--ink-soft); font-size: .74rem; line-height: 1.55; }.risk-card-footer { display: flex; align-items: center; gap: 7px; margin-top: auto; padding-top: 20px; color: var(--muted); font-size: .66rem; font-weight: 800; }.risk-low .risk-card-footer { color: var(--green); }.risk-critical .risk-card-footer, .risk-high .risk-card-footer { color: var(--red); }
.explanation-card { margin-top: 14px; padding: 22px; }.explanation-heading { display: flex; align-items: center; gap: 10px; }.explanation-heading > div:nth-child(2) { min-width: 0; }.explanation-heading h3 { margin: 4px 0 0; color: var(--navy); font-size: 1rem; letter-spacing: -.03em; }.explanation-heading .panel-badge { margin-left: auto; }.explanation-intro { max-width: 700px; margin: 17px 0 18px; color: var(--ink-soft); font-size: .72rem; line-height: 1.5; }.explanation-list { display: grid; gap: 13px; }.explanation-row { display: grid; grid-template-columns: minmax(130px, .8fr) minmax(130px, 2fr) 63px; align-items: center; gap: 13px; }.explanation-label { min-width: 0; display: grid; gap: 3px; }.explanation-label span { overflow: hidden; color: var(--ink-soft); font-size: .7rem; font-weight: 850; text-overflow: ellipsis; white-space: nowrap; }.explanation-label small { overflow: hidden; color: var(--muted); font-size: .58rem; text-overflow: ellipsis; white-space: nowrap; }.explanation-track { height: 9px; overflow: hidden; border-radius: 999px; background: #e7eef4; }.explanation-track span { display: block; height: 100%; border-radius: inherit; transform-origin: left; animation: importance-grow .8s var(--explanation-delay, 0ms) cubic-bezier(.2, .8, .2, 1) both; }.explanation-track .is-positive { background: linear-gradient(90deg, #f29a83, var(--coral)); }.explanation-track .is-negative { background: linear-gradient(90deg, #72c9a8, var(--green)); }.explanation-row > strong { font-size: .68rem; text-align: right; }.positive-text { color: var(--coral); }.negative-text { color: var(--green); }.explanation-footnote { display: flex; align-items: flex-start; gap: 7px; margin-top: 18px; padding-top: 14px; border-top: 1px solid var(--line); color: var(--muted); font-size: .63rem; line-height: 1.45; }.explanation-footnote svg { flex: 0 0 auto; color: var(--blue); }.explanation-empty { min-height: 150px; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 7px; margin-top: 15px; text-align: center; }.explanation-empty strong { color: var(--ink); font-size: .78rem; }.explanation-empty span { max-width: 400px; color: var(--muted); font-size: .67rem; line-height: 1.45; }.technical-details { margin-top: 14px; overflow: hidden; }.technical-details summary { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 15px 18px; color: var(--ink-soft); font-size: .72rem; font-weight: 850; cursor: pointer; list-style: none; }.technical-details summary::-webkit-details-marker { display: none; }.technical-details summary span { display: inline-flex; align-items: center; gap: 7px; }.technical-details summary > svg { transition: transform .2s ease; }.technical-details[open] summary > svg { transform: rotate(180deg); }.technical-content { padding: 0 18px 17px; }.technical-content p { margin: 0 0 10px; color: var(--muted); font-size: .65rem; }.technical-content pre { max-height: 330px; overflow: auto; margin: 0; padding: 13px; border-radius: 10px; background: #102744; color: #b8e4ed; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: .62rem; line-height: 1.55; white-space: pre-wrap; word-break: break-word; }
.analysis-loading { min-height: 135px; display: flex; align-items: center; gap: 16px; padding: 22px; }.analysis-loader { width: 45px; height: 45px; display: flex; align-items: center; justify-content: center; gap: 4px; border: 1px solid #c9def1; border-radius: 14px; background: #f0f7ff; }.analysis-loader span { width: 5px; height: 15px; border-radius: 5px; background: var(--blue); animation: loader-bars 1s ease-in-out infinite; }.analysis-loader span:nth-child(2) { animation-delay: .15s; background: var(--teal); }.analysis-loader span:nth-child(3) { animation-delay: .3s; }.analysis-loading strong { color: var(--ink); font-size: .86rem; }.analysis-loading p { margin: 5px 0 0; color: var(--muted); font-size: .68rem; line-height: 1.4; }
@keyframes loader-bars { 0%, 100% { transform: scaleY(.55); opacity: .5; } 50% { transform: scaleY(1); opacity: 1; } }
.methodology-section { margin-top: 24px; }.methodology-flow { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 0; align-items: stretch; }.methodology-flow > .reveal { min-width: 0; }.methodology-card { width: 100%; min-height: 184px; display: flex; flex-direction: column; align-items: flex-start; gap: 7px; padding: 16px 14px; color: var(--ink); text-align: left; transition: transform .25s ease, box-shadow .25s ease, border .25s ease; }.methodology-card:hover { transform: translateY(-5px); border-color: #a9cbe3; box-shadow: var(--shadow); }.methodology-number { color: #aac0d2; font-size: .61rem; font-weight: 900; }.methodology-icon { width: 32px; height: 32px; display: grid; place-items: center; margin: 2px 0 3px; border-radius: 9px; background: #eef5ff; color: var(--blue); transition: transform .25s ease, background .25s ease; }.methodology-card:hover .methodology-icon { transform: rotate(-5deg) scale(1.06); background: #e6faf7; color: var(--teal); }.methodology-card > strong { color: var(--blue-deep); font-size: .6rem; letter-spacing: .1em; }.methodology-card > span:not(.methodology-number):not(.methodology-icon) { color: var(--ink); font-size: .72rem; font-weight: 850; }.methodology-card p { margin: 0; color: var(--muted); font-size: .62rem; line-height: 1.42; }.methodology-connector { align-self: center; width: 100%; height: 1px; margin: 0 -1px; background: linear-gradient(90deg, #bed3e3, #90cfc5); }.about-panel { margin-top: 17px; padding: 22px; }.about-heading { display: flex; align-items: center; gap: 10px; }.about-heading h3 { margin: 4px 0 0; color: var(--navy); font-size: 1rem; }.about-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 15px; margin-top: 18px; }.about-grid p { margin: 0; color: var(--ink-soft); font-size: .68rem; line-height: 1.55; }.about-grid strong { color: var(--ink); }.footer { position: relative; z-index: 1; border-top: 1px solid rgba(197, 213, 229, .7); background: rgba(247, 251, 254, .65); }.footer-inner { width: min(calc(100% - 48px), 1440px); min-height: 58px; margin: 0 auto; display: flex; align-items: center; justify-content: space-between; gap: 15px; color: var(--muted); font-size: .64rem; }.footer-inner span { display: inline-flex; align-items: center; gap: 6px; }.footer-inner span:first-child { color: var(--ink-soft); font-weight: 850; }.footer-inner svg { color: var(--teal); }
.toast { position: fixed; z-index: 80; right: 22px; bottom: 22px; max-width: min(390px, calc(100vw - 34px)); display: flex; align-items: center; gap: 10px; padding: 12px 13px; border: 1px solid; border-radius: 12px; background: rgba(255, 255, 255, .94); box-shadow: var(--shadow-lg); backdrop-filter: blur(16px); font-size: .72rem; font-weight: 750; animation: toast-in .4s cubic-bezier(.2, .8, .2, 1) both; }.toast-icon { width: 27px; height: 27px; display: grid; place-items: center; flex: 0 0 auto; border-radius: 8px; }.toast > span { min-width: 0; line-height: 1.4; }.toast button { width: 23px; height: 23px; display: grid; place-items: center; flex: 0 0 auto; margin-left: auto; border: 0; background: transparent; color: var(--muted); }.toast-success { border-color: #b7e1d4; color: #18784b; }.toast-success .toast-icon { background: #e5f8ed; color: var(--green); }.toast-error { border-color: #f1c2c8; color: #a52c3d; }.toast-error .toast-icon { background: #fff0f2; color: var(--red); }.toast-info { border-color: #c2ddf3; color: #23649a; }.toast-info .toast-icon { background: #eef7ff; color: var(--blue); }
@keyframes toast-in { from { opacity: 0; transform: translateY(16px) scale(.97); } to { opacity: 1; transform: translateY(0) scale(1); } }
@media (max-width: 1180px) {
  .hero { grid-template-columns: minmax(0, 1fr) minmax(360px, .86fr); gap: 28px; }
  .dataset-metrics { grid-template-columns: repeat(4, minmax(0, 1fr)); }
  .model-metrics { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .about-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .methodology-flow { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
  .methodology-connector { display: none; }
}
@media (max-width: 900px) {
  .topbar-inner, .page, .footer-inner { width: min(calc(100% - 32px), 760px); }
  .topbar-inner { gap: 15px; }.topbar-date { display: none; }.topnav { margin-left: 0; }.theme-toggle { margin-left: auto; }
  .hero { min-height: auto; grid-template-columns: 1fr; padding-top: 53px; }.hero-visual-wrap { max-width: 680px; width: 100%; margin: 0 auto; }.security-visual { min-height: 330px; }
  .status-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }.status-item:nth-child(2) { border-right: 0; }.status-item:nth-child(-n+2) { border-bottom: 1px solid var(--line); }.api-status { grid-column: span 2; min-height: 42px; border-top: 1px solid var(--line); }
  .upload-layout, .training-layout, .analyzer-layout, .result-visual-grid { grid-template-columns: 1fr; }
  .analyzer-side { grid-template-columns: 1fr 1fr; }.analyzer-side .security-visual { grid-column: span 2; }
  .model-spec-card, .training-console { min-height: auto; }
  .result-banner-score { display: none; }
}
@media (max-width: 680px) {
  .topbar-inner, .page, .footer-inner { width: min(calc(100% - 24px), 560px); }.topbar-inner { min-height: 62px; }.brand-copy small { display: none; }.brand-mark { width: 33px; height: 33px; }.brand-copy strong { font-size: .8rem; }.topnav { order: 3; width: 100%; flex: 1; margin: 0; }.topbar-inner { flex-wrap: wrap; padding: 9px 0 7px; }.topbar-actions { margin-left: auto; }.theme-toggle { padding: 7px 8px; font-size: .6rem; }.topnav button { padding: 7px 8px; font-size: .65rem; }
  .page { padding-bottom: 45px; }.hero { padding: 43px 0 32px; }.hero h1 { font-size: clamp(2.35rem, 12vw, 3.5rem); }.hero-copy > p { font-size: .9rem; }.hero-actions { align-items: stretch; flex-direction: column; }.hero-actions .primary-button, .hero-actions .quiet-button { width: 100%; }.hero-signals { gap: 8px 12px; font-size: .64rem; }.security-visual { min-height: 265px; border-radius: 22px; }.security-visual::before { inset: 9px; border-radius: 17px; }.visual-caption { right: 13px; bottom: 12px; font-size: .59rem; }.visual-orbit { transform: scale(.78) rotate(-21deg); }.orbit-two { transform: scale(.78) rotate(52deg); }
  .status-strip { grid-template-columns: 1fr 1fr; }.status-item { padding: 12px 10px; gap: 7px; }.status-icon { width: 27px; height: 27px; }.status-copy span { font-size: .59rem; }.status-copy strong { font-size: .67rem; }.api-status { font-size: .59rem; }
  .workflow-heading, .section-heading, .subsection-heading { align-items: flex-start; flex-direction: column; gap: 10px; }.workflow-caption, .section-aside, .live-chip { align-self: flex-start; }.workflow-track { grid-template-columns: repeat(6, 126px); justify-content: start; padding: 10px; }.workflow-step { min-width: 126px; }.workflow-connector { width: 100%; }
  .section-heading h2 { font-size: 1.35rem; }.section-heading p { font-size: .76rem; }.section-icon { width: 37px; height: 37px; border-radius: 10px; }
  .dropzone { min-height: 285px; padding: 22px 15px; }.requirements-panel { min-height: auto; padding: 18px; }.sample-callout { align-items: flex-start; flex-wrap: wrap; }.sample-callout .text-button { margin-left: 45px; }
  .dataset-ready { align-items: flex-start; flex-wrap: wrap; padding: 16px; }.dataset-ready-copy { flex: 1 1 calc(100% - 70px); }.dataset-ready-meta { width: 100%; margin-left: 0; padding-top: 9px; border-top: 1px solid var(--line); }.dataset-ready .icon-button { margin-left: auto; }
  .dataset-metrics, .model-metrics, .result-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }.metric-card { min-height: 122px; padding: 13px; }.metric-value { font-size: 1.2rem; }
  .chart-grid-two { grid-template-columns: 1fr; }.chart-card { padding: 16px; }.quality-panel { align-items: flex-start; flex-wrap: wrap; }.quality-stats { width: 100%; margin-left: 57px; justify-content: space-between; }.quality-stats > div { text-align: left; }
  .donut-layout { grid-template-columns: 1fr 1fr; }.donut-visual { max-width: 165px; }.donut-legend { gap: 9px; }.donut-legend > div { font-size: .62rem; }
  .form-grid { grid-template-columns: 1fr; gap: 13px; }.analyzer-form { padding: 17px; }.analyzer-side { grid-template-columns: 1fr; }.analyzer-side .security-visual { grid-column: auto; }.analyzer-side-note { padding: 12px; }
  .stage-list { grid-template-columns: 1fr; }.training-console, .model-spec-card { padding: 18px; }.model-spec-card h3 { font-size: 1.25rem; }
  .result-banner { align-items: flex-start; flex-wrap: wrap; padding: 17px; }.result-banner-icon { width: 45px; height: 45px; }.result-banner-copy { flex: 1; }.result-banner-score { display: flex; align-items: center; gap: 7px; width: 100%; margin: 0; padding-top: 10px; border-top: 1px solid rgba(198, 40, 61, .15); text-align: left; }.result-banner-score strong { font-size: 1rem; }.result-banner-score span, .result-banner-score small { font-size: .6rem; }.result-banner-score small { margin-left: auto; }
  .result-visual-grid { grid-template-columns: 1fr; }.gauge-card, .risk-card { min-height: auto; padding: 17px; }.gauge-wrap { min-height: 220px; }.explanation-card { padding: 17px; }.explanation-row { grid-template-columns: 1fr 70px; gap: 8px; }.explanation-track { grid-column: 1 / -1; grid-row: 2; }.explanation-row > strong { grid-column: 2; grid-row: 1; }.explanation-heading .panel-badge { display: none; }
  .methodology-flow { grid-template-columns: repeat(2, minmax(0, 1fr)); }.methodology-card { min-height: 175px; }.about-panel { padding: 17px; }.about-grid { grid-template-columns: 1fr; gap: 12px; }
  .footer-inner { min-height: 70px; flex-wrap: wrap; justify-content: center; padding: 12px 0; text-align: center; }.footer-inner span:nth-child(2) { width: 100%; order: 3; }
  .toast { right: 12px; bottom: 12px; }
}
@media (max-width: 400px) {
  .topbar-actions .theme-toggle { max-width: 30px; overflow: hidden; padding: 8px; }.theme-toggle .theme-toggle-icon { flex: 0 0 auto; }.theme-toggle > span:not(.theme-toggle-icon) { display: none; }
  .hero h1 { font-size: 2.25rem; }.hero-signals { display: grid; grid-template-columns: 1fr 1fr; }.hero-signals span:last-child { grid-column: span 2; }
  .status-copy strong { max-width: 78px; }.metric-card { min-height: 116px; }.metric-label { font-size: .62rem; }.metric-value { font-size: 1.05rem; }.metric-detail { display: none; }
  .donut-layout { grid-template-columns: 1fr; }.donut-visual { max-width: 145px; }.donut-legend { display: grid; grid-template-columns: 1fr 1fr; }.donut-legend > div:last-child { grid-column: span 2; }.quality-stats { margin-left: 0; }.quality-copy { max-width: calc(100% - 58px); }
  .methodology-flow { grid-template-columns: 1fr; }.methodology-card { min-height: auto; }
}
@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto; }
  *, *::before, *::after { animation-duration: .001ms !important; animation-iteration-count: 1 !important; transition-duration: .001ms !important; }
  .ambient-blob, .ambient-particle, .visual-orbit, .contactless-wave, .network-line { animation: none !important; }
  .reveal { opacity: 1; transform: none; transition: none; }
}
[data-theme="dark"] .ambient-veil { display: none; }
[data-theme="dark"] .ambient-video { opacity: .68; }
[data-theme="dark"] .ambient-blob { mix-blend-mode: screen; opacity: .28; }
[data-theme="dark"] .ambient-grid-lines { opacity: .16; }
[data-theme="dark"] .shield-alert { stroke: rgba(251, 146, 110, .55); }
[data-theme="dark"] .icon-button:hover { border-color: rgba(248, 113, 113, .4); background: rgba(248, 113, 113, .14); }
[data-theme="dark"] .status-icon-warn { color: var(--amber); background: rgba(251, 191, 36, .14); }
[data-theme="dark"] .status-icon-danger { color: var(--red); background: rgba(248, 113, 113, .14); }
[data-theme="dark"] .section-icon,
[data-theme="dark"] .empty-icon { border-color: var(--line-strong); background: linear-gradient(145deg, rgba(96, 165, 250, .15), rgba(45, 212, 191, .12)); }
[data-theme="dark"] .sample-icon { background: linear-gradient(135deg, rgba(96, 165, 250, .17), rgba(45, 212, 191, .14)); }
[data-theme="dark"] .threshold-panel { border-color: var(--line-strong); background: linear-gradient(135deg, rgba(96, 165, 250, .1), rgba(45, 212, 191, .08)); }
[data-theme="dark"] .mini-icon,
[data-theme="dark"] .metric-icon,
[data-theme="dark"] .metric-blue .metric-icon,
[data-theme="dark"] .field-icon,
[data-theme="dark"] .methodology-icon,
[data-theme="dark"] .toast-info .toast-icon { background: rgba(96, 165, 250, .15); color: #93c5fd; }
[data-theme="dark"] .analysis-loader { border-color: var(--line-strong); background: rgba(96, 165, 250, .13); }
[data-theme="dark"] .metric-amber .metric-icon,
[data-theme="dark"] .quality-orb.is-warning,
[data-theme="dark"] .zone-medium,
[data-theme="dark"] .risk-medium .risk-icon,
[data-theme="dark"] .risk-medium .risk-badge { background: rgba(251, 191, 36, .14); color: #fcd34d; }
[data-theme="dark"] .gauge-medium { stroke: rgba(251, 191, 36, .4); }
[data-theme="dark"] .metric-red .metric-icon,
[data-theme="dark"] .metric-coral .metric-icon,
[data-theme="dark"] .zone-high,
[data-theme="dark"] .zone-critical,
[data-theme="dark"] .risk-high .risk-icon,
[data-theme="dark"] .risk-critical .risk-icon,
[data-theme="dark"] .risk-high .risk-badge,
[data-theme="dark"] .risk-critical .risk-badge,
[data-theme="dark"] .toast-error .toast-icon,
[data-theme="dark"] .result-fraud .result-banner-icon { background: rgba(248, 113, 113, .14); color: #fca5a5; }
[data-theme="dark"] .metric-indigo .metric-icon { background: rgba(129, 140, 248, .15); color: #a5b4fc; }
[data-theme="dark"] .inline-alert.error { border-color: rgba(248, 113, 113, .32); background: rgba(248, 113, 113, .1); }
[data-theme="dark"] .inline-alert.info { border-color: rgba(96, 165, 250, .32); background: rgba(96, 165, 250, .1); color: #93c5fd; }
[data-theme="dark"] .dropzone:hover,
[data-theme="dark"] .dropzone.is-dragging { background: linear-gradient(145deg, rgba(96, 165, 250, .12), rgba(45, 212, 191, .1)); }
[data-theme="dark"] .dropzone.has-error { border-color: rgba(248, 113, 113, .4); background: linear-gradient(145deg, rgba(248, 113, 113, .12), rgba(248, 113, 113, .05)); }
[data-theme="dark"] .training-stage { border-color: var(--line); background: rgba(148, 163, 184, .07); color: var(--muted); }
[data-theme="dark"] .training-stage.is-active { border-color: rgba(96, 165, 250, .42); background: rgba(96, 165, 250, .12); }
[data-theme="dark"] .is-active .stage-marker { background: rgba(96, 165, 250, .24); color: #bfdbfe; }
[data-theme="dark"] .result-fraud { border-color: rgba(248, 113, 113, .34); background: linear-gradient(110deg, rgba(248, 113, 113, .14), rgba(248, 113, 113, .05)); }
[data-theme="dark"] .result-banner-score { border-top-color: rgba(248, 113, 113, .22); }
[data-theme="dark"] .security-visual { border-color: var(--line-strong); background: rgba(96, 165, 250, .05); }
[data-theme="dark"] .shield-body { fill: rgba(147, 197, 253, .16); stroke: rgba(147, 197, 253, .5); }
[data-theme="dark"] .panel-badge { border-color: var(--line); background: rgba(148, 163, 184, .1); }
[data-theme="dark"] .column-pills span { border-color: var(--line); background: rgba(148, 163, 184, .1); color: var(--ink-soft); }
[data-theme="dark"] .dropzone { border-color: rgba(96, 165, 250, .38); background: linear-gradient(145deg, rgba(96, 165, 250, .06), rgba(45, 212, 191, .05)); }
[data-theme="dark"] .model-spec-card { background: linear-gradient(150deg, rgba(96, 165, 250, .07), rgba(45, 212, 191, .05)); }
[data-theme="dark"] .model-orbit { border-color: var(--line-strong); background: rgba(19, 27, 44, .92); }
[data-theme="dark"] .state-pill { border-color: var(--line); background: rgba(19, 27, 44, .92); }
[data-theme="dark"] .state-ready { border-color: rgba(74, 222, 128, .35); }
[data-theme="dark"] .state-training { border-color: rgba(251, 191, 36, .35); }
[data-theme="dark"] .model-spec-list > div { border-color: var(--line); background: rgba(148, 163, 184, .08); }
[data-theme="dark"] .model-note { border-color: var(--line-strong); background: rgba(96, 165, 250, .07); }
[data-theme="dark"] .confusion-cell { border-color: var(--line-strong); }
[data-theme="dark"] .confusion-cell::after { background: rgba(19, 27, 44, calc(.64 - var(--cell-strength))); }
[data-theme="dark"] .confusion-cell strong { color: var(--ink); }
[data-theme="dark"] .footer { border-top-color: var(--line); background: rgba(10, 16, 30, .55); }
[data-theme="dark"] .secondary-button { border-color: var(--line-strong); background: rgba(19, 27, 44, .82); }
[data-theme="dark"] .secondary-button:hover:not(:disabled) { border-color: var(--hover-line); background: var(--surface-solid); }
[data-theme="dark"] .workflow-number { border-color: var(--line-strong); background: var(--surface-solid); box-shadow: none; }
[data-theme="dark"] .workflow-step.is-complete .workflow-number { border-color: rgba(74, 222, 128, .35); background: rgba(74, 222, 128, .14); }
[data-theme="dark"] .workflow-connector { background: var(--line-strong); }
[data-theme="dark"] .live-chip { border-color: rgba(45, 212, 191, .35); background: rgba(45, 212, 191, .12); }
[data-theme="dark"] .form-badge { border-color: rgba(45, 212, 191, .32); background: rgba(45, 212, 191, .12); }
[data-theme="dark"] .dropzone-icon { border-color: var(--line-strong); background: rgba(19, 27, 44, .92); }
[data-theme="dark"] .selected-file { border-color: var(--line-strong); background: rgba(148, 163, 184, .12); }
[data-theme="dark"] .field input,
[data-theme="dark"] .field select { border-color: var(--line-strong); background: rgba(8, 13, 24, .72); }
[data-theme="dark"] .field input:hover,
[data-theme="dark"] .field select:hover { border-color: var(--hover-line); }
[data-theme="dark"] .field input:focus,
[data-theme="dark"] .field select:focus { background: rgba(8, 13, 24, .95); }
[data-theme="dark"] .dataset-ready-icon { background: rgba(74, 222, 128, .14); }
[data-theme="dark"] .quality-panel { background: linear-gradient(110deg, rgba(45, 212, 191, .08), rgba(96, 165, 250, .05)); }
[data-theme="dark"] .quality-orb { background: rgba(148, 163, 184, .14); }
[data-theme="dark"] .status-icon-good { background: rgba(74, 222, 128, .14); }
[data-theme="dark"] .quality-orb.is-good { background: rgba(74, 222, 128, .14); }
[data-theme="dark"] .stage-marker { background: rgba(148, 163, 184, .2); }
[data-theme="dark"] .is-complete .stage-marker { background: rgba(74, 222, 128, .2); }
[data-theme="dark"] .result-banner-icon { background: rgba(74, 222, 128, .14); }
[data-theme="dark"] .risk-low .risk-icon,
[data-theme="dark"] .risk-safe .risk-icon { background: rgba(74, 222, 128, .14); }
[data-theme="dark"] .risk-low .risk-badge,
[data-theme="dark"] .risk-safe .risk-badge { background: rgba(74, 222, 128, .14); }
[data-theme="dark"] .toast { background: rgba(19, 27, 44, .95); }
[data-theme="dark"] .toast-info { border-color: rgba(96, 165, 250, .38); }
[data-theme="dark"] .methodology-card:hover { border-color: var(--hover-line); }
[data-theme="dark"] .methodology-card:hover .methodology-icon { background: rgba(45, 212, 191, .16); }
[data-theme="dark"] .progress-track,
[data-theme="dark"] .metric-progress,
[data-theme="dark"] .quality-track { background: rgba(148, 163, 184, .16); }
[data-theme="dark"] .importance-track,
[data-theme="dark"] .explanation-track { background: rgba(148, 163, 184, .16); }
[data-theme="dark"] .threshold-range { background: linear-gradient(90deg, var(--coral) 0 var(--range-progress), rgba(148, 163, 184, .22) var(--range-progress) 100%); }
[data-theme="dark"] .threshold-range::-webkit-slider-thumb,
[data-theme="dark"] .threshold-range::-moz-range-thumb { border-color: var(--surface-solid); }
[data-theme="dark"] .donut-track { stroke: rgba(148, 163, 184, .18); }
[data-theme="dark"] .rate-ring { background: conic-gradient(var(--coral) var(--rate), rgba(148, 163, 184, .18) 0); }
[data-theme="dark"] .rate-ring::before { background: var(--surface-solid); box-shadow: inset 0 0 0 1px var(--line); }
[data-theme="dark"] .bar-grid span,
[data-theme="dark"] .line-grid span { background: rgba(148, 163, 184, .14); }
[data-theme="dark"] .skip-link { background: var(--surface-solid); color: var(--ink); box-shadow: var(--shadow-sm); }
[data-theme="dark"] .status-icon-neutral { background: rgba(148, 163, 184, .14); }
[data-theme="dark"] .secure-label,
[data-theme="dark"] .threshold-chip,
[data-theme="dark"] .availability-chip { border-color: var(--line); background: rgba(148, 163, 184, .1); }
[data-theme="dark"] .availability-chip.is-ready { border-color: rgba(74, 222, 128, .34); background: rgba(74, 222, 128, .12); }
`;

export default App;







