"""Calibrate and evaluate the batch One-Class SVM on the notebook split."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import MaxAbsScaler, OrdinalEncoder
from sklearn.svm import OneClassSVM

DATASET = Path(__file__).resolve().parent / "dataset" / "dataset_anonymized.csv"
SEED = 111
TRAIN_SIZE = 100_000
CALIBRATION_SIZE = 10_000
CALIBRATION_FPR = 0.05
TEST_PER_CLASS = 6_250
VALIDATION_PER_CLASS = 2_000
ADDRESSES = ["IPV_SRC_ADDR", "IPV_DST_ADDR"]
FEATURES = ["FIRST_SWITCHED", *ADDRESSES, "IN_BYTES", "OUT_BYTES", "PORT"]
BASELINE = dict(kernel="rbf", gamma="scale", nu=0.005, degree=2, coef0=0.0, tol=1e-4)
CALIBRATED_PARAMS = {**BASELINE, "gamma": 0.0001, "nu": 0.01}
SEARCH_GRID = {
    "kernel": ["rbf"],
    "gamma": ["scale", "auto", 0.0001, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0],
    "nu": [0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.15],
    "degree": [2, 3],
    "coef0": [0.0, 0.1],
    "tol": [1e-4, 1e-3, 1e-2],
}


def load_notebook_split(path):
    """Reproduce the batch OCSVM rows and feature preparation in the notebook."""
    data = pd.read_csv(path)
    timestamps = pd.to_datetime(data["FIRST_SWITCHED"])
    benign = data["Label"] == 0
    test_anomalies = (
        timestamps[data["Label"] == 1]
        .sort_values(kind="stable")
        .index[-TEST_PER_CLASS:]
    )
    if len(test_anomalies) != TEST_PER_CLASS:
        raise ValueError(f"Expected at least {TEST_PER_CLASS} anomalous flows")

    cutoff = timestamps.loc[test_anomalies[0]]
    early_benign = data.loc[benign & (timestamps < cutoff)]
    if len(early_benign) < TRAIN_SIZE:
        raise ValueError(
            f"Expected at least {TRAIN_SIZE} benign flows before the test cutoff"
        )
    train_ids = early_benign.sample(frac=1, random_state=SEED).index[:TRAIN_SIZE]
    late_benign = timestamps[benign & (timestamps >= cutoff)]
    test_benign = late_benign.sample(n=TEST_PER_CLASS, random_state=SEED).index
    test_ids = (
        timestamps.loc[test_anomalies.append(test_benign)]
        .sort_values(kind="stable")
        .index
    )

    data["FIRST_SWITCHED"] = timestamps.dt.hour
    data["PORT"] = np.where(
        data["DIRECTION"] == 0, data["L_SRC_PORT"], data["L_DST_PORT"]
    )
    byte_columns = ["IN_BYTES", "OUT_BYTES"]
    data[byte_columns] = data[byte_columns].round(-2)
    return data[FEATURES + ["Label"]], timestamps, train_ids, test_ids


def temporal_validation(data, timestamps, train_ids, test_ids):
    """Hold out the latest pre-test anomalies and equally many benign flows."""
    test_start = timestamps.loc[test_ids].min()
    earlier_anomalies = timestamps[(data["Label"] == 1) & (timestamps < test_start)]
    if len(earlier_anomalies) < VALIDATION_PER_CLASS:
        raise ValueError(
            f"Expected {VALIDATION_PER_CLASS} anomalies before the common test"
        )
    val_anomalies = earlier_anomalies.sort_values(kind="stable").index[
        -VALIDATION_PER_CLASS:
    ]
    val_start = timestamps.loc[val_anomalies[0]]

    train_times = timestamps.loc[train_ids]
    fit_ids = train_times[train_times < val_start].index
    val_benign = (
        train_times[train_times >= val_start]
        .sample(n=VALIDATION_PER_CLASS, random_state=SEED)
        .index
    )
    val_ids = (
        timestamps.loc[val_anomalies.append(val_benign)]
        .sort_values(kind="stable")
        .index
    )
    return fit_ids, val_ids


def scale_features(data, train_ids, eval_ids):
    train, evaluation = data.loc[train_ids, FEATURES], data.loc[eval_ids, FEATURES]
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.int64
    )
    train[ADDRESSES] = encoder.fit_transform(train[ADDRESSES])
    evaluation[ADDRESSES] = encoder.transform(evaluation[ADDRESSES])
    scaler = MaxAbsScaler()
    return scaler.fit_transform(train), scaler.transform(evaluation)


def prepare_calibrated_split(data, timestamps, train_ids, eval_ids):
    """Reserve the latest benign training rows and scale using only the fit rows."""
    if len(train_ids) <= CALIBRATION_SIZE or not data.loc[train_ids, "Label"].eq(0).all():
        raise ValueError(f"Expected more than {CALIBRATION_SIZE:,} benign training flows")
    if train_ids.isin(eval_ids).any():
        raise ValueError("Training and evaluation flows must be disjoint")
    ordered = timestamps.loc[train_ids].sort_values(kind="stable").index
    calibration_ids = ordered[-CALIBRATION_SIZE:]
    fit_ids = train_ids[~train_ids.isin(calibration_ids)]
    train, scaled = scale_features(data, fit_ids, calibration_ids.append(eval_ids))
    return train, scaled[:CALIBRATION_SIZE], scaled[CALIBRATION_SIZE:]


def fit_calibrated(params, train, calibration):
    """Fit on benign training flows, then estimate the cutoff on benign holdout scores."""
    detector = OneClassSVM(**params).fit(train)
    scores = detector.decision_function(calibration)
    threshold = np.quantile(scores, CALIBRATION_FPR, method="inverted_cdf")
    return detector, threshold, np.mean(scores < threshold)


def classification_metrics(labels, predicted):
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "fpr": fp / (fp + tn),
        "f1": 2 * tp / (2 * tp + fp + fn),
    }


def report(title, metrics):
    scores = "  ".join(f"{name}={value:.6f}" for name, value in metrics.items())
    print(f"{title}: {scores}", flush=True)


def select_params(data, timestamps, train_ids, test_ids, workers):
    fit_ids, val_ids = temporal_validation(data, timestamps, train_ids, test_ids)
    fit, calibration, validation = prepare_calibrated_split(
        data, timestamps, fit_ids, val_ids
    )
    val_labels = data.loc[val_ids, "Label"].to_numpy()
    candidates = [{**BASELINE, **params} for params in ParameterGrid(SEARCH_GRID)]
    print(
        f"Validation: {len(fit):,} benign fit flows, {len(calibration):,} calibration flows, "
        f"{len(val_ids):,} labeled validation flows; {len(candidates)} candidates.",
        flush=True,
    )

    def score(params):
        detector, threshold, _ = fit_calibrated(params, fit, calibration)
        metrics = classification_metrics(val_labels, detector.decision_function(validation) < threshold)
        report(f"Validation {params}", metrics)
        return params, metrics

    with ThreadPoolExecutor(max_workers=workers) as executor:
        best_params, best_metrics = max(
            executor.map(score, candidates),
            key=lambda result: (result[1]["f1"], -result[1]["fpr"]),
        )

    print(f"Best parameters: {best_params}", flush=True)
    report("Selected validation metrics", best_metrics)
    return best_params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--tune", action="store_true", help="Search the grid on temporal validation")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent fits for --tune (default: 4)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    data, timestamps, train_ids, test_ids = load_notebook_split(args.dataset)
    params = (
        select_params(data, timestamps, train_ids, test_ids, args.workers)
        if args.tune
        else CALIBRATED_PARAMS
    )
    train, calibration, test = prepare_calibrated_split(data, timestamps, train_ids, test_ids)
    test_labels = data.loc[test_ids, "Label"].to_numpy()
    print(
        f"Notebook split: {len(train):,} benign fit flows, "
        f"{len(calibration):,} benign calibration flows, {len(test):,} test flows.",
        flush=True,
    )
    print(f"Model parameters: {params}", flush=True)
    detector, threshold, calibration_fpr = fit_calibrated(params, train, calibration)
    print(f"Calibrated threshold: {threshold:.8f}; calibration FPR: {calibration_fpr:.2%}", flush=True)
    predicted = detector.decision_function(test) < threshold
    report("Calibrated model on common test", classification_metrics(test_labels, predicted))


if __name__ == "__main__":
    main()
