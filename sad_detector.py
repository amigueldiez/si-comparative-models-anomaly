"""Evaluate River's online SAD on the Table 1 test streams."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from river import anomaly, preprocessing

from multiple_executions import (
    DEFAULT_SEEDS,
    METRICS,
    ONLINE_FEATURES,
    collect_metrics,
    load_data,
    sample_run_ids,
)
from ocsvm import DATASET, temporal_validation

THRESHOLDS = (*[step / 10 for step in range(101)], 12.0, 15.0, 20.0)


def prepare_stream(scaler_train, model_train, evaluation):
    """Use the same online feature encoding and frozen scaler as online OCSVM."""
    encoder = preprocessing.OrdinalEncoder()
    scaler = preprocessing.MaxAbsScaler()

    def encode(row):
        ips = {0: str(row[0]), 1: str(row[1])}
        encoder.learn_one(ips)
        return {**encoder.transform_one(ips), **dict(enumerate(row[2:], start=2))}

    def scaled_rows(flows):
        for row in flows.itertuples(index=False, name=None):
            features = scaler.transform_one(encode(row))
            yield tuple(features[index] for index in range(len(ONLINE_FEATURES)))

    for row in scaler_train.itertuples(index=False, name=None):
        scaler.learn_one(encode(row))

    detectors = [anomaly.StandardAbsoluteDeviation() for _ in ONLINE_FEATURES]
    for row in scaled_rows(model_train):
        learn(detectors, row)
    return detectors, list(scaled_rows(evaluation))


def learn(detectors, row):
    for detector, value in zip(detectors, row):
        detector.learn_one(None, value)


def predict(detectors, rows, threshold):
    predictions = []
    for row in rows:
        score = max(
            (
                detector.score_one(None, value)
                for detector, value in zip(detectors, row)
                if detector.variance.get() > 1e-12
            ),
            default=0.0,
        )
        flagged = score > threshold
        predictions.append(flagged)
        if not flagged:
            learn(detectors, row)
    return predictions


def evaluate_sad(flows, labels, times, benign, scaler_ids, test_ids, seed, *, validation_pool=None):
    """Tune on temporal validation, then evaluate on the supplied test stream."""
    if validation_pool is None:
        validation_pool = benign
    _, val_ids = temporal_validation(labels.to_frame(), times, validation_pool, test_ids)
    val_start = times.loc[val_ids].min()
    fit_ids = benign[times.loc[benign] < val_start]
    val_scaler_ids = scaler_ids[times.loc[scaler_ids] < val_start]
    val_ids = np.random.default_rng(seed).permutation(val_ids)
    val_model, val_rows = prepare_stream(flows.loc[val_scaler_ids], flows.loc[fit_ids], flows.loc[val_ids])
    val_labels = labels.loc[val_ids]
    candidates = [
        (threshold, collect_metrics(seed, "SAD (online)", val_labels, predict(deepcopy(val_model), val_rows, threshold)))
        for threshold in THRESHOLDS
    ]
    best_f1 = max(metrics["f1"] for _, metrics in candidates)
    tied = [(threshold, metrics) for threshold, metrics in candidates if metrics["f1"] == best_f1]
    threshold, validation = tied[(len(tied) - 1) // 2]

    test_model, test_rows = prepare_stream(flows.loc[scaler_ids], flows.loc[benign], flows.loc[test_ids])
    predictions = predict(test_model, test_rows, threshold)
    test = collect_metrics(seed, "SAD (online)", labels.loc[test_ids], predictions)
    print(f"{seed} threshold={threshold:.1f} validation F1={best_f1:.6f} test F1={test['f1']:.6f}", flush=True)
    return {**test, "threshold": threshold, **{f"validation_{key}": validation[key] for key in METRICS}}


def run_seed(job):
    path, seed = job
    _, flows, labels, early, late, _, test_anomalies, times = load_data(path)
    train_ids, test_ids = sample_run_ids(seed, early, late, test_anomalies)
    benign = pd.Index(train_ids[:100_000])
    scaler_ids = pd.Index(train_ids[100_000:])
    return evaluate_sad(flows, labels, times, benign, scaler_ids, test_ids, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must not contain duplicates")

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        per_seed = pd.DataFrame(executor.map(run_seed, [(args.dataset, seed) for seed in args.seeds]))
    summary = per_seed.melt(
        id_vars=["model"], value_vars=METRICS, var_name="metric"
    ).groupby(["model", "metric"], sort=False)["value"].agg(
        n="count", mean="mean", sample_variance="var", sample_std="std", minimum="min", maximum="max"
    )
    args.output.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(args.output / "per_seed.csv", index=False)
    summary.to_csv(args.output / "summary.csv")


if __name__ == "__main__":
    main()
