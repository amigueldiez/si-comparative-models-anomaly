"""Measure the Table 1 OCSVM pipelines in isolated Linux processes."""

import argparse
import gc
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import pandas as pd
from river import anomaly, optim, preprocessing
from sklearn.preprocessing import MaxAbsScaler, OrdinalEncoder
from threadpoolctl import threadpool_limits

from multiple_executions import DEFAULT_SEEDS, collect_metrics, load_data, sample_run_ids
from ocsvm import ADDRESSES, CALIBRATED_PARAMS, CALIBRATION_SIZE, DATASET, fit_calibrated

MODELS = ("OCSVM (batch)", "OCSVM (online)")


def memory_mib():
    fields = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        name, _, value = line.partition(":")
        if name in {"VmRSS", "VmHWM"}:
            fields[name] = int(value.split()[0]) / 1024
    return fields["VmRSS"], fields["VmHWM"]


def measure(operation):
    gc.collect()
    Path("/proc/self/clear_refs").write_text("5\n")
    start_rss, _ = memory_mib()
    start_wall, start_cpu = perf_counter(), process_time()
    result = operation()
    cpu, wall = process_time() - start_cpu, perf_counter() - start_wall
    _, peak_rss = memory_mib()
    return result, {
        "wall_s": wall, "cpu_s": cpu, "start_rss_mib": start_rss,
        "peak_rss_mib": peak_rss, "peak_increase_mib": max(0, peak_rss - start_rss),
    }


def train_batch(data, times, train_ids):
    calibration_ids = times.loc[train_ids].sort_values(kind="stable").index[-CALIBRATION_SIZE:]
    fit_ids = train_ids[~train_ids.isin(calibration_ids)]
    fit = data.loc[fit_ids]
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.int64)
    fit[ADDRESSES] = encoder.fit_transform(fit[ADDRESSES])
    scaler = MaxAbsScaler()
    scaled_fit = scaler.fit_transform(fit)
    calibration = transform_batch(data.loc[calibration_ids], encoder, scaler)
    model, threshold, _ = fit_calibrated(CALIBRATED_PARAMS, scaled_fit, calibration)
    return model, threshold, encoder, scaler


def transform_batch(rows, encoder, scaler):
    rows[ADDRESSES] = encoder.transform(rows[ADDRESSES])
    return scaler.transform(rows)


def test_batch(data, test_ids, state):
    model, threshold, encoder, scaler = state
    scaled = transform_batch(data.loc[test_ids], encoder, scaler)
    return model.decision_function(scaled) < threshold


def encode_online(row, encoder):
    ips = {0: str(row[0]), 1: str(row[1])}
    encoder.learn_one(ips)
    return {**encoder.transform_one(ips), **dict(enumerate(row[2:], start=2))}


def train_online(data, scaler_ids, train_ids):
    encoder = preprocessing.OrdinalEncoder()
    scaler = preprocessing.MaxAbsScaler()
    model = anomaly.QuantileFilter(
        anomaly.OneClassSVM(
            nu=0.05, intercept_lr=optim.schedulers.InverseScaling(learning_rate=0.25)
        ),
        q=0.99,
    )
    for row in data.loc[scaler_ids].itertuples(index=False, name=None):
        scaler.learn_one(encode_online(row, encoder))
    for row in data.loc[train_ids].itertuples(index=False, name=None):
        model.learn_one(scaler.transform_one(encode_online(row, encoder)))
    return model, encoder, scaler


def test_online(data, test_ids, state):
    model, encoder, scaler = state
    predictions = []
    for row in data.loc[test_ids].itertuples(index=False, name=None):
        features = scaler.transform_one(encode_online(row, encoder))
        flagged = model.classify(model.score_one(features))
        predictions.append(flagged)
        if not flagged:
            model.learn_one(features)
    return predictions


def run_worker(dataset, seed, name):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    batch, online, labels, early, late, _, anomalies, times = load_data(dataset)
    train_ids, test_ids = sample_run_ids(seed, early, late, anomalies)
    benign = pd.Index(train_ids[:100_000])
    if name == MODELS[0]:
        train = lambda: train_batch(batch, times, benign)
        evaluate = lambda state: test_batch(batch, test_ids, state)
    else:
        train = lambda: train_online(online, train_ids[100_000:], benign)
        evaluate = lambda state: test_online(online, test_ids, state)
    with threadpool_limits(limits=1):
        state, training = measure(train)
        predictions, testing = measure(lambda: evaluate(state))
    testing["flows_per_s"] = len(test_ids) / testing["wall_s"]
    row = {
        key: value.item() if isinstance(value, np.generic) else value
        for key, value in collect_metrics(seed, name, labels.loc[test_ids], predictions).items()
    }
    for phase, metrics in (("train", training), ("test", testing)):
        row.update({f"{phase}_{key}": val for key, val in metrics.items()})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--worker", choices=MODELS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(run_worker(args.dataset, args.seeds[0], args.worker)))
        return
    if args.output is None:
        parser.error("--output is required")

    rows = []
    for index, seed in enumerate(args.seeds):
        # Alternate order, and avoid concurrent fits competing for resources.
        models = MODELS if index % 2 == 0 else MODELS[::-1]
        for name in models:
            command = [
                sys.executable, "-B", __file__, "--dataset", str(args.dataset),
                "--seeds", str(seed), "--worker", name,
            ]
            row = json.loads(subprocess.check_output(command, text=True))
            rows.append(row)
            print(f"{seed} {name}: train {row['train_wall_s']:.3f}s; test {row['test_wall_s']:.3f}s", flush=True)

    per_seed = pd.DataFrame(rows)
    columns = [name for name in per_seed if name.startswith(("train_", "test_"))]
    summary = per_seed.melt(
        id_vars="model", value_vars=columns, var_name="metric"
    ).groupby(["model", "metric"], sort=False)["value"].agg(
        count="count", mean="mean", std="std", median="median", minimum="min", maximum="max"
    )
    args.output.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(args.output / "per_seed.csv", index=False)
    summary.to_csv(args.output / "summary.csv")


if __name__ == "__main__":
    main()
