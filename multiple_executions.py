"""Repeat the evaluation of the ten models in CISIS0756-v2.tex."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from river import anomaly, optim, preprocessing
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor
from sklearn.preprocessing import MaxAbsScaler, OrdinalEncoder
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from ocsvm import CALIBRATED_PARAMS, fit_calibrated, prepare_calibrated_split

ADDRESSES = ["IPV_SRC_ADDR", "IPV_DST_ADDR"]
BATCH_FEATURES = ["FIRST_SWITCHED", *ADDRESSES, "IN_BYTES", "OUT_BYTES", "PORT"]
ONLINE_FEATURES = [
    *ADDRESSES, "PORT", "FIRST_SWITCHED", "LAST_SWITCHED",
    "PROTOCOL", "END_TYPE", "IN_BYTES", "OUT_BYTES",
]
METRICS = ["accuracy", "precision", "recall", "fpr", "f1"]
DEFAULT_SEEDS = tuple(range(111, 121))


def load_data(path):
    raw = pd.read_csv(path)
    timestamps = pd.to_datetime(raw["FIRST_SWITCHED"])
    labels = raw["Label"]
    anomalies = timestamps[labels == 1].sort_values(kind="stable").index
    train_anomalies, test_anomalies = anomalies[:-6250], anomalies[-6250:]
    cutoff = timestamps.loc[test_anomalies[0]]
    early_benign = raw.index[(labels == 0) & (timestamps < cutoff)]
    late_benign = raw.index[(labels == 0) & (timestamps >= cutoff)]

    assert len(train_anomalies) == len(test_anomalies) == 6250
    assert (timestamps.loc[train_anomalies] < cutoff).all()

    raw["FIRST_SWITCHED"] = timestamps.dt.hour
    raw["PORT"] = np.where(raw["DIRECTION"] == 1, raw["L_DST_PORT"], raw["L_SRC_PORT"])
    batch = raw[BATCH_FEATURES].copy()
    batch[["IN_BYTES", "OUT_BYTES"]] = batch[["IN_BYTES", "OUT_BYTES"]].round(-2)
    return batch, raw[ONLINE_FEATURES], labels, early_benign, late_benign, train_anomalies, test_anomalies, timestamps


def encode_batch(train, test):
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.int64)
    train, test = train.copy(), test.copy()
    train[ADDRESSES] = encoder.fit_transform(train[ADDRESSES])
    test[ADDRESSES] = encoder.transform(test[ADDRESSES])
    return train, test


def predict_online(scaler_train, model_train, test):
    encoder = preprocessing.OrdinalEncoder()
    scaler = preprocessing.MaxAbsScaler()
    model = anomaly.QuantileFilter(
        anomaly.OneClassSVM(
            nu=0.05, intercept_lr=optim.schedulers.InverseScaling(learning_rate=0.25)
        ),
        q=0.99,
    )

    def encode(row):
        ips = {0: str(row[0]), 1: str(row[1])}
        encoder.learn_one(ips)
        return {**encoder.transform_one(ips), **dict(enumerate(row[2:], start=2))}

    for row in scaler_train.itertuples(index=False, name=None):
        scaler.learn_one(encode(row))
    for row in model_train.itertuples(index=False, name=None):
        model.learn_one(scaler.transform_one(encode(row)))

    predictions = []
    for row in test.itertuples(index=False, name=None):
        features = scaler.transform_one(encode(row))
        is_anomaly = model.classify(model.score_one(features))
        predictions.append(is_anomaly)
        if not is_anomaly:
            model.learn_one(features)
    return predictions


def collect_metrics(seed, name, actual, predicted):
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "seed": seed, "model": name, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
        "precision": tp / (tp + fp) if tp + fp else 0,
        "recall": tp / (tp + fn),
        "fpr": fp / (fp + tn),
        "f1": 2 * tp / (2 * tp + fp + fn),
    }


def sample_run_ids(seed, early_benign, late_benign, test_anomalies):
    """Draw the benign training pool and the shared, shuffled test stream."""
    rng = np.random.default_rng(seed)
    train_ids = rng.choice(early_benign, size=101000, replace=False)
    test_ids = rng.permutation(
        np.concatenate([test_anomalies, rng.choice(late_benign, size=6250, replace=False)])
    )
    return train_ids, test_ids


def run_seed(job):
    path, seed, ocsvm_batch_only = job
    batch, online, labels, early, late, train_anomalies, test_anomalies, timestamps = load_data(path)
    train_ids, test_ids = sample_run_ids(seed, early, late, test_anomalies)
    benign = train_ids[:100000]
    supervised_ids = np.concatenate([benign[:93750], train_anomalies])
    scaler_ids = train_ids[100000:]
    assert not np.intersect1d(train_ids, test_ids).size
    assert not np.intersect1d(supervised_ids, test_ids).size
    actual = labels.loc[test_ids]
    assert actual.value_counts().to_dict() == {0: 6250, 1: 6250}

    rows = []

    def record(name, predicted):
        rows.append(collect_metrics(seed, name, actual, predicted))
        print(f"{seed} {name} F1={rows[-1]['f1']:.6f}", flush=True)

    fit, calibration, evaluation = prepare_calibrated_split(
        batch.assign(Label=labels), timestamps, pd.Index(benign), pd.Index(test_ids)
    )
    ocsvm_batch, threshold, _ = fit_calibrated(CALIBRATED_PARAMS, fit, calibration)
    ocsvm_predictions = ocsvm_batch.decision_function(evaluation) < threshold
    if ocsvm_batch_only:
        record("OCSVM (batch)", ocsvm_predictions)
        return rows

    common_test = batch.loc[test_ids]
    known = set(batch.loc[benign].itertuples(index=False, name=None))
    record("Exact Match Detector", [row not in known for row in common_test.itertuples(index=False, name=None)])

    train, test = encode_batch(batch.loc[supervised_ids], common_test)
    supervised = {
        "Decision Tree Classifier": DecisionTreeClassifier(criterion="entropy", random_state=seed),
        "KNN": KNeighborsClassifier(n_neighbors=3, metric="manhattan", weights="distance"),
        "Random Forest": RandomForestClassifier(
            n_estimators=50, criterion="entropy", max_depth=10, random_state=seed
        ),
        "Extra Trees": ExtraTreesClassifier(n_estimators=200, criterion="entropy", random_state=seed),
        "Logistic Regressor": LogisticRegression(
            solver="liblinear", l1_ratio=1.0, C=0.01, tol=0.001, max_iter=1000, random_state=seed
        ),
        "LSVC": LinearSVC(C=10, tol=1e-5, max_iter=40000, random_state=seed),
    }
    for name, model in supervised.items():
        model.fit(train, labels.loc[supervised_ids])
        record(name, model.predict(test))

    benign_train, benign_test = encode_batch(batch.loc[benign], common_test)
    scale = MaxAbsScaler()
    benign_train, benign_test = scale.fit_transform(benign_train), scale.transform(benign_test)
    lof = LocalOutlierFactor(n_neighbors=2, leaf_size=2, metric="euclidean", novelty=True)
    lof.fit(benign_train)
    record("Local Outlier Factor", lof.predict(benign_test) == -1)
    record("OCSVM (batch)", ocsvm_predictions)

    record("OCSVM (online)", predict_online(online.loc[scaler_ids], online.loc[benign], online.loc[test_ids]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset/dataset_anonymized.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ocsvm-batch-only", action="store_true", help="Run only the batch OCSVM")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must not contain duplicates")

    jobs = [(args.dataset, seed, args.ocsvm_batch_only) for seed in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        rows = [row for result in executor.map(run_seed, jobs) for row in result]
    per_seed = pd.DataFrame(rows)
    models_per_seed = 1 if args.ocsvm_batch_only else 10
    assert len(per_seed) == len(args.seeds) * models_per_seed
    assert not per_seed.duplicated(["seed", "model"]).any()
    summary = per_seed.melt(
        id_vars=["seed", "model"], value_vars=METRICS, var_name="metric"
    ).groupby(["model", "metric"], sort=False)["value"].agg(
        n="count", mean="mean", sample_variance="var", sample_std="std", minimum="min", maximum="max"
    )
    args.output.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(args.output / "per_seed.csv", index=False)
    summary.to_csv(args.output / "summary.csv")


if __name__ == "__main__":
    main()
