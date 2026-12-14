"""Plot online OCSVM cumulative test accuracy over the ten Table 1 runs."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from multiple_executions import DEFAULT_SEEDS, load_data, predict_online, sample_run_ids
from ocsvm import DATASET


def cumulative_accuracy(actual, predicted):
    """Return the fraction of correct predictions in each successive prefix."""
    correct = np.asarray(actual) == np.asarray(predicted)
    return np.cumsum(correct) / np.arange(1, correct.size + 1)


def save_figure(curves, output):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    flow_counts = np.arange(1, curves.shape[1] + 1)
    mean = curves.mean(axis=0) * 100
    sd = curves.std(axis=0, ddof=1) * 100
    color = "#006da8"
    with plt.rc_context({"font.family": "serif", "font.size": 11}):
        fig, ax = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
        ax.set_title("Online OCSVM", fontweight="bold")
        ax.plot(flow_counts, mean, color=color, linewidth=1.8, label=f"Mean over {len(curves)} runs")
        ax.fill_between(flow_counts, mean - sd, mean + sd, color=color, alpha=0.20, label="±1 sample SD")
        ax.set(
            xlabel="Test flows processed",
            ylabel="Cumulative accuracy (%)",
            xlim=(1, flow_counts[-1]),
            ylim=(max(0, (mean - sd).min() - 0.5), 100),
        )
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d5dde2", linewidth=0.8)
        ax.legend(loc="lower right", frameon=False)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=300)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument(
        "--output", type=Path, default=Path("results/ocsvm_online_accuracy.png"),
        help="Output path; the extension selects the image format.",
    )
    args = parser.parse_args()

    _, online, labels, early, late, _, test_anomalies, _ = load_data(args.dataset)
    curves = []
    for seed in DEFAULT_SEEDS:
        train_ids, test_ids = sample_run_ids(seed, early, late, test_anomalies)
        predictions = predict_online(
            online.loc[train_ids[100000:]], online.loc[train_ids[:100000]], online.loc[test_ids]
        )
        curve = cumulative_accuracy(labels.loc[test_ids], predictions)
        curves.append(curve)
        print(f"Seed {seed}: {len(curve):,} test flows, final accuracy {curve[-1]:.6%}", flush=True)

    save_figure(np.stack(curves), args.output)
    final = np.array([curve[-1] for curve in curves])
    print(f"Final accuracy: {final.mean():.4%} ± {final.std(ddof=1):.4%} (sample SD)")
    print(f"Figure: {args.output}")


if __name__ == "__main__":
    main()
