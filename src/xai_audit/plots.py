"""Chart generation. One consistent palette across the project."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from .data import PRETTY_NAMES

NAVY = "#1B3A5C"
TEAL = "#1F8A8C"
AMBER = "#E8A33D"
CORAL = "#D95D4E"
GREY = "#6B7280"
LIGHT = "#EAF0F5"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": NAVY,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "text.color": NAVY,
        "font.family": "DejaVu Sans",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    }
)


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_permutation_importance(importance: pd.DataFrame, path, top_n: int = 12):
    data = importance.head(top_n).iloc[::-1]
    labels = [PRETTY_NAMES.get(f, f) for f in data["feature"]]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.barh(labels, data["importance_mean"], xerr=data["importance_std"],
            color=TEAL, edgecolor=NAVY, error_kw={"ecolor": GREY, "capsize": 3})
    ax.set_xlabel("Drop in ROC AUC when the feature is shuffled (mean, 10 repeats)")
    ax.set_title("Global explanation: grouped permutation importance (test set)")
    ax.grid(axis="x", color=LIGHT)
    ax.set_axisbelow(True)
    return _save(fig, path)


def plot_partial_dependence(pdp_results: dict, path):
    fig, axes = plt.subplots(1, len(pdp_results), figsize=(4.2 * len(pdp_results), 4.2),
                             sharey=True)
    if len(pdp_results) == 1:
        axes = [axes]
    for ax, (feature, (grid, averages)) in zip(axes, pdp_results.items()):
        ax.plot(grid, averages, color=NAVY, linewidth=2.4)
        ax.fill_between(grid, averages, alpha=0.15, color=TEAL)
        ax.set_xlabel(PRETTY_NAMES.get(feature, feature))
        ax.grid(color=LIGHT)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Average predicted probability of bad credit")
    fig.suptitle("Partial dependence: how average risk moves with one feature",
                 fontsize=12, fontweight="bold", color=NAVY)
    return _save(fig, path)


def plot_local_explanation(explanation: dict, case_label: str, path):
    items = explanation["contributions"][::-1]
    labels = [f"{PRETTY_NAMES.get(i['feature'], i['feature'])}\n({i['case_value']})" for i in items]
    values = [i["contribution"] for i in items]
    colours = [CORAL if v > 0 else TEAL for v in values]
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.barh(labels, values, color=colours, edgecolor=NAVY)
    ax.axvline(0, color=GREY, linewidth=1)
    ax.set_xlabel("Local surrogate contribution (probability points, approximate)")
    ax.set_title(
        f"Local explanation: {case_label}\n"
        f"Predicted probability of bad credit: {explanation['case_probability_bad']:.2f}"
    )
    ax.grid(axis="x", color=LIGHT)
    ax.set_axisbelow(True)
    return _save(fig, path)


def plot_fairness(table: pd.DataFrame, group_title: str, path):
    metrics = ["approval_rate", "true_positive_rate_bad", "false_positive_rate_bad"]
    labels = ["Approval rate", "Bad cases caught (TPR)", "Good cases rejected (FPR)"]
    x = np.arange(len(table))
    width = 0.26
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for i, (metric, label) in enumerate(zip(metrics, labels)):
        ax.bar(x + (i - 1) * width, table[metric], width=width, label=label,
               color=[TEAL, NAVY, AMBER][i], edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{g}\n(n={n})" for g, n in zip(table["group"], table["n"])])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Rate")
    ax.set_title(f"Fairness slices by {group_title} (test set, threshold 0.50)")
    ax.legend(frameon=False)
    ax.grid(axis="y", color=LIGHT)
    ax.set_axisbelow(True)
    return _save(fig, path)


def plot_stability(stability: dict, path):
    freq = stability["top5_frequency"]
    items = sorted(freq.items(), key=lambda kv: kv[1])[::-1][:10]
    labels = [PRETTY_NAMES.get(f, f) for f, _ in items][::-1]
    values = [v for _, v in items][::-1]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.barh(labels, values, color=AMBER, edgecolor=NAVY)
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"Share of {stability['n_bootstraps']} bootstrap samples in the top five")
    ax.set_title("Explanation stability: top-five frequency under bootstrapping")
    ax.grid(axis="x", color=LIGHT)
    ax.set_axisbelow(True)
    return _save(fig, path)


def plot_roc_and_calibration(y_true, proba, path, n_bins: int = 8):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4))
    fpr, tpr, _ = roc_curve(y_true, proba)
    axes[0].plot(fpr, tpr, color=NAVY, linewidth=2.4,
                 label=f"ROC AUC = {roc_auc_score(y_true, proba):.3f}")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color=GREY)
    axes[0].set_title("ROC curve (test set)")
    axes[0].grid(color=LIGHT)

    bins = pd.qcut(pd.Series(proba), q=n_bins, duplicates="drop")
    frame = pd.DataFrame({"bin": bins, "y": np.asarray(y_true), "p": np.asarray(proba)})
    grouped = frame.groupby("bin", observed=True).agg(
        mean_p=("p", "mean"), actual=("y", "mean"), n=("y", "size")
    )
    axes[1].plot(grouped["mean_p"], grouped["actual"], marker="o", color=TEAL, linewidth=2.4)
    axes[1].plot([0, 1], [0, 1], linestyle="--", color=GREY)
    axes[1].set_xlabel("Mean predicted probability of bad credit")
    axes[1].set_ylabel("Actual share of bad credit")
    axes[1].set_title("Calibration by predicted-risk bin (test set)")
    axes[1].grid(color=LIGHT)
    return _save(fig, path)
