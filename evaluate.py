"""Score the saved predictions and draw the figures.

    python evaluate.py

Uses the CSVs in results/, so metrics can be checked without the images or a
GPU. The example-cells figure is only drawn if work/cells_64.npz exists.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

RESULTS, FIGURES, CELLS = Path("results"), Path("figures"), Path("work/cells_64.npz")
SEEDS = (0, 1, 2)
TARGET_SENSITIVITY = 0.98
BLUE, RED, GREY = "#2a5f9e", "#c0392b", "#8a929b"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})


def scores(df, threshold=0.5):
    pred = df["prob"] >= threshold
    tn, fp, fn, tp = confusion_matrix(df["label"], pred).ravel()
    return {"accuracy": (tp + tn) / len(df), "sensitivity": tp / (tp + fn),
            "specificity": tn / (tn + fp), "precision": tp / (tp + fp),
            "auc": roc_auc_score(df["label"], df["prob"])}


def patient_bootstrap(df, threshold, n=1000):
    """95% intervals from resampling whole patients, because cells from the same
    person are not independent."""
    rng = np.random.default_rng(0)
    groups = [g for _, g in df.groupby("patient")]
    draws = [scores(pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))]), threshold)
             for _ in range(n)]
    return pd.DataFrame(draws).quantile([0.025, 0.975])


def main():
    FIGURES.mkdir(exist_ok=True)
    runs, test_sets = [], {}
    for how in ("patient", "random"):
        for seed in SEEDS:
            df = pd.read_csv(RESULTS / f"predictions_{how}_seed{seed}.csv")
            val, test = df[df["split"] == "val"], df[df["split"] == "test"]
            # The threshold is chosen on validation data only, never on the test set.
            threshold = val.loc[val["label"] == 1, "prob"].quantile(1 - TARGET_SENSITIVITY)
            for rule, t in (("default", 0.5), ("high sensitivity", threshold)):
                runs.append({"split": how, "seed": seed, "rule": rule, "threshold": t,
                             "cells": len(test), "patients": test["patient"].nunique(), **scores(test, t)})
            test_sets[how, seed] = test, threshold
    runs = pd.DataFrame(runs)
    runs.to_csv(RESULTS / "metrics.csv", index=False, float_format="%.4f")
    summary = runs.groupby(["split", "rule"])[["accuracy", "sensitivity", "specificity", "precision", "auc"]].agg(["mean", "min", "max"])
    print(runs.round(4).to_string(index=False), "\n\n", summary.round(4).to_string(), "\n")

    test, threshold = test_sets["patient", 0]
    rows = []
    for rule, t in (("default", 0.5), ("high sensitivity", threshold)):
        ci, point = patient_bootstrap(test, t), scores(test, t)
        rows += [{"rule": rule, "metric": m, "value": v, "ci_low": ci[m].iloc[0], "ci_high": ci[m].iloc[1]}
                 for m, v in point.items()]
    intervals = pd.DataFrame(rows)
    intervals.to_csv(RESULTS / "seed0_intervals.csv", index=False, float_format="%.4f")
    print(intervals.round(4).to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    for seed in SEEDS:
        t = test_sets["patient", seed][0]
        fpr, tpr, _ = roc_curve(t["label"], t["prob"])
        axes[0].plot(fpr, tpr, color=BLUE, alpha=0.45 + 0.25 * (seed == 0),
                     label=f"Split {seed + 1}: AUC {roc_auc_score(t['label'], t['prob']):.3f}")
    axes[0].set(title="ROC on unseen patients", xlabel="False positive rate", ylabel="Sensitivity", xlim=(0, 0.3), ylim=(0.7, 1.005))
    axes[0].legend(frameon=False, loc="lower right")
    for ax, (rule, t) in zip(axes[1:], (("Threshold 0.50", 0.5), (f"Threshold {threshold:.2f}", threshold))):
        cm = confusion_matrix(test["label"], test["prob"] >= t)
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1.4)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n{cm[i, j] / cm[i].sum():.1%}", ha="center", va="center", fontsize=12)
        ax.set(title=rule, xticks=[0, 1], yticks=[0, 1], xlabel="Predicted")
        ax.set_xticklabels(["Uninfected", "Infected"])
        ax.set_yticklabels(["Uninfected", "Infected"], rotation=90, va="center")
        for s in ax.spines.values():
            s.set_visible(False)
    axes[1].set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(FIGURES / "results.png", dpi=150)

    if CELLS.exists():
        data = np.load(CELLS)
        row = {(n, l): i for i, (n, l) in enumerate(zip(data["name"], data["y"]))}
        X = data["X"]
        picks = [("Infected, correct", test[test.label == 1].nlargest(300, "prob").sample(6, random_state=1)),
                 ("Uninfected, correct", test[test.label == 0].nsmallest(300, "prob").sample(6, random_state=1)),
                 ("Infected, missed", test[test.label == 1].nsmallest(6, "prob")),
                 ("Uninfected, false alarm", test[test.label == 0].nlargest(6, "prob"))]
        fig, axes = plt.subplots(4, 6, figsize=(8.6, 6.2))
        for r, (title, part) in enumerate(picks):
            for ax, (_, cell) in zip(axes[r], part.iterrows()):
                ax.imshow(X[row[cell["cell"], cell["label"]]])
                ax.axis("off")
            axes[r, 0].text(-0.12, 0.5, title.replace(", ", ",\n"), transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=10)
        fig.tight_layout(rect=(0.09, 0, 1, 1))
        fig.savefig(FIGURES / "examples.png", dpi=150)


if __name__ == "__main__":
    main()
