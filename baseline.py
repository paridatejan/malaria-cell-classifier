"""Simple baseline: logistic regression on tiny 16x16 images, same patient splits."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train import split_indices

data = np.load(Path("work/cells_64.npz"))
y, patients = data["y"], data["group"]
small = data["X"].reshape(len(y), 16, 4, 16, 4, 3).mean((2, 4)).reshape(len(y), -1).astype("float32")

rows = []
for seed in (0, 1, 2):
    train, _, test = split_indices(y, patients, "patient", seed)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=300))
    prob = model.fit(small[train], y[train]).predict_proba(small[test])[:, 1]
    rows.append({"seed": seed, "accuracy": ((prob >= 0.5) == y[test]).mean(), "auc": roc_auc_score(y[test], prob)})
out = pd.DataFrame(rows)
out.to_csv("results/baseline.csv", index=False, float_format="%.4f")
print(out.round(4).to_string(index=False), "\nmean", out[["accuracy", "auc"]].mean().round(4).to_dict())
