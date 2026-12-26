"""Train one CNN and save its test-set predictions.

    python train.py --split patient --seed 0
    python train.py --split random  --seed 0

--split patient keeps every patient's cells in a single split. --split random
ignores patients, so the same person can appear in both training and test.
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import layers

RESULTS = Path("results")


def split_indices(y, patients, how, seed):
    """Return train, validation and test row numbers (about 70/15/15)."""
    rng = np.random.default_rng(seed)
    if how == "random":
        order = rng.permutation(len(y))
        a, b = int(0.70 * len(y)), int(0.85 * len(y))
        return order[:a], order[a:b], order[b:]

    infected = set(patients[y == 1])
    parts = [[], [], []]
    # Split infected and healthy patients separately so each part has both.
    for ids in (sorted(infected), sorted(set(patients) - infected)):
        ids = rng.permutation(ids)
        a, b = round(0.70 * len(ids)), round(0.85 * len(ids))
        for part, chosen in zip(parts, (ids[:a], ids[a:b], ids[b:])):
            part.extend(chosen)
    assert not (set(parts[0]) & set(parts[1]) or set(parts[0]) & set(parts[2]) or set(parts[1]) & set(parts[2]))
    return tuple(np.flatnonzero(np.isin(patients, p)) for p in parts)


def build_model():
    model = keras.Sequential([
        keras.Input((64, 64, 3)),
        layers.Rescaling(1 / 255),
    ])
    for filters in (16, 32, 64, 96):
        model.add(layers.Conv2D(filters, 3, padding="same", use_bias=False))
        model.add(layers.BatchNormalization())
        model.add(layers.ReLU())
        model.add(layers.MaxPooling2D())
    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dropout(0.3))
    model.add(layers.Dense(1, activation="sigmoid"))
    model.compile(optimizer=keras.optimizers.Adam(2e-3), loss="binary_crossentropy",
                  metrics=["accuracy", keras.metrics.AUC(name="auc")])
    return model


def augment(x, y):
    # A cell has no "right way up", so flips and quarter turns are safe.
    x = tf.image.random_flip_left_right(tf.image.random_flip_up_down(x))
    x = tf.image.rot90(x, tf.random.uniform([], 0, 4, tf.int32))
    x = tf.image.random_brightness(tf.cast(x, tf.float32), 20.0)
    return tf.clip_by_value(x, 0, 255), y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("work/cells_64.npz"))
    parser.add_argument("--split", choices=["patient", "random"], default="patient")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    keras.utils.set_random_seed(args.seed)

    data = np.load(args.data)
    X, y, patients, names = data["X"], data["y"], data["group"], data["name"]
    train, val, test = split_indices(y, patients, args.split, args.seed)

    ds = (tf.data.Dataset.from_tensor_slices((X[train], y[train].astype("float32")))
          .shuffle(len(train), seed=args.seed).map(augment, tf.data.AUTOTUNE)
          .batch(64).prefetch(tf.data.AUTOTUNE))
    model = build_model()
    history = model.fit(
        ds, validation_data=(X[val], y[val]), epochs=args.epochs, verbose=2,
        callbacks=[keras.callbacks.EarlyStopping("val_loss", patience=5, restore_best_weights=True),
                   keras.callbacks.ReduceLROnPlateau("val_loss", patience=2, factor=0.3)])

    tag = f"{args.split}_seed{args.seed}"
    rows = []
    for name, idx in (("val", val), ("test", test)):
        rows.append(pd.DataFrame({"split": name, "cell": names[idx], "patient": patients[idx],
                                  "label": y[idx], "prob": model.predict(X[idx], batch_size=256, verbose=0).ravel()}))
    RESULTS.mkdir(exist_ok=True)
    pd.concat(rows).to_csv(RESULTS / f"predictions_{tag}.csv", index=False, float_format="%.5f")
    pd.DataFrame(history.history).to_csv(RESULTS / f"history_{tag}.csv", index_label="epoch", float_format="%.5f")
    model.save(Path("work") / f"model_{tag}.keras")
    out = rows[1]
    print(f"{tag}: params {model.count_params():,}, test cells {len(test):,}, patients {len(set(patients[test]))}, "
          f"accuracy {((out.prob >= 0.5) == out.label).mean():.4f}")


if __name__ == "__main__":
    main()
