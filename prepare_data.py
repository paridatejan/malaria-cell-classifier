"""Resize the cell images once and save them, with a patient ID for each cell.

    python prepare_data.py --images path/to/cell_images

The folder must contain Parasitized/ and Uninfected/.
"""
import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 64


def load(path):
    image = Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(image, np.uint8)


def patient_id(path):
    # C118P79ThinF_IMG_... and C1_thinF_IMG_... both start with the patient code.
    return re.match(r"C\d+", path.name, re.IGNORECASE).group().upper()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("work/cells_64.npz"))
    args = parser.parse_args()

    paths, labels = [], []
    for label, folder in enumerate(["Uninfected", "Parasitized"]):
        found = sorted((args.images / folder).glob("*.png"))
        assert found, f"no images in {args.images / folder}"
        paths += found
        labels += [label] * len(found)

    with ProcessPoolExecutor() as pool:
        cells = np.stack(list(pool.map(load, paths, chunksize=200)))
    patients = np.array([patient_id(p) for p in paths])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=cells, y=np.array(labels, np.uint8),
                        group=patients, name=np.array([p.name for p in paths]))
    print(f"{len(paths):,} cells from {len(set(patients))} patients saved to {args.out}")


if __name__ == "__main__":
    main()
