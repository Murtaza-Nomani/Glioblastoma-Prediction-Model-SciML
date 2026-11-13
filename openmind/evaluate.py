"""Score nnU-Net's held-out validation probabilities using the PREDICT-GBM plan-volume budget."""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from prepare_dataset import PROJECT


def measure(folder, scores):
    def load(stem):
        return np.asanyarray(nib.load(folder / (stem + ".nii.gz")).dataobj)
    rec = load("recurrence_preop")
    soc = load("standard_plan").astype(bool)
    brain = load("t1c_bet_mask").astype(bool)
    if rec.shape != scores.shape or rec.shape != soc.shape or rec.shape != brain.shape:
        raise ValueError(f"Grid mismatch for {folder.name}")
    if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
        raise ValueError(f"Invalid foreground probability for {folder.name}")
    # Use the same hole-filled candidate brain mask as the project benchmark.
    from scipy.ndimage import binary_fill_holes
    indices = np.flatnonzero(binary_fill_holes(brain))
    k = int(soc.sum())
    if k > len(indices):
        raise ValueError(f"Plan exceeds candidate brain volume for {folder.name}")
    model = np.zeros(scores.shape, dtype=bool)
    if k:
        ranked = np.argsort(scores.flat[indices], kind="stable")
        model.flat[indices[ranked[-k:]]] = True
    row = {"patient": folder.name, "plan_voxels": k}
    for label, target in [("enhancing", rec == 3), ("core", np.isin(rec, [1, 3]))]:
        for method, mask in [("SOC", soc), ("OpenMind", model)]:
            row[f"{method}_{label}"] = 100 * mask[target].mean() if target.any() else 100.
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation", nargs="+", type=Path, help="Validation folders from one experiment's folds")
    args = parser.parse_args()
    rows = []
    seen = set()
    for directory in args.validation:
        paths = sorted(directory.glob("*.npz"))
        if not paths:
            raise ValueError(f"No validation probabilities in {directory}. Train with --npz.")
        for path in paths:
            if path.stem in seen:
                raise ValueError(f"Duplicate patient across validation folders: {path.stem}")
            seen.add(path.stem)
            with np.load(path) as archive:
                probs = archive["probabilities"]
                if probs.ndim != 4 or probs.shape[0] != 2:
                    raise ValueError(f"Expected two probability channels in {path}")
                # Workflow B uses SimpleITKIO and exports probabilities in native Z,Y,X order.
                row = measure(PROJECT / "data/predict_gbm" / path.stem, probs[1].transpose(2, 1, 0))
            rows.append(row)
    df = pd.DataFrame(rows).set_index("patient")
    print(f"{len(df)} unique validation patients")
    print(df.drop(columns="plan_voxels").agg(["mean", "sem"]).round(3).to_string())


if __name__ == "__main__":
    main()
