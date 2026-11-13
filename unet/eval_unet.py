"""Evaluate U-Net predictions on the PREDICT-GBM dataset with PredictGBM's evaluate_tumor_model.

Variants (all scored against the same 15 mm SOC plan, iso-volumetric top-k plans inside the brain mask):
  released_raw    released unet_pred.nii.gz passed to PredictGBM as-is (logits get clipped to [0, 1])
  released        released unet_pred.nii.gz + paper post-processing (0.8 core-distance fade + 0.2 sigmoid)
  released_plan   the released unet_plan.nii.gz itself (coverage computed directly)
  ours_oof        our native out-of-fold ensemble (3 members of the held-out fold) + post-processing
  ours_all15      our native 15-member ensemble (= the dockerized/deployed model) + post-processing

Recurrence definitions: 'enh' = label 3 (Table 2a), 'core' = labels 1+3 (Table 2b).

Usage:
  python eval_unet.py --data-dir ../data/predict_gbm --unet-dir ../data/unet_outputs --out ../results/unet_eval.csv
"""

import argparse
import tempfile
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from loguru import logger

from predict_gbm.evaluation import evaluate_tumor_model
from unet_infer import ensemble_from_raw, load_raw_models, plan_score

logger.remove()

N_FOLDS, N_ENS = 5, 3


def dataset_of(pid: str) -> str:
    if pid.startswith("tum_gbm"):
        return "TUM-GBM"
    if pid.startswith("RHUH"):
        return "RHUH"
    if pid.startswith("Patient-"):
        return "LUMIERE"
    return "OTHER"


def load(p: Path) -> np.ndarray:
    return np.asarray(nib.load(str(p)).dataobj, dtype=np.float64)


def coverage(plan: np.ndarray, rec: np.ndarray, labels) -> float:
    r = np.isin(rec, labels)
    if r.sum() == 0:
        return 1.0
    return float((plan.astype(bool) & r).sum() / r.sum())


def eval_one(args):
    pdir, unet_dir = args
    pid = pdir.name
    tumorseg = pdir / "tumor_seg.nii.gz"
    recfile = pdir / "recurrence_preop.nii.gz"
    bmfile = pdir / "t1c_bet_mask.nii.gz"
    affine = nib.load(str(bmfile)).affine
    seg, bm, rec = load(tumorseg), load(bmfile), np.rint(load(recfile))

    row = dict(
        patient_id=pid,
        dataset=dataset_of(pid),
        has_adc=any(
            (pdir / n).is_file() for n in ("adc.nii.gz", "adc_bet_normalized.nii.gz")
        ),
    )

    preds = {}
    released = pdir / "unet_pred.nii.gz"
    if released.is_file():
        rel = load(released)
        preds["released_raw"] = rel
        preds["released"] = plan_score(rel, seg, bm)

    raw_npz = unet_dir / pid / "raw_models.npz" if unet_dir else None
    if raw_npz is not None and raw_npz.is_file():
        z = load_raw_models(raw_npz)
        fold_preds = [
            ensemble_from_raw(z, [e * N_FOLDS + f for e in range(N_ENS)], bm)
            for f in range(N_FOLDS)
        ]
        all15 = ensemble_from_raw(z, range(N_FOLDS * N_ENS), bm)
        preds["ours_all15"] = plan_score(all15, seg, bm)
        if released.is_file():
            m = bm > 0
            corrs = [np.corrcoef(fp[m], rel[m])[0, 1] for fp in fold_preds]
            order = np.argsort(corrs)[::-1]
            fold = int(order[0])
            row.update(
                test_fold=fold + 1,
                fold_corr=corrs[fold],
                fold_corr_2nd=corrs[order[1]],
                oof_maxabs_vs_released=float(np.abs(fold_preds[fold] - rel)[m].max()),
            )
            preds["ours_oof"] = plan_score(fold_preds[fold], seg, bm)

    with tempfile.TemporaryDirectory() as td:
        std_plan = None
        for name, arr in preds.items():
            f = Path(td) / f"{name}.nii.gz"
            img = nib.Nifti1Image(arr.astype(np.float32), affine)
            img.set_data_dtype(np.float32)
            nib.save(img, str(f))
            res, std_nii, model_nii = evaluate_tumor_model(
                tumorseg_file=tumorseg,
                recurrence_file=recfile,
                pred_file=f,
                brain_mask_file=bmfile,
                ctv_margin=15,
            )
            std_plan = np.asarray(std_nii.dataobj)
            plan = np.asarray(model_nii.dataobj)
            row[f"{name}_enh"] = coverage(plan, rec, [3])
            row[f"{name}_core"] = coverage(plan, rec, [1, 3])
            assert abs(res["recurrence_coverage_model"] - row[f"{name}_enh"]) < 1e-9
            row["plan_volume"] = int(plan.sum())
        if std_plan is not None:
            row["soc_enh"] = coverage(std_plan, rec, [3])
            row["soc_core"] = coverage(std_plan, rec, [1, 3])
            row["soc_volume"] = int(std_plan.sum())

    relplan = pdir / "unet_plan.nii.gz"
    if relplan.is_file():
        rp = load(relplan) > 0
        row["released_plan_enh"] = coverage(rp, rec, [3])
        row["released_plan_core"] = coverage(rp, rec, [1, 3])
    return row


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in df.columns if c.endswith("_enh") or c.endswith("_core")]
    groups = {
        "RHUH": df[df.dataset == "RHUH"],
        "TUM-GBM": df[df.dataset == "TUM-GBM"],
        "LUMIERE": df[df.dataset == "LUMIERE"],
        "DIFFUSION": df[df.has_adc & (df.dataset != "RHUH")],
        "PREDICT-GBM": df,
    }
    out = {}
    for g, d in groups.items():
        out[g] = {
            c: f"{100 * d[c].mean():.2f} ± {100 * d[c].std(ddof=1) / np.sqrt(d[c].count()):.2f}"
            for c in cols
        }
        out[g]["N"] = len(d)
    return pd.DataFrame(out).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--unet-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    patients = sorted(
        p
        for p in args.data_dir.iterdir()
        if p.is_dir() and (p / "recurrence_preop.nii.gz").is_file()
    )
    print(f"Evaluating {len(patients)} patients", flush=True)
    with Pool(args.workers) as pool:
        rows = []
        for i, r in enumerate(
            pool.imap_unordered(eval_one, [(p, args.unet_dir) for p in patients])
        ):
            rows.append(r)
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(patients)}", flush=True)
    df = pd.DataFrame(rows).sort_values("patient_id")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    summ = summarize(df)
    summ.to_csv(args.out.with_name(args.out.stem + "_summary.csv"))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(summ.to_string())


if __name__ == "__main__":
    main()
