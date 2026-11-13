"""Run the 15-member PREDICT-GBM U-Net on every patient of the PREDICT-GBM dataset (native, no docker).

Per patient this writes to <out_dir>/<patient_id>/:
  raw_models.npz   per-model raw network outputs (float32) inside the padded brain bounding box, plus the box
  unet15_pred.nii.gz   container-equivalent output (mean of all 15 members, smoothed, masked)

Usage:
  python run_unet_dataset.py --data-dir ../data/predict_gbm --out-dir ../data/unet_outputs
"""

import argparse
import time
from pathlib import Path

import nibabel as nib
import numpy as np

from unet_infer import MODEL_NAMES, UNetEnsemble, load_inputs, postprocess

BBOX_MARGIN = (
    8  # > gaussian(sigma=1, truncate=4) radius, so smoothing inside the brain is exact
)


def patient_files(pdir: Path, use_adc: bool = True):
    def f(name):
        p = pdir / name
        return p if p.is_file() else None

    return dict(
        csf=f("csf_pbmap.nii.gz"),
        wm=f("wm_pbmap.nii.gz"),
        gm=f("gm_pbmap.nii.gz"),
        tumor_seg=f("tumor_seg.nii.gz"),
        t1c=f("t1c_bet_normalized.nii.gz"),
        flair=f("flair_bet_normalized.nii.gz"),
        adc=(f("adc_bet_normalized.nii.gz") or f("adc.nii.gz")) if use_adc else None,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--weights",
        type=Path,
        default=Path(__file__).parent.parent / "data/unet/unet_weights",
    )
    ap.add_argument("--device", default=None)
    ap.add_argument("--only", nargs="*", help="patient ids to run")
    # The released PREDICT-GBM U-Net predictions are reproduced with the ADC channel zero-filled: RHUH ADC is stored
    # in mm^2/s (~1e-4, effectively zero) and TUM-GBM ADC in unscaled units (~1e4-1e5) matches only when zeroed.
    ap.add_argument(
        "--use-adc",
        action="store_true",
        help="feed adc.nii.gz as-is instead of zero-filling",
    )
    args = ap.parse_args()

    ens = UNetEnsemble(args.weights, device=args.device)
    patients = sorted(p for p in args.data_dir.iterdir() if p.is_dir())
    if args.only:
        patients = [p for p in patients if p.name in set(args.only)]
    print(f"{len(patients)} patients, device={ens.device}", flush=True)

    for i, pdir in enumerate(patients):
        odir = args.out_dir / pdir.name
        if (odir / "unet15_pred.nii.gz").is_file() and (
            odir / "raw_models.npz"
        ).is_file():
            continue
        t = time.time()
        files = patient_files(pdir, use_adc=args.use_adc)
        missing = [k for k, v in files.items() if v is None]
        ref = nib.load(str(files["csf"]))
        brain_mask = np.asarray(nib.load(str(pdir / "t1c_bet_mask.nii.gz")).dataobj)

        raw, crop = ens.predict_raw(load_inputs(files))
        stack = np.stack([raw[n] for n in MODEL_NAMES], 0)  # (15, X, Y, Z) padded grid

        pred = postprocess(stack.mean(0), crop, brain_mask)

        # brain bounding box on the padded grid
        idx = np.argwhere(brain_mask > 0)
        lo = [
            max(int(idx[:, d].min()) + crop[d].start - BBOX_MARGIN, 0) for d in range(3)
        ]
        hi = [
            min(
                int(idx[:, d].max()) + crop[d].start + BBOX_MARGIN + 1,
                stack.shape[d + 1],
            )
            for d in range(3)
        ]
        box = stack[:, lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]

        odir.mkdir(parents=True, exist_ok=True)
        np.savez(
            odir / "raw_models.npz",
            raw=box,
            lo=np.array(lo),
            hi=np.array(hi),
            padded_shape=np.array(stack.shape[1:]),
            crop_start=np.array([c.start for c in crop]),
            models=np.array(MODEL_NAMES),
        )
        out_img = nib.Nifti1Image(pred, ref.affine)
        out_img.set_data_dtype(np.float32)
        nib.save(out_img, str(odir / "unet15_pred.nii.gz"))
        print(
            f"[{i + 1}/{len(patients)}] {pdir.name} missing={missing} {time.time() - t:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
