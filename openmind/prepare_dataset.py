"""Prepare the MRI-only, enhancing-recurrence baseline in nnU-Net format."""
import json
from pathlib import Path

import nibabel as nib
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
RAW = PROJECT / "data/openmind/raw/Dataset752_PredictGBMEnhancing"


def save_array(array, reference, path):
    image = nib.Nifti1Image(array, reference.affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, path)


def prepare():
    source = PROJECT / "data/predict_gbm"
    patients = sorted(p for p in source.iterdir() if p.is_dir())
    if len(patients) != 243:
        raise ValueError(f"Expected 243 benchmark patients, found {len(patients)}")
    images, labels = RAW / "imagesTr", RAW / "labelsTr"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(exist_ok=True)
    for patient in patients:
        t1 = nib.load(patient / "t1c_bet_normalized.nii.gz")
        for index, name in enumerate(("t1c_bet_normalized", "flair_bet_normalized", "adc")):
            src = patient / (name + ".nii.gz")
            dst = images / f"{patient.name}_{index:04d}.nii.gz"
            if src.is_file():
                img = nib.load(src)
                if img.shape != t1.shape or not np.allclose(img.header.get_zooms(), t1.header.get_zooms()):
                    raise ValueError(f"Voxel grid mismatch: {src}")
                if np.allclose(img.affine, t1.affine):
                    if not dst.exists():
                        dst.symlink_to(src)
                elif name == "adc" and patient.name == "RHUH-0001":
                    # The release uses co-indexed arrays. This ADC has a conflicting header.
                    save_array(np.asanyarray(img.dataobj), t1, dst)
                else:
                    raise ValueError(f"Unexpected affine: {src}")
            elif name == "adc":
                save_array(np.zeros(t1.shape, dtype=np.uint8), t1, dst)
            else:
                raise FileNotFoundError(src)
        rec = nib.load(patient / "recurrence_preop.nii.gz")
        if rec.shape != t1.shape or not np.allclose(rec.affine, t1.affine):
            raise ValueError(f"Recurrence grid mismatch: {patient.name}")
        seg = np.asanyarray(rec.dataobj)
        if not np.isin(seg, range(5)).all():
            raise ValueError(f"Unexpected recurrence label: {patient.name}")
        save_array((seg == 3).astype(np.uint8), t1, labels / (patient.name + ".nii.gz"))
    dataset = {"channel_names": {"0": "T1c", "1": "FLAIR", "2": "ADC"},
               "labels": {"background": 0, "enhancing_recurrence": 1},
               "numTraining": len(patients), "file_ending": ".nii.gz"}
    (RAW / "dataset.json").write_text(json.dumps(dataset, indent=2) + "\n")
    print(f"Prepared {len(patients)} patients in {RAW}")


if __name__ == "__main__":
    prepare()
