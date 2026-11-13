# PREDICT-GBM project directory

The project root is the working copy of the team repository. Start with [the EDA notebook](notebooks/predictgbm_eda.ipynb) for a patient-level inventory, modality coverage by site, and paired baseline and follow-up segmentation volumes. [Team repository](https://github.com/Murtaza-Nomani/Glioblastoma-Prediction-Model-SciML)

## Working files

| Path | Contents and provenance |
| --- | --- |
| `notebooks/predictgbm_eda.ipynb` | Project notebook. Reads the extracted NIfTI files directly and saves the resulting figures and tables inline. |
| `PredictGBM/` | Official BrainLesion pipeline, pinned as a Git submodule at `51b280b98183a36f4db95d4ed1b07f63ee48dea7`. The parent repository records the upstream commit in its index. |
| `unet/` | Previously developed local U-Net work. `unet_infer.py` implements ensemble inference, `run_unet_dataset.py` runs the ensemble on a dataset, and `eval_unet.py` evaluates saved outputs. `container_src/` contains the earlier run’s extracted inference, network, transform, label, and evaluation code. |
| `data/` | Local imaging, release archives, and prior model assets. Git ignores this directory in the team repository. |
| `.venv/` | Local Python environment for EDA, with a project-local Jupyter kernel. |
| `.gitmodules`, `.gitignore` | Upstream code location and exclusions for large local data, Python environments, and generated caches. |

### Inside the upstream code clone

| Path under `PredictGBM/` | Purpose |
| --- | --- |
| `predict_gbm/pipeline.py` | Coordinates image preprocessing, model inference, and evaluation. |
| `predict_gbm/preprocessing/` | Image conversion, normalization, registration, and tissue and tumor segmentation. |
| `predict_gbm/prediction/` | Model execution and container interfaces. |
| `predict_gbm/evaluation/` | Evaluation routines and recurrence-coverage metrics. |
| `predict_gbm/utils/` | Dataset parsing, expected paths, label definitions, and visualization. |
| `predict_gbm/data/` | Packaged reference atlases, example dataset descriptions, DIRAC registration checkpoints, and the test model container. Patient images for the notebook live in the project-level `data/`. |
| `scripts/`, `tests/` | Runnable preprocessing and evaluation examples, container build utilities, and tests. |
| `docs/`, `.github/`, `.readthedocs.yaml` | Documentation source, GitHub workflows and issue templates, and documentation build settings. |
| `README.md`, `CONTRIBUTING.md`, `LICENCE`, `pyproject.toml`, `poetry.lock`, `.gitignore` | Upstream usage, contribution and license terms, packaging, dependency lock, and Git exclusions. |

## Local data

| Path under `data/` | Contents |
| --- | --- |
| `predict_gbm/` | Extracted benchmark. Each of the 243 patient directories contains registered imaging and derivatives. The ID prefixes identify LUMIERE (`Patient-`), Río Hortega (`RHUH-`), and Munich (`tum_gbm_`). |
| `adc_pet/` | Supplement with 152 ADC and 48 FET PET images across 173 patient directories. All 152 ADC files are byte-identical to their benchmark counterparts. Joining on patient ID and modality counts each once. |
| `release/` | Clone of the publisher’s dataset repository at `a590fa11daed9b2b32a196db38ed8f982b3263e1`. Includes the dataset card, Git LFS configuration, and the three archives described below. |
| `release/predict_gbm.tar.gz` and `release/predict_gbm_adc_pet.tar.gz` | Compressed source archives for the benchmark and supplement. The notebook reads their extracted directories above. |
| `release/tum_gbm.zip` | Separate longitudinal Munich imaging archive. The notebook counts the Munich cases already in the benchmark once. This archive can stay compressed. |
| `release/extended_dataset_ids/` | JSON patient and exam lists for CPTAC, IvyGAP, TCGA-GBM, and UPenn-GBM. The image paths refer to those external datasets. |
| `unet_weights.tar.gz`, `unet/unet_weights/` | Original weights archive and 15 extracted ensemble checkpoints used by the local inference scripts. |
| `unet_outputs/` | Previously generated predictions and per-member arrays for Patient-001, Patient-002, and Patient-004. |
| `download_records/` | Earlier download logs, partial file listing, and U-Net run log, preserved with the migrated work. |

### How to read a benchmark patient directory

| Filename or pattern | Meaning |
| --- | --- |
| `t1c_bet_normalized.nii.gz`, `flair_bet_normalized.nii.gz` | Preoperative, skull-stripped, normalized contrast-enhanced T1 and FLAIR MRI. |
| `t1c_bet_mask.nii.gz`, `{gm,wm,csf}_pbmap.nii.gz` | Brain mask and gray matter, white matter, and cerebrospinal fluid probability maps. |
| `tumor_seg.nii.gz` | Baseline segmentation. Labels 1, 2, and 3 indicate necrosis, edema, and enhancing tumor. |
| `t1c_warped_longitudinal.nii.gz`, `recurrence_preop.nii.gz` | Follow-up MRI and segmentation registered to preoperative space. Label 4 identifies resection cavity. |
| `adc.nii.gz`, `fet.nii.gz` | Apparent diffusion coefficient and FET PET images where available. FET files reside in the supplement. |
| `*_pred.nii.gz`, `*_plan.nii.gz`, `standard_plan.nii.gz` | Model predictions, derived candidate plans, and the reference plan. The published LOTI model uses the filename prefix `sbtc`. |

[Upstream code](https://github.com/BrainLesion/PredictGBM) · [Dataset release](https://huggingface.co/datasets/LZimmer/PREDICT-GBM/tree/a590fa11daed9b2b32a196db38ed8f982b3263e1) · [Study](https://doi.org/10.1038/s41746-026-03194-0)

## Run the notebook

From the project root on this machine, run the following command or open the notebook in VS Code and select `.venv/bin/python`.

```sh
.venv/bin/python -m jupyterlab notebooks/predictgbm_eda.ipynb
```

### Download the notebook data on a fresh checkout

From the repository root on macOS or Linux, run the commands below. The two archives total 21.1 GB. Allow about 45 GB of free disk space for both the downloads and the extracted images. The URLs point to the same release used for the saved notebook outputs. [Publisher’s dataset](https://huggingface.co/datasets/LZimmer/PREDICT-GBM/tree/a590fa11daed9b2b32a196db38ed8f982b3263e1)

```sh
release=https://huggingface.co/datasets/LZimmer/PREDICT-GBM/resolve/a590fa11daed9b2b32a196db38ed8f982b3263e1
mkdir -p data/release data/adc_pet
curl -fL --retry 3 -C - -o data/release/predict_gbm.tar.gz "$release/predict_gbm.tar.gz" &&
  tar -xzf data/release/predict_gbm.tar.gz -C data
curl -fL --retry 3 -C - -o data/release/predict_gbm_adc_pet.tar.gz "$release/predict_gbm_adc_pet.tar.gz" &&
  tar -xzf data/release/predict_gbm_adc_pet.tar.gz -C data/adc_pet --strip-components=4
```

The supplement stores its patient folders four directories deep. Stripping those directories puts each image where the notebook looks for it. Check the extracted counts with these commands.

```sh
find data/predict_gbm -name tumor_seg.nii.gz | wc -l  # 243
find data/adc_pet -name adc.nii.gz | wc -l            # 152
find data/adc_pet -name fet.nii.gz | wc -l            # 48
```

### Set up Python on a fresh checkout

Initialize the pinned pipeline with `git submodule update --init`. With Python 3.11, the following commands create a notebook environment and its kernel.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install numpy pandas matplotlib nibabel ipykernel jupyterlab
.venv/bin/python -m ipykernel install --prefix .venv --name predictgbm --display-name "Python (PREDICT-GBM)"
.venv/bin/python -m jupyterlab notebooks/predictgbm_eda.ipynb
```
