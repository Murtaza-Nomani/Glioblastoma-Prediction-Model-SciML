# PEDS-GBM: Physics-informed surrogate for Glioblastoma recurrence modelling

PEDS-GBM predicts where a glioblastoma will recur from a patient's pre-operative MRI, and turns that prediction into a radiotherapy plan. A neural network reads the 1-mm images and outputs per-patient Fisher–KPP growth parameters and a corrected white / grey matter geometry. A cheap, differentiable 4-mm PDE solver then produces the tumor-cell density. A new patient needs one network pass and one coarse PDE solve.

## The model

The model is in [`model/`](model):

| file | contents |
|---|---|
| `config.py` | paths, constants, `ModelConfig` / `TrainConfig` (the defaults are the final model) |
| `data.py` | patient loading, characteristic parameters, preprocessing to the grid, train / test split |
| `solver.py` | differentiable low-fidelity Fisher–KPP solver |
| `network.py` | `PEDSGenerator` (images → PDE parameters + learned tissue geometry) |
| `loss.py` | soft iso-volumetric coverage, recurrence and tumor-fit terms |
| `train.py` | training loop with checkpoints, the two-stage recipe, ensemble prediction |
| `evaluate.py` | 1-mm PREDICT-GBM coverage for PEDS, SOC and the released benchmark models |

## Getting the data

Both using the trained model and training from scratch read the PREDICT-GBM patients from `data/`. Download the dataset from Hugging Face by running [`get_hf_files.sh`](get_hf_files.sh) from the repository root:

```bash
bash get_hf_files.sh
```

This fetches the pinned dataset release and extracts the patient folders into `data/` (the ADC / PET images go to `data/adc_pet/`).

## Loading and using it

**Trained weights.** The trained 4-mm model, the 3-seed ensemble behind the results below, is in [`weights/peds_gbm_4mm/`](weights/peds_gbm_4mm):


Load and run them directly, with no training:

```python
from pathlib import Path
from model import TrainConfig, get_device
from model import data, train, evaluate

dev, tcfg = get_device(), TrainConfig()
run_dirs = [Path(f'weights/peds_gbm_4mm/stage2_seed{s}') for s in (0, 1, 2)]
model = train.load_run(run_dirs[0], dev)                 # one model, if needed

split = data.make_split()
cache = data.make_cache(tcfg.h, split['train'])          # training medians, used as fallback parameters
eval_cache = data.PatientCache(tcfg.h, cache.fill)
u, params = train.ensemble_predict(run_dirs, eval_cache, names, dev)  # names: patient folders in data/predict_gbm/
```

**Training from scratch.** Run the training loop in [notebooks/peds-gbm-v1.ipynb](notebooks/peds-gbm-v1.ipynb).

The full pipeline in plain Python, run from the repository root:

```python
from model import ModelConfig, TrainConfig, get_device
from model import data, train, evaluate
from model.config import RUNS

dev, tcfg = get_device(), TrainConfig()           # final model: 4-mm grid
split = data.make_split()                          # fixed 162 / 81 train / test split
cache = data.make_cache(tcfg.h, split['train'])    # preprocesses and caches the training patients

# Train, resume, or (if already trained) just load: stage 1 + three stage-2 seeds
run_dirs = train.train_final(RUNS, cache, split['train'], dev, tcfg, seeds=(0, 1, 2))

# Load a single trained model
model = train.load_run(run_dirs[0], dev)

# Predict new patients with the 3-seed ensemble (mean density on the 4-mm grid)
eval_cache = data.PatientCache(tcfg.h, cache.fill)      # unseen patients fall back to the training medians
u, params = train.ensemble_predict(run_dirs, eval_cache, names, dev)  # names: patient folders in data/predict_gbm/

# Radiotherapy plans and recurrence coverage at 1 mm, against SOC and the benchmark models
table = evaluate.coverage_table(names, eval_cache, u, label='PEDS')
evaluate.summary(table, ours='PEDS')
```


## Architecture

The notebook [notebooks/peds-gbm-v1.ipynb](notebooks/peds-gbm-v1.ipynb) describes the architecture and the reasoning behind each design choice. It also trains the final model and evaluates it.

## Results

| | SOC | PINN-GBM | GliODIL | LOTI | U-Net | **PEDS, 4 mm** |
|---|---|---|---|---|---|---|
| enhancing coverage [%], 5-fold CV, out-of-fold (162 training patients) | 77.55 | 78.16 | 79.05 | 79.01 | 78.97 | **79.47** |
| enhancing coverage [%], test set (81 patients) | 76.92 | 77.67 | 78.66 | 77.61 | 78.19 | **78.41** |
| tumor-core Dice, test set (80 patients), mean ± sd | — | 0.720 ± 0.150 | 0.715 ± 0.147 | 0.896 ± 0.064 | 0.536 ± 0.207 | **0.846 ± 0.129** |