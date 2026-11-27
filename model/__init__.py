"""PEDS-GBM: physics-enhanced deep surrogate for glioblastoma growth and radiotherapy planning (PREDICT-GBM benchmark).

Modules:
- config:   paths, constants, ModelConfig / TrainConfig (the final model's settings are the defaults)
- data:     patient loading, characteristic parameters, preprocessing to the h-mm grid, train / test split
- solver:   differentiable low-fidelity Fisher-KPP solver
- network:  PEDSGenerator (images -> PDE parameters + learned tissue geometry)
- loss:     soft iso-volumetric coverage, recurrence and tumor-fit terms
- train:    forward pass, training loop, two-stage recipe, ensemble prediction
- evaluate: 1-mm PREDICT-GBM coverage for PEDS, SOC and the released benchmark models
"""
from .config import ModelConfig, TrainConfig, get_device
