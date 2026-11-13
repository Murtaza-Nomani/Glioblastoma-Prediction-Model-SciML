# OpenMind MAE recurrence baseline

The MRI-only baseline takes preoperative T1c, FLAIR and ADC. Missing ADC is zero-filled before preprocessing. The target is enhancing recurrence (follow-up label 3) registered to the baseline voxel grid. The two output logits represent background and enhancing recurrence. The model has 102,351,498 parameters, including 90,298,304 in its adapted encoder. The original single-channel encoder has 90,296,576. The decoder and output heads contribute 12,053,194.

The released encoder is from MIC-DKFZ, OpenMind MAE, revision `2fa30f642db8e9b2c04bdfb526582fed86ec5850`, CC BY 4.0. Cite the pretraining study and its checkpoint citations in research outputs. [Weights and model card](https://huggingface.co/MIC-DKFZ/ResEncL-OpenMind-MAE) · [OpenMind study](https://arxiv.org/abs/2412.17041) · [Official Workflow B](https://github.com/MIC-DKFZ/nnUNet/blob/90cc65aa1958bd13678cc8c7b3b9496ee6f07d7e/documentation/finetuning_from_nnssl_checkpoints.md)

## Use the prepared project

Run from the project root. The following commands check both initializations on a labeled crop from Patient-002. The check verifies the pretrained encoder against the original tensors, checks the adapted stem, computes a loss and gradients, and tests unfreezing. It does not update the weights.

```sh
source openmind/env.sh
python openmind/check_model.py
```

## Fine-tune on a training machine

The plan uses 160 × 160 × 160 patches, 1 mm spacing, and batch size two. The trainer freezes the encoder for the first five epochs, then fine-tunes the full network. Both arms use the same 150-epoch schedule, learning rate, inputs, and recurrence loss (cross-entropy and soft Tversky with a 2:1 false-negative to false-positive penalty). This loss is a project baseline. Reproducing PREDICT-GBM’s original loss would require its individualized PCC formulation and multi-region supervision.

```sh
source openmind/env.sh
plan=ptPlans__OpenMindMAE____Spacing__1.00_1.00_1.00___Norm__Z_Z_Z
nnUNetv2_train_pretrained 752 3d_fullres 0 -p "$plan" -tr OpenMindRecurrenceTrainer --npz -device cuda
nnUNetv2_train_pretrained 752 3d_fullres 0 -p "$plan" -tr OpenMindRecurrenceTrainer --npz --from_scratch -device cuda
```

Fold 0 runs one comparison. Repeat on folds 1–4 for full-cohort held-out predictions. nnU-Net uses the same split file in both arms. These are project folds. The authors’ U-Net used its own test assignments. Patient-level overlap between this benchmark and the OpenMind pretraining set is unverified.

Score the completed validation folders for each arm separately. The evaluator ranks foreground probabilities within the brain, fixes each patient's target volume to the released 15 mm SOC volume, and computes patient-averaged enhancing and enhancing-plus-necrotic coverage and standard errors. The core result is a secondary endpoint for the enhancing-only training target. Baseline tumor masks, tissue maps, and physics predictions are reserved for subsequent input ablations.

```sh
base="$nnUNet_results/Dataset752_PredictGBMEnhancing"
python openmind/evaluate.py "$base/OpenMindRecurrenceTrainer__${plan}__3d_fullres"/fold_*/validation
python openmind/evaluate.py "$base/OpenMindRecurrenceTrainer__${plan}__from_scratch__3d_fullres"/fold_*/validation
```

## Rebuild on another machine

First extract the main benchmark archive as described in the [project directory guide](../DIRECTORY.md). These commands set up a separate Python 3.12 environment. For CUDA, install the PyTorch build appropriate to the machine.

```sh
uv venv --python 3.12 data/openmind/venv
uv pip install --python data/openmind/venv/bin/python 'nnunetv2 @ git+https://github.com/MIC-DKFZ/nnUNet.git@90cc65aa1958bd13678cc8c7b3b9496ee6f07d7e' nibabel
source openmind/env.sh
mkdir -p "$nnssl_pretrained_models" "$nnUNet_preprocessed" "$nnUNet_results"
curl -fL --retry 3 -C - -o "$nnssl_pretrained_models/checkpoint_final.pth" https://huggingface.co/MIC-DKFZ/ResEncL-OpenMind-MAE/resolve/2fa30f642db8e9b2c04bdfb526582fed86ec5850/checkpoint_final.pth
python openmind/portable_checkpoint.py
python openmind/prepare_dataset.py
nnUNetv2_extract_fingerprint -d 752 -np 2
nnUNetv2_plan_experiment -d 752
nnUNetv2_preprocess_like_nnssl -d 752 -n OpenMindMAE -pc "$nnssl_pretrained_models/openmind_mae_cpu.pth" -am like_pretrained -np 2
python openmind/check_model.py
```

The portability step verifies the original file’s SHA-256 and reserializes its tensors on CPU so the official loader can open them on a Mac or CUDA machine. The prepared dataset links matching input volumes and writes binary labels and missing ADC volumes locally. For RHUH-0001 the ADC header disagrees with the common voxel grid. The converter preserves voxel indices and uses the T1c header for this case, consistent with the release convention. [PREDICT-GBM dataset card](https://huggingface.co/datasets/LZimmer/PREDICT-GBM)
