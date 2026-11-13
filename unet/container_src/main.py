# Standard Imports
import os
import pandas as pd
from transform import InferenceTransform
import torch
import gc
import yaml
from monai.data import Dataset, DataLoader
import tqdm
from scipy.ndimage import gaussian_filter
import numpy as np
import nibabel as nib
from scipy.ndimage import binary_fill_holes

# Custom Imports
from utils import (
    create_empty_nifti,
    save_to_nifti,
    remove_padding,
    find_reference_image,
)
from transform import InferenceTransform
from plan_creation_and_eval import evaluate_rec_coverage, create_plans
from create_network import BrainNet


def main():
    import debugpy

    debugpy.listen(5678)  # Pick a port
    print("Waiting for debugger to attach ...")
    debugpy.wait_for_client()  # Script pauses here until VS Code attaches

    ########################################### SETUP ###########################################

    path_to_models = {}
    path_to_models["model_1"] = "models/ens_1_crv_1.tar"
    path_to_models["model_2"] = "models/ens_1_crv_2.tar"
    path_to_models["model_3"] = "models/ens_1_crv_3.tar"
    path_to_models["model_4"] = "models/ens_1_crv_4.tar"
    path_to_models["model_5"] = "models/ens_1_crv_5.tar"
    path_to_models["model_6"] = "models/ens_2_crv_1.tar"
    path_to_models["model_7"] = "models/ens_2_crv_2.tar"
    path_to_models["model_8"] = "models/ens_2_crv_3.tar"
    path_to_models["model_9"] = "models/ens_2_crv_4.tar"
    path_to_models["model_10"] = "models/ens_2_crv_5.tar"
    path_to_models["model_11"] = "models/ens_3_crv_1.tar"
    path_to_models["model_12"] = "models/ens_3_crv_2.tar"
    path_to_models["model_13"] = "models/ens_3_crv_3.tar"
    path_to_models["model_14"] = "models/ens_3_crv_4.tar"
    path_to_models["model_15"] = "models/ens_3_crv_5.tar"
    for model_name, model_path in path_to_models.items():
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Model file for {model_name} not found at path: {model_path}"
            )

    ########################################### LOAD CONFIG #####################################

    path_to_config = "config.yaml"
    with open(path_to_config, "r") as f:
        config = yaml.safe_load(f)

    dir_to_load_patients_from = config["paths"]["directory_to_load_patients_from"]
    dir_to_save_results = config["paths"]["directory_to_save_results_in"]
    path_to_reference_image = config["paths"]["path_to_reference_image"]

    all_modalitites_images = [
        "csf",
        "wm",
        "gm",
        "tumor_seg",
        "t1c",
        "flair",
        "diffusion",
        "brain_mask",
    ]
    evaluate_with_gt = config["evaluation"]["evaluate_with_gt"]

    filenames_of_modalities = {
        modality: config["filenames"][f"filename_{modality}"]
        for modality in all_modalitites_images
    }
    if evaluate_with_gt:
        gt_filename = config["filenames"]["filename_recurrence_prediction"]
    else:
        gt_filename = None

    device = config["device"]["device_to_run_inference_on"]

    ########################################### PREPARE DATALOADER ###############################

    list_of_dicts = []
    patient_outputs = {}
    patients_included_in_inference = []
    modalities_missing = 0
    for patient in os.listdir(dir_to_load_patients_from):
        path_to_patient_dir = os.path.join(dir_to_load_patients_from, patient)
        if not os.path.isdir(path_to_patient_dir):
            print(f"Skipping {path_to_patient_dir} as it is not a directory.")
            continue
        patient_paths_to_images = []
        for modality, filename in filenames_of_modalities.items():
            path_to_modality = os.path.join(path_to_patient_dir, filename)
            if not os.path.isfile(path_to_modality):
                modalities_missing += 1
                if modality == "brain_mask":
                    print(
                        f"Warning: Missing brain mask for patient {patient}. The brain mask will be replaced by an all-one tensor, i.e. no masking will be applied."
                    )
                    fill_in_type = "one"
                else:
                    print(
                        f"Warning: Missing modality {modality} for patient {patient}. The modality will be replaced by an all-zero tensor."
                    )
                    fill_in_type = "zero"
                reference_candidates = [
                    os.path.join(path_to_patient_dir, existing_filename)
                    for existing_filename in filenames_of_modalities.values()
                ]
                path_to_reference_for_patient = find_reference_image(
                    reference_candidates,
                    fallback_path=path_to_reference_image,
                    patient_dir=path_to_patient_dir,
                )
                print(f"Creating file {path_to_modality}...")
                path_to_reference_for_patient = config["paths"][
                    "path_to_reference_image"
                ]  # TODO
                create_empty_nifti(
                    path_to_modality, path_to_reference_for_patient, type=fill_in_type
                )
                print(f"File {path_to_modality} created successfully.")
            patient_paths_to_images.append(path_to_modality)
        if evaluate_with_gt:
            path_to_gt = os.path.join(path_to_patient_dir, gt_filename)
            if not os.path.isfile(path_to_gt):
                print(
                    f"Warning: Missing GT for patient {patient}. This patient will be skipped, i.e. not included in inference and evaluation."
                )
            patient_dict = {"images": patient_paths_to_images, "label": path_to_gt}
        else:
            patient_dict = {"images": patient_paths_to_images}
        list_of_dicts.append(patient_dict)
        patient_outputs[patient] = {}
        patient_outputs[patient]["ensemble_prediction"] = 0
        patients_included_in_inference.append(patient)

    transform = InferenceTransform()
    transform_with_label = transform.transform_with_label
    transform_without_label = transform.transform_without_label
    transform = transform_with_label if evaluate_with_gt else transform_without_label
    inference_dataset = Dataset(data=list_of_dicts, transform=transform)

    inference_data_loader = DataLoader(inference_dataset, batch_size=1, shuffle=False)

    ################################## INFERENCE & ENSEMBLE AVERAGING #############################

    # sigmoid = torch.nn.Sigmoid()
    print(
        "Inference will now be run for all patients and each of the 15 ensemble models (5 models per crossvalidation, 3 ensembles). This may take a while..."
    )
    for model_name, model_path in path_to_models.items():
        print(f"Running inference for {model_name}...")
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
        model = BrainNet()
        model.load_state_dict(state_dict)
        model.to(torch.device(device))
        model.eval()

        for patient in tqdm.tqdm(
            inference_data_loader, desc="Running inference on patients", unit="patient"
        ):
            patient_images = patient["images"][:, :-1, :, :, :].to(
                torch.device(device)
            )  # Exclude brain mask from input to model
            patient_label = (
                patient["label"].to(torch.device(device)) if evaluate_with_gt else None
            )
            patient_name = os.path.basename(
                os.path.dirname(patient["images"][0].meta["filename_or_obj"])
            )

            with torch.no_grad():
                # patient_outputs[patient_name]['ensemble_prediction'] = patient_outputs[patient_name]['ensemble_prediction'] + sigmoid(model(patient_images))
                patient_outputs[patient_name]["ensemble_prediction"] = patient_outputs[
                    patient_name
                ]["ensemble_prediction"] + model(patient_images)

    print(
        "Inference completed for all models. Now performing ensemble averaging and storing outputs to nifti files..."
    )
    for patient_name in tqdm.tqdm(
        patients_included_in_inference,
        desc="Performing ensemble averaging",
        unit="patient",
    ):
        ensembled_output = patient_outputs[patient_name]["ensemble_prediction"] / len(
            path_to_models
        )
        ensembled_output = (
            ensembled_output.detach().cpu().numpy().squeeze()
        )  # Move to CPU, convert to numpy array and remove batch and channel dimensions
        smoothed_output = gaussian_filter(ensembled_output, sigma=1.0)
        smoothed_output_cropped = remove_padding(
            smoothed_output, [240, 240, 155]
        )  # Remove padding to get back to original image shape
        brain_mask = nib.load(
            os.path.join(
                dir_to_load_patients_from,
                patient_name,
                filenames_of_modalities["brain_mask"],
            )
        ).get_fdata()
        brain_mask = binary_fill_holes(brain_mask.astype(bool)).astype(np.uint8)
        if np.any((np.unique(brain_mask) == [0, 1]) == False) or np.any(
            (np.unique(brain_mask) == [0.0, 1.0]) == False
        ):  # Check if brain mask is in right format, i.e. not contains values other than 0.0 and 1.0
            print(
                f"Warning: Brain mask for patient {patient_name} contains values other than 0.0 and 1.0. The brain mask will be replaced by an all-one tensor, i.e. no masking will be applied."
            )
            brain_mask = np.ones_like(brain_mask)
        masked_smoothed_output = smoothed_output_cropped * brain_mask
        patient_outputs[patient_name]["ensemble_prediction"] = masked_smoothed_output
        if not os.path.exists(os.path.join(dir_to_save_results, patient_name)):
            os.makedirs(os.path.join(dir_to_save_results, patient_name), exist_ok=True)
        save_to_nifti(
            masked_smoothed_output,
            os.path.join(
                dir_to_save_results, patient_name, "ensemble_prediction.nii.gz"
            ),
            image_like=os.path.join(
                dir_to_load_patients_from, patient_name, filenames_of_modalities["csf"]
            ),
        )

    ################################### EVALUATION & PLAN CREATION ################################

    print("Ensemble averaging completed and outputs saved to nifti files.")
    print("Now creating precision plan...")
    if evaluate_with_gt:
        print("GT provided, so we will evaluate recurrence coverage as well.")

    for patient in tqdm.tqdm(
        inference_data_loader, desc="Creating precision plans", unit="patient"
    ):
        # Retrieve patient files and info
        patient_name = os.path.basename(
            os.path.dirname(patient["images"][0].meta["filename_or_obj"])
        )
        ensemble_prediction = patient_outputs[patient_name]["ensemble_prediction"]
        brain_mask = nib.load(
            os.path.join(
                dir_to_load_patients_from,
                patient_name,
                filenames_of_modalities["brain_mask"],
            )
        )
        brain_mask_data = brain_mask.get_fdata()
        brain_mask = binary_fill_holes(brain_mask_data.astype(bool)).astype(np.uint8)
        tumor_segmentation = nib.load(
            os.path.join(
                dir_to_load_patients_from,
                patient_name,
                filenames_of_modalities["tumor_seg"],
            )
        )
        tumor_seg_data = tumor_segmentation.get_fdata()
        if evaluate_with_gt:
            gt = nib.load(
                os.path.join(dir_to_load_patients_from, patient_name, gt_filename)
            )
            gt_data = gt.get_fdata()
        else:
            gt = None

        # Create precision & standard plans and export to nifti
        plans, invalid_plans = create_plans(
            ensemble_prediction, brain_mask, tumor_seg_data
        )
        for plan_name, plan in plans.items():
            if "eortc" in plan_name and invalid_plans["invalid_plan_eortc"]:
                print(
                    f"Warning: Invalid plan created for patient {patient_name} for plan {plan_name}."
                )
                save_to_nifti(
                    plan,
                    os.path.join(
                        dir_to_save_results, patient_name, f"{plan_name}_invalid.nii.gz"
                    ),
                    image_like=os.path.join(
                        dir_to_load_patients_from,
                        patient_name,
                        filenames_of_modalities["csf"],
                    ),
                )
            elif "rtog" in plan_name and invalid_plans["invalid_plan_rtog"]:
                print(
                    f"Warning: Invalid plan created for patient {patient_name} for plan {plan_name}."
                )
                save_to_nifti(
                    plan,
                    os.path.join(
                        dir_to_save_results, patient_name, f"{plan_name}_invalid.nii.gz"
                    ),
                    image_like=os.path.join(
                        dir_to_load_patients_from,
                        patient_name,
                        filenames_of_modalities["csf"],
                    ),
                )
            else:
                save_to_nifti(
                    plan,
                    os.path.join(
                        dir_to_save_results, patient_name, f"{plan_name}.nii.gz"
                    ),
                    image_like=os.path.join(
                        dir_to_load_patients_from,
                        patient_name,
                        filenames_of_modalities["csf"],
                    ),
                )

        # If GT is provided: evaluate coverage of the precision and standard plans
        if evaluate_with_gt:
            coverage = evaluate_rec_coverage(plans, gt.get_fdata())
            patient_outputs[patient_name][
                "recurrence_coverage_standard_eortc"
            ] = coverage["recurrence_coverage_standard_eortc"]
            patient_outputs[patient_name][
                "recurrence_coverage_precision_eortc"
            ] = coverage["recurrence_coverage_precision_eortc"]
            patient_outputs[patient_name]["recurrence_coverage_improvement_eortc"] = (
                coverage["recurrence_coverage_precision_eortc"]
                - coverage["recurrence_coverage_standard_eortc"]
            )
            patient_outputs[patient_name][
                "recurrence_coverage_standard_rtog"
            ] = coverage["recurrence_coverage_standard_rtog"]
            patient_outputs[patient_name][
                "recurrence_coverage_precision_rtog"
            ] = coverage["recurrence_coverage_precision_rtog"]
            patient_outputs[patient_name]["recurrence_coverage_improvement_rtog"] = (
                coverage["recurrence_coverage_precision_rtog"]
                - coverage["recurrence_coverage_standard_rtog"]
            )

        # Free memory
        del patient_outputs[patient_name]["ensemble_prediction"]
        gc.collect()

    # Store coverage evaluation results in a csv file if GT was provided and coverage was evaluated
    if evaluate_with_gt:
        print(
            "Precision plans created for all patients. Exporting a csv to save coverage evaluation results..."
        )
        rows = []

        for patient_name, values in patient_outputs.items():
            rows.append(
                {
                    "patient_name": patient_name,
                    "recurrence_coverage_standard_eortc": values.get(
                        "recurrence_coverage_standard_eortc"
                    ),
                    "recurrence_coverage_precision_eortc": values.get(
                        "recurrence_coverage_precision_eortc"
                    ),
                    "recurrence_coverage_improvement_eortc": values.get(
                        "recurrence_coverage_improvement_eortc"
                    ),
                    "recurrence_coverage_standard_rtog": values.get(
                        "recurrence_coverage_standard_rtog"
                    ),
                    "recurrence_coverage_precision_rtog": values.get(
                        "recurrence_coverage_precision_rtog"
                    ),
                    "recurrence_coverage_improvement_rtog": values.get(
                        "recurrence_coverage_improvement_rtog"
                    ),
                }
            )

        df = pd.DataFrame(rows)
        df.to_csv(
            os.path.join(dir_to_save_results, f"coverage_results.csv"), index=False
        )
        print(
            f'CSV saved to {os.path.join(dir_to_save_results, f"coverage_results.csv")}'
        )

    print("Script completed successfully.")


if __name__ == "__main__":
    main()
