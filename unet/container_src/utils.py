import nibabel as nib
import numpy as np
import ants
import math
import os
from typing import Any, Dict, Tuple, Union
import torch


def find_reference_image(candidate_paths, fallback_path=None, patient_dir=None):
    """Return an existing NIfTI reference path from candidates, patient_dir scan, or fallback."""
    for path in candidate_paths:
        if path and os.path.isfile(path):
            return path

    if patient_dir and os.path.isdir(patient_dir):
        for filename in sorted(os.listdir(patient_dir)):
            if filename.endswith((".nii", ".nii.gz")):
                discovered_path = os.path.join(patient_dir, filename)
                if os.path.isfile(discovered_path):
                    return discovered_path

    if fallback_path and os.path.isfile(fallback_path):
        return fallback_path

    raise FileNotFoundError(
        "Could not find a reference image. Check that /mlcube_io0 is mounted and contains patient NIfTI files."
    )


def create_empty_nifti(path_to_new_file, path_to_reference_image, type="zero"):
    # Load with nibabel so we can explicitly set the affine and header
    img_to_copy_affine_from = nib.load(path_to_reference_image)

    # Attach the correct affine
    if type == "zero":
        zero_data = np.zeros_like(img_to_copy_affine_from.get_fdata())
    elif type == "one":
        zero_data = np.ones_like(img_to_copy_affine_from.get_fdata())
    else:
        raise ValueError(f"Invalid type '{type}' specified. Use 'zero' or 'one'.")

    hdr = img_to_copy_affine_from.header.copy()
    affine = img_to_copy_affine_from.affine

    new_img = nib.Nifti1Image(zero_data, affine, header=hdr)

    # Update qform/sform to reflect the new affine
    try:
        new_img.set_sform(affine, code=1)
        new_img.set_qform(affine, code=1)
    except Exception:
        # If setting sform/qform fails for any reason, continue — affine is still set on the image
        pass

    try:
        nib.save(new_img, path_to_new_file)
    except Exception as e:
        print(f"Error writing segmentation image with nibabel: {e}")
    return


def save_to_nifti(array, path, image_like=None):
    if not isinstance(array, np.ndarray):
        array = array.numpy()

    if image_like is not None:
        image_like = nib.load(image_like)
        new_img = nib.Nifti1Image(
            array, affine=image_like.affine, header=image_like.header
        )
    else:
        new_img = ants.from_numpy(array)
    try:
        nib.save(new_img, path)
    except Exception as e:
        print(f"Error writing segmentation image: {e}")

    return


def remove_padding(image: np.ndarray, target_shape: Tuple[int]) -> np.ndarray:
    """
    Remove padding from a 3D or 4D image to match the target shape.

    Parameters:
        image (np.ndarray): The input image array with padding.
        target_shape (Tuple[int]): The desired shape of the output image.

    Returns:
        np.ndarray: The cropped image array.
    """
    squeezed_img = image
    dimensionality = squeezed_img.ndim

    if torch.is_tensor(image):
        if squeezed_img.ndim == 3:
            squeezed_img = squeezed_img.unsqueeze(0)  # Add batch dimension if missing
        if squeezed_img.ndim == 4:
            squeezed_img = squeezed_img.unsqueeze(0)  # Add channel dimension if missing
    else:
        if squeezed_img.ndim == 3:
            squeezed_img = np.expand_dims(
                squeezed_img, axis=0
            )  # Add batch dimension if missing
        if squeezed_img.ndim == 4:
            squeezed_img = np.expand_dims(
                squeezed_img, axis=0
            )  # Add channel dimension if missing

    if len(target_shape) == 3:
        target_shape = [1, 1] + list(
            target_shape
        )  # Add batch and channel dimensions if missing
    elif len(target_shape) == 4:
        target_shape = [1] + list(target_shape)  # Add batch dimension if missing

    # Compute the cropping indices
    diff_x, diff_y, diff_z = [
        squeezed_img.shape[i] - target_shape[i] for i in range(2, 5)
    ]
    start_x = math.floor(diff_x / 2)
    end_x = -math.ceil(diff_x / 2) if diff_x != 0.0 else None
    start_y = math.floor(diff_y / 2)
    end_y = -math.ceil(diff_y / 2) if diff_y != 0.0 else None
    start_z = math.floor(diff_z / 2)
    end_z = -math.ceil(diff_z / 2) if diff_z != 0.0 else None

    squeezed_img = squeezed_img[:, :, start_x:end_x, start_y:end_y, start_z:end_z]
    if torch.is_tensor(image):
        if dimensionality == 3:
            image = squeezed_img.squeeze(0).squeeze(
                0
            )  # Remove batch dimension if originally 3D
        elif dimensionality == 4:
            image = squeezed_img.squeeze(
                0
            )  # Remove batch and channel dimensions if originally 4D
        else:
            image = squeezed_img

    else:
        if dimensionality == 3:
            image = np.squeeze(
                np.squeeze(squeezed_img, axis=0), axis=0
            )  # Remove batch dimension if originally 3D
        elif dimensionality == 4:
            image = np.squeeze(
                squeezed_img, axis=0
            )  # Remove batch and channel dimensions if originally 4D
        else:
            image = squeezed_img

    return image


def load_segmentation(filepath) -> np.ndarray:
    return np.rint(load_mri_data(str(filepath))).astype(np.int32)


def load_mri_data(filepath) -> np.ndarray:
    img = nib.load(str(filepath))
    data = img.get_fdata()
    return data
