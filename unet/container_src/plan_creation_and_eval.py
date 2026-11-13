# Standard imports
import numpy as np
from scipy.ndimage import distance_transform_edt

# Custom imports
from labels import (
    Anatomy_Segmentation as AS,
    Tumor_Segmentation_All as TSA,
    Tumor_Segmentation_Binary as TSB,
)


def is_binary_array(arr: np.ndarray) -> bool:
    allowed_values = {0, 1, 0.0, 1.0, False, True}
    return np.all(np.isin(arr, list(allowed_values)))


def recurrence_coverage(
    recurrence_segmentation: np.ndarray, target_volume: np.ndarray
) -> float:
    """
    Calculate the coverage of tumor recurrence by the treatment plan volume.

    Parameters:
        recurrence_segmentation (np.ndarray): A (boolean) NumPy array indicating the presence of tumor recurrence.
        target_volume (np.ndarray): A (boolean) NumPy array indicating the area covered by the treatment plan.

    Returns:
        float: The coverage ratio of the treatment plan over the tumor recurrence (0-1.0).
            Returns 1.0 if there is no tumor recurrence.
    """
    if not is_binary_array(recurrence_segmentation):
        raise ValueError(
            "recurrence_segmentation values have to be in (True, False, 0, 1, 0.0, 1.0)."
        )
    if not is_binary_array(target_volume):
        raise ValueError(
            "target_volume values have to be in (True, False, 0, 1, 0.0, 1.0)."
        )
    if recurrence_segmentation.shape != target_volume.shape:
        raise ValueError(
            "Dimension mismatch between recurrence_segmentation and target_volume."
        )

    # If there is no recurrence, return 1
    if np.sum(recurrence_segmentation) <= 0.00001:
        return 1

    # Calculate the intersection between the recurrence and the plan
    intersection = np.logical_and(recurrence_segmentation, target_volume)

    # Calculate the coverage as the ratio of the intersection to the recurrence
    coverage = np.sum(intersection) / np.sum(recurrence_segmentation)
    return coverage


def create_standard_plan(core_segmentation: np.ndarray, ctv_margin: int) -> np.ndarray:
    """
    Creates a target volume mask by dilating the tumor core segmentation with ctv_margin

    Parameters:
        core_segmentation (np.ndarray): A NumPy array representing the core segmentation mask, where non-zero
            values indicate the region of interest.
        ctv_margin (int): The margin to dilate the core segmentation.

    Returns:
        np.ndarray: A binary NumPy array of the same shape as core_segmentation, where
            pixels within the ctv_margin from the core segmentation are True, and
            all other pixels are False.
    """
    if ctv_margin <= 0:
        raise ValueError("ctv_margin must be a positive int.")
    distance_transform = distance_transform_edt(~(core_segmentation > 0))
    dilated_core = distance_transform <= ctv_margin
    return dilated_core.astype(np.int32)


def find_threshold(
    volume: np.ndarray,
    target_volume: float,
    brain_mask: np.ndarray = None,
    tolerance: float = 0.01,
):
    """
    Compute the threshold that produces a specified volume after masking the input array using the threshold.

    Parameters:
        volume (np.ndarray): A NumPy array representing the input volume to be thresholded (recurrence probability).
        target_volume (float): The desired volume size in voxel counts.
        tolerance (float, optional): The acceptable relative difference between the target volume and the thresholded volume. Default is 0.01 (1%).

    Returns:
        float: The threshold value that segments the volume to match the target volume within the specified tolerance.
        model_plan: the model plan generated with the found threshold
        invalid_plan: boolean indicating if the plan is invalid (i.e. no threshold could be found within the tolerance)
        volume_difference: relative difference between the target volume and the achieved volume
    """

    # Check that input is between 0 and 1, i.e. that model output has been passed through a sigmoid
    if not (min(np.unique(volume)) >= 0 and max(np.unique(volume)) <= 1):
        print(
            "Wrong input for model plan creation! The model predictions needs to have been passed through a sigmoid."
        )
        print(f"Min: {min(np.unique(volume))}, Max: {max(np.unique(volume))}")

    # Apply Gaussian filter to avoid plan from overfitting to small structures
    # -> possible to integrate later, or use other post processing from monai to fill holes
    # volume = gaussian_filter(volume, sigma=1, radius=4)

    # Take into account brain mask information for the count of voxels
    volume[brain_mask == 0] = 0

    invalid_plan = False  # True if no threshold value can be found within the volume tolerance. The tolerance value returned then yields a volume outside of the tolerance range.

    # Note: this has so far never applied
    if np.sum(volume > 0) < target_volume:
        print("Volume is too small. A distance fade out mask will be generated.")
        volume = generate_distance_fade_mask_for_continuous_input(volume)

    # Flatten and sort the volume values in descending order to then do linear indexing with target volume as index
    # (as opposed to iterative searching for threshold)
    flat = volume.flatten()
    sorted_flat = np.sort(flat)[
        ::-1
    ]  # flip array to start with largest elements as opposed to smallest

    # Check if the value at the target volume index is unique (i.e., not equal to the next or previous value).
    # If yes, we have found a threshold that gives the EXACT target volume.
    if sorted_flat[target_volume] != sorted_flat[target_volume + 1]:
        threshold = sorted_flat[
            target_volume + 1
        ]  # Threshold is defined to be non-inclusive, hence +1 here
    elif sorted_flat[target_volume] != sorted_flat[target_volume - 1]:
        threshold = sorted_flat[target_volume]

    # Check if we find a threshold within the TOLERANCE range
    else:
        # Find upper and lower volume limits based on tolerance
        abs_tolerance = tolerance * target_volume
        upper_limit = target_volume + abs_tolerance
        lower_limit = (
            target_volume - abs_tolerance - 1
        )  # -1 to be inclusive in array indexing
        if lower_limit < 0:
            lower_limit = 0
        if upper_limit > len(sorted_flat):
            upper_limit = len(sorted_flat)

        # Find the range of values that would yield a volume within the tolerance
        tolerance_range = sorted_flat[int(lower_limit) : int(upper_limit)]

        # Check if the tolerance range contains more than one unique value. If yes, a threshold exists within the volume tolerance.
        # This threshold is then chosen as the median of the tolerance range.
        if np.unique(tolerance_range).shape[0] > 1:
            threshold = np.median(tolerance_range)

        # If only one unique value exists in the tolerance range, the threshold will be set to this value.
        # This will however yield an invalid model plan, as the volume is outside of the tolerance range.
        # (The invalidity is later taken into account when evaluating the avg coverage results.)
        else:
            threshold = tolerance_range[0]
            invalid_plan = True

    volume_difference = abs(np.sum(volume > threshold) - target_volume) / target_volume

    model_plan = volume > threshold

    return threshold, model_plan.astype(np.int32), invalid_plan, volume_difference


def generate_distance_fade_mask_with_threshold(
    binary_model_prediction: np.ndarray, threshold: float = 0.5
) -> np.ndarray:
    """Generates a fade out from a binary segmentation. Output is 1 in the segmentation and then falls off to 0."""
    if not is_binary_array(binary_model_prediction):
        raise ValueError(
            "Model prediction is not binary: {np.unique(binary_model_prediction)}"
        )

    data = np.rint(binary_model_prediction).astype(np.int32)

    # Compute distance transform on background
    distance = distance_transform_edt(data == 0)

    # Normalize distances to [0, 1] and invert: closer to mask = higher value
    max_dist = np.max(distance) if distance.max() > 0 else 1.0
    fade = (1 - (distance / max_dist)) * threshold

    fade[data == 1] = 1  # Ensure mask stays at 1
    return fade.astype(np.float32)


def generate_distance_fade_mask_for_continuous_input(
    continuous_model_prediction: np.ndarray,
) -> np.ndarray:
    """
    Is only called if there exists no sufficient amount of voxels with a recurrence probability above zero to generate a plan of equal volume to the CTV.
    Generates a fade out for continuous input values: for every voxel with recurrence probability = 0, it chooses the recurrence prob value of the closest voxel above 0,
    and then interpolates between this values and 0 depending on its distance to that voxel.
    """

    # Binarize the input
    binarized_pred = continuous_model_prediction.copy()
    binarized_pred[binarized_pred > 0] = 1
    binarized_pred[binarized_pred <= 0] = 0

    # Compute distance transform on background
    distance, closest_element = distance_transform_edt(
        binarized_pred == 0, return_indices=True
    )

    # Normalize distances to [0, 1] and invert: closer to mask = higher value
    max_dist = np.max(distance) if distance.max() > 0 else 1.0

    closest_val = continuous_model_prediction[
        closest_element[0], closest_element[1], closest_element[2]
    ]
    fade = closest_val - (distance / max_dist)

    # fade[continuous_model_prediction > 0] = continuous_model_prediction[continuous_model_prediction > 0]  # Ensure original values remain
    return fade.astype(np.float32)


def evaluate_rec_coverage(plans, gt):
    coverages = {}
    # EORTC CTV
    coverages["recurrence_coverage_standard_eortc"] = recurrence_coverage(
        gt, plans["standard_plan_eortc"]
    )
    coverages["recurrence_coverage_precision_eortc"] = recurrence_coverage(
        gt, plans["precision_plan_eortc"]
    )
    # RTOG CTV
    coverages["recurrence_coverage_standard_rtog"] = recurrence_coverage(
        gt, plans["standard_plan_rtog"]
    )
    coverages["recurrence_coverage_precision_rtog"] = recurrence_coverage(
        gt, plans["precision_plan_rtog"]
    )
    return coverages


def create_plans(ensemble_prediction, brain_mask, tumor_segmentation):
    tumor_segmentation[brain_mask == 0] = 0

    edema_count = np.sum(tumor_segmentation == TSA.EDEMA)

    core_segmentation_eortc = tumor_segmentation.copy()
    core_segmentation_rtog = tumor_segmentation.copy()

    # Make binary – EORTC: For eortc standard plan creation, only consider necrosis and enhancing tumor as tumor core
    core_segmentation_eortc[tumor_segmentation == TSA.NECROSIS] = TSB.TUMOR_CORE
    core_segmentation_eortc[
        tumor_segmentation == TSA.ADVANCING_TUMOR
    ] = (
        TSB.TUMOR_CORE
    )  # Confused the terminology here initially, meant to say enhancing tumor, not advancing tumor :)
    core_segmentation_eortc[tumor_segmentation == TSA.EDEMA] = TSB.NOT_CORE
    core_segmentation_eortc[tumor_segmentation == TSA.CAVITY] = TSB.NOT_CORE

    # Make binary – RTOG: For rtog standard plan creation, consider necrosis, enhancing tumor, and edema as tumor core
    core_segmentation_rtog[tumor_segmentation == TSA.NECROSIS] = TSB.TUMOR_CORE
    core_segmentation_rtog[
        tumor_segmentation == TSA.ADVANCING_TUMOR
    ] = (
        TSB.TUMOR_CORE
    )  # Confused the terminology here initially, meant to say enhancing tumor, not advancing tumor :)
    core_segmentation_rtog[tumor_segmentation == TSA.EDEMA] = TSB.TUMOR_CORE
    core_segmentation_rtog[tumor_segmentation == TSA.CAVITY] = TSB.NOT_CORE

    # EORTC CTV
    ctv_margin_eortc = 15  # in mm
    standard_plan_eortc = create_standard_plan(
        core_segmentation_eortc, ctv_margin_eortc
    )
    fadeout_sp_eortc = generate_distance_fade_mask_with_threshold(
        core_segmentation_eortc, threshold=0.5
    )
    standard_plan_eortc[brain_mask == 0] = 0
    standard_plan_eortc_volume = np.sum(standard_plan_eortc)

    # RTOG CTV
    ctv_margin_rtog = 20  # in mm
    standard_plan_rtog = create_standard_plan(core_segmentation_rtog, ctv_margin_rtog)
    standard_plan_rtog[brain_mask == 0] = 0
    fadeout_sp_rtog = generate_distance_fade_mask_with_threshold(
        core_segmentation_rtog, threshold=0.5
    )
    standard_plan_rtog_volume = np.sum(standard_plan_rtog)
    eortc_is_invalid = False

    # In case the standard plan volume is zero (i.e. no necrosis and enhancing tumor in preoperative scan), set it to edema volume or 1 if edema volume is also zero, to ensure that a plan can be created.
    if standard_plan_eortc_volume is None or standard_plan_eortc_volume == 0:
        print(
            f"Standard plan volume is zero/none as neither necrosis nor enhancing tumor is present in the preoperative scan."
        )
        if edema_count > 0:
            print(
                "We will therefore set the volume used for the isovolumetry constraint on the EORTC plan to be equal to the edema volume."
            )
            standard_plan_eortc_volume = edema_count
            eortc_is_invalid = True
        else:
            raise ValueError(
                "Neither necrosis, enhancing tumor, nor edema is present in the preoperative scan, which means that no plan can be created based on the provided tumor segmentation. Please check the tumor segmentation and the core definition used for it."
            )

    # Create model plans
    weight_of_new_plan = 0.2
    # EORTC CTV
    model_prediction_eortc = (
        1 - weight_of_new_plan
    ) * fadeout_sp_eortc + weight_of_new_plan * ensemble_prediction
    (
        tumor_threshold_eortc,
        model_plan_eortc,
        invalid_plan_eortc,
        volume_difference_eortc,
    ) = find_threshold(model_prediction_eortc, standard_plan_eortc_volume, brain_mask)
    if eortc_is_invalid:
        invalid_plan_eortc = True
    # RTOG CTV
    model_prediction_rtog = (
        1 - weight_of_new_plan
    ) * fadeout_sp_rtog + weight_of_new_plan * ensemble_prediction
    (
        tumor_threshold_rtog,
        model_plan_rtog,
        invalid_plan_rtog,
        volume_difference_rtog,
    ) = find_threshold(model_prediction_rtog, standard_plan_rtog_volume, brain_mask)

    # Compute coverage
    plans = {}
    plans["precision_plan_eortc"] = model_plan_eortc
    plans["standard_plan_eortc"] = standard_plan_eortc

    plans["precision_plan_rtog"] = model_plan_rtog
    plans["standard_plan_rtog"] = standard_plan_rtog

    invalid_plans = {}
    invalid_plans["invalid_plan_eortc"] = invalid_plan_eortc
    invalid_plans["invalid_plan_rtog"] = invalid_plan_rtog

    return plans, invalid_plans
