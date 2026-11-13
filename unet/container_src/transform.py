# Imports from monai
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    ToTensord,
    DivisiblePadd,
)


class InferenceTransform:
    def __init__(self):
        self.transform_with_label = Compose(
            [
                LoadImaged(keys=["images", "label"]),
                EnsureChannelFirstd(keys=["images", "label"]),
                ToTensord(keys=["images", "label"]),
                DivisiblePadd(
                    keys=["images", "label"], k=32, method="symmetric"
                ),  # Necessary to ensure there is no dimension mismatch in skip connections (input dimension 3 with 155 is problematic otherwise)
            ]
        )

        self.transform_without_label = Compose(
            [
                LoadImaged(keys=["images"]),
                EnsureChannelFirstd(keys=["images"]),
                ToTensord(keys=["images"]),
                DivisiblePadd(
                    keys=["images"], k=32, method="symmetric"
                ),  # Necessary to ensure there is no dimension mismatch in skip connections (input dimension 3 with 155 is problematic otherwise)
            ]
        )
