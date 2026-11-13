from enum import IntEnum


class Anatomy_Segmentation(IntEnum):
    BACKGROUND = 0
    WHITE_MATTER = 1
    GRAY_MATTER = 2
    CSF = 3


class Tumor_Segmentation_All(IntEnum):
    BACKGROUND = 0
    NECROSIS = 1
    EDEMA = 2
    ADVANCING_TUMOR = 3
    CAVITY = 4


class Tumor_Segmentation_Binary(IntEnum):
    TUMOR_CORE = 1
    NOT_CORE = 0
