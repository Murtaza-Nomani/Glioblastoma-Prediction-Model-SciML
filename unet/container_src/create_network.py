# Standard imports
import math
import torch
from pathlib import Path
import os
import numpy as np

# Monai imports
from monai.networks.nets import UNet
from utils import load_segmentation

class BrainNet(UNet):

    def __init__(self):
        """
        Initializes the UNet model.

        """
        norm = 'instance' 
        super().__init__(
            spatial_dims=3,
            in_channels=7,
            out_channels=1,
            channels=(32, 64, 128, 256, 512, 1024),
            strides=(2, 2, 2, 2, 2),
            act=("leakyrelu", {"negative_slope": math.exp(-2), "inplace": True}),
            dropout=0.0,
            norm=norm
        )
        self.original_image_dim = [240, 240, 155]

    def forward(self, x):
        """
        Forward pass through the model.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor from the model.
        """
        outputs = self.model(x)

        return outputs

    
