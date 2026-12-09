"""
unet_wrapper.py -- U-Net baseline wrapper using segmentation_models_pytorch.

Paper reference:
  - Table 1, row "U-Net": F1=0.705, mIoU=0.764, 24.4M params
  - Fig. 6a: F1 comparison bar chart
  - Fig. 7: Qualitative comparison (column 2)
  - Tables S14-S17: Per-dataset U-Net results

Wraps smp.Unet to match FMA-ViT's interface:
  Input:  (B, 3, H, W)
  Output: (preds_dict, None, None, None)
          where preds_dict = {'mask': (B, 1, H, W)} raw logits
"""

import torch.nn as nn  # import PyTorch neural network module for base class and layers
import segmentation_models_pytorch as smp  # import segmentation_models_pytorch library for pretrained architectures


class UNetBaseline(nn.Module):  # define U-Net baseline class inheriting from nn.Module
    """U-Net with ResNet34 encoder, trained from scratch (no pretrained weights)."""

    def __init__(self, encoder_name='resnet34', in_channels=3, classes=1, **kwargs):  # constructor with configurable encoder, input channels, and output classes
        super().__init__()  # initialize the parent nn.Module class
        self.model = smp.Unet(  # instantiate a U-Net model from segmentation_models_pytorch
            encoder_name=encoder_name,  # backbone encoder architecture (default: ResNet34)
            encoder_weights=None,   # train from scratch without ImageNet pretrained weights
            in_channels=in_channels,  # number of input image channels (default: 3 for RGB)
            classes=classes,  # number of output segmentation classes (default: 1 for binary mask)
        )  # end of U-Net model construction

    def forward(self, x):  # forward pass taking input tensor x of shape (B, 3, H, W)
        logits = self.model(x)  # run input through the U-Net encoder-decoder to get raw logits (B, 1, H, W)
        preds = {'mask': logits}  # wrap logits in a dict under 'mask' key to match FMA-ViT output interface
        return preds, None, None, None  # return 4-tuple: predictions dict and three None placeholders for API compatibility
