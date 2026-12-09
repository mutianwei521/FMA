"""
deeplabv3p_wrapper.py -- DeepLabV3+ baseline wrapper using segmentation_models_pytorch.

Paper reference:
  - Table 1, row "DeepLabV3+": F1=0.707, mIoU=0.765, 26.7M params
  - Fig. 6a: F1 comparison bar chart
  - Fig. 7: Qualitative comparison
  - Tables S14-S17: Per-dataset DeepLabV3+ results

Wraps smp.DeepLabV3Plus to match FMA-ViT's interface:
  Input:  (B, 3, H, W)
  Output: (preds_dict, None, None, None)
          where preds_dict = {'mask': (B, 1, H, W)} raw logits
"""

import torch.nn as nn  # import PyTorch neural network module for base class and layers
import segmentation_models_pytorch as smp  # import segmentation_models_pytorch library for pretrained architectures


class DeepLabV3PBaseline(nn.Module):  # define DeepLabV3+ baseline wrapper class inheriting from nn.Module
    """DeepLabV3+ with ResNet50 encoder, trained from scratch (no pretrained weights)."""

    def __init__(self, encoder_name='resnet50', in_channels=3, classes=1, **kwargs):  # constructor with configurable encoder, input channels, and output classes
        super().__init__()  # initialize the parent nn.Module class
        self.model = smp.DeepLabV3Plus(  # instantiate the DeepLabV3+ segmentation model from smp
            encoder_name=encoder_name,  # backbone encoder architecture (default: ResNet50)
            encoder_weights=None,   # train from scratch without ImageNet pretrained weights
            in_channels=in_channels,  # number of input image channels (default: 3 for RGB)
            classes=classes,  # number of output segmentation classes (default: 1 for binary mask)
        )  # end of DeepLabV3Plus model construction

    def forward(self, x):  # forward pass taking input tensor x of shape (B, 3, H, W)
        logits = self.model(x)  # run input through the encoder-decoder to get raw logits (B, 1, H, W)
        preds = {'mask': logits}  # wrap logits in a dict under 'mask' key to match FMA-ViT output format
        return preds, None, None, None  # return 4-tuple: predictions dict and three None placeholders for API compatibility
