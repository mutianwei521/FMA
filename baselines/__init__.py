"""
Baseline Model Registry

Paper reference:
  - Table 1: All 10 baseline methods vs FMA-ViT
  - Section "Comparison with existing methods"

Registers 7 baseline models into timm's model registry:
  - unet_crack: U-Net (Ronneberger et al., 2015) - 24.4M params
  - deeplabv3p_crack: DeepLabV3+ (Chen et al., 2018) - 26.7M params
  - segformer_crack: SegFormer-B1 (Xie et al., NeurIPS 2021)
  - swinunet_crack: Swin-UNet (Cao et al., ECCV 2022)
  - crackformer2: CrackFormer-II (Liu et al., 2023) - 18.1M params
  - sfian_crack: SFIAN (Cheng et al., IEEE T-ITS, 2024) - 23.8M params
  - dtrcnet_crack: DTrC-Net (Li et al., 2023) - 35.2M params

3 additional baselines (VM-UNet, SAM-Adapter, EfficientViT) are in baseline_models.py.
"""

from timm.models.registry import register_model  # Import the timm model registration decorator

from .unet_wrapper import UNetBaseline  # Import U-Net baseline wrapper class
from .deeplabv3p_wrapper import DeepLabV3PBaseline  # Import DeepLabV3+ baseline wrapper class
from .segformer_wrapper import SegFormerBaseline  # Import SegFormer baseline wrapper class
from .swinunet_wrapper import SwinUNetBaseline  # Import Swin-UNet baseline wrapper class
from .crackformer_wrapper import CrackFormerBaseline  # Import CrackFormer baseline wrapper class
from .sfian_wrapper import SFIANBaseline  # Import SFIAN baseline wrapper class
from .dtrcnet_wrapper import DTrCNetBaseline  # Import DTrC-Net baseline wrapper class


@register_model  # Register this factory function in the timm model registry
def unet_crack(pretrained=False, **kwargs):  # Factory for U-Net crack segmentation model
    return UNetBaseline(encoder_name='resnet34', **kwargs)  # Instantiate U-Net with ResNet-34 encoder

@register_model  # Register this factory function in the timm model registry
def deeplabv3p_crack(pretrained=False, **kwargs):  # Factory for DeepLabV3+ crack segmentation model
    return DeepLabV3PBaseline(encoder_name='resnet50', **kwargs)  # Instantiate DeepLabV3+ with ResNet-50 encoder

@register_model  # Register this factory function in the timm model registry
def segformer_crack(pretrained=False, **kwargs):  # Factory for SegFormer crack segmentation model
    return SegFormerBaseline(**kwargs)  # Instantiate SegFormer with default settings

@register_model  # Register this factory function in the timm model registry
def swinunet_crack(pretrained=False, **kwargs):  # Factory for Swin-UNet crack segmentation model
    return SwinUNetBaseline(**kwargs)  # Instantiate Swin-UNet with default settings

@register_model  # Register this factory function in the timm model registry
def crackformer2(pretrained=False, **kwargs):  # Factory for CrackFormer-II crack segmentation model
    return CrackFormerBaseline(**kwargs)  # Instantiate CrackFormer with default settings

@register_model  # Register this factory function in the timm model registry
def sfian_crack(pretrained=False, **kwargs):  # Factory for SFIAN crack segmentation model
    return SFIANBaseline(**kwargs)  # Instantiate SFIAN with default settings

@register_model  # Register this factory function in the timm model registry
def dtrcnet_crack(pretrained=False, **kwargs):  # Factory for DTrC-Net crack segmentation model
    return DTrCNetBaseline(**kwargs)  # Instantiate DTrC-Net with default settings
