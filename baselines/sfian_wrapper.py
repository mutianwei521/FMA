"""  # opening docstring for module
sfian_wrapper.py - SFIAN baseline (self-contained implementation).

SFIAN: Selective Feature Fusion and Irregular-Aware Network for
Pavement Crack Detection (Cheng et al., IEEE T-ITS, 2024)

Paper reference:
  - Table 1, row "SFIAN": F1=0.709, mIoU=0.766, 23.8M params
  - Fig. 6a: F1 comparison bar chart (crack-specific method)
  - Tables S14-S17: Per-dataset SFIAN results

Architecture:
  - Multi-scale CNN encoder
  - Selective Feature Fusion (SFF) modules
  - Irregular-Aware Module (IAM) for modeling irregular crack shapes
  - Progressive decoder with multi-scale supervision

Wraps to match FMA-ViT's interface:
  Input:  (B, 3, H, W)
  Output: (preds_dict, None, None, None)
"""  # closing docstring for module

import torch  # PyTorch core tensor library
import torch.nn as nn  # neural network modules and layers
import torch.nn.functional as F  # functional API for activations, interpolation, etc.


# ──────────────────────────────────────────────────────────────
# Basic building blocks
# ──────────────────────────────────────────────────────────────

class ConvBnRelu(nn.Module):  # reusable conv-batchnorm-relu building block
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, dilation=1, groups=1):  # constructor with full conv params
        super().__init__()  # initialize parent nn.Module
        padding = (kernel_size + 2 * (dilation - 1)) // 2  # compute padding to preserve spatial dims
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding,  # 2D convolution layer
                              dilation=dilation, groups=groups, bias=False)  # dilation and groups for flexibility
        self.bn = nn.BatchNorm2d(out_ch)  # batch normalization
        self.relu = nn.ReLU(inplace=True)  # ReLU activation

    def forward(self, x):  # forward pass: conv -> bn -> relu
        return self.relu(self.bn(self.conv(x)))  # apply conv, batch norm, then ReLU sequentially


class ResidualBlock(nn.Module):  # residual block with two convolutions
    def __init__(self, ch):  # constructor with channel count (input == output)
        super().__init__()  # initialize parent nn.Module
        self.conv1 = ConvBnRelu(ch, ch, 3)  # first 3x3 conv-bn-relu
        self.conv2 = nn.Sequential(  # second conv-bn without ReLU (added after residual)
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False),  # 3x3 conv preserving dims
            nn.BatchNorm2d(ch),  # batch normalization
        )  # end of conv2 sequential
        self.relu = nn.ReLU(inplace=True)  # ReLU applied after residual addition

    def forward(self, x):  # forward pass with residual connection
        return self.relu(x + self.conv2(self.conv1(x)))  # add input to conv output, then ReLU


# ──────────────────────────────────────────────────────────────
# Multi-Scale Encoder
# ──────────────────────────────────────────────────────────────

class MultiScaleEncoder(nn.Module):  # 4-stage CNN encoder with progressive downsampling
    """4-stage CNN encoder with progressive downsampling."""  # docstring
    def __init__(self, dims=[64, 128, 256, 512]):  # constructor with channel dims per stage
        super().__init__()  # initialize parent nn.Module
        self.stem = nn.Sequential(  # initial stem for spatial reduction
            ConvBnRelu(3, dims[0], 7, stride=2),  # 7x7 conv, stride 2, from RGB to dims[0]
            ConvBnRelu(dims[0], dims[0], 3),  # 3x3 conv for further feature extraction
            nn.MaxPool2d(2, 2),  # 2x2 max pool, total /4 reduction
        )  # end of stem sequential
        self.stage1 = nn.Sequential(ResidualBlock(dims[0]), ResidualBlock(dims[0]))  # stage 1: two res blocks at /4
        self.down1 = nn.Sequential(ConvBnRelu(dims[0], dims[1], 3, stride=2))  # downsample /4 -> /8
        self.stage2 = nn.Sequential(ResidualBlock(dims[1]), ResidualBlock(dims[1]))  # stage 2: two res blocks at /8
        self.down2 = nn.Sequential(ConvBnRelu(dims[1], dims[2], 3, stride=2))  # downsample /8 -> /16
        self.stage3 = nn.Sequential(ResidualBlock(dims[2]), ResidualBlock(dims[2]))  # stage 3: two res blocks at /16
        self.down3 = nn.Sequential(ConvBnRelu(dims[2], dims[3], 3, stride=2))  # downsample /16 -> /32
        self.stage4 = nn.Sequential(ResidualBlock(dims[3]), ResidualBlock(dims[3]))  # stage 4: two res blocks at /32

    def forward(self, x):  # forward pass through all encoder stages
        x = self.stem(x)       # /4  # apply stem for initial downsampling
        f1 = self.stage1(x)    # /4  # stage 1 features at 1/4 resolution
        f2 = self.stage2(self.down1(f1))   # /8  # downsample then stage 2 features at 1/8
        f3 = self.stage3(self.down2(f2))   # /16  # downsample then stage 3 features at 1/16
        f4 = self.stage4(self.down3(f3))   # /32  # downsample then stage 4 features at 1/32
        return [f1, f2, f3, f4]  # return multi-scale feature list


# ──────────────────────────────────────────────────────────────
# Selective Feature Fusion (SFF) Module
# ──────────────────────────────────────────────────────────────

class SelectiveFeatureFusion(nn.Module):  # selectively fuses multi-scale features via channel gating
    """
    Selectively fuses features from different scales using
    channel-wise attention gating.
    """  # docstring
    def __init__(self, in_ch, out_ch):  # constructor with input and output channel dimensions
        super().__init__()  # initialize parent nn.Module
        self.align = nn.Conv2d(in_ch, out_ch, 1, bias=False)  # 1x1 conv to align channel dims of high-level features
        self.conv = nn.Sequential(  # conv block for fusing concatenated features
            ConvBnRelu(out_ch * 2, out_ch, 3),  # 3x3 conv reducing concatenated channels
            ConvBnRelu(out_ch, out_ch, 3),  # second 3x3 conv for refinement
        )  # end of fusion conv sequential
        # Attention gate
        self.gate = nn.Sequential(  # channel attention gating mechanism
            nn.AdaptiveAvgPool2d(1),  # global average pooling to (B, C, 1, 1)
            nn.Flatten(),  # flatten to (B, C)
            nn.Linear(out_ch, out_ch // 4),  # squeeze: reduce channels by 4x
            nn.ReLU(inplace=True),  # ReLU activation
            nn.Linear(out_ch // 4, out_ch),  # excite: restore channels
            nn.Sigmoid(),  # sigmoid to produce gate values in [0,1]
        )  # end of attention gate sequential

    def forward(self, high_feat, low_feat):  # forward pass fusing high-level and low-level features
        """
        high_feat: smaller spatial, more semantic (e.g., /16)
        low_feat:  larger spatial, more detail (e.g., /8)
        """  # docstring for forward method
        # Upsample high-level feature
        high_up = F.interpolate(high_feat, size=low_feat.shape[2:],  # upsample high-level to match low-level spatial size
                                mode='bilinear', align_corners=False)  # bilinear interpolation
        high_up = self.align(high_up)  # align channels of upsampled high-level features
        # Concatenate and fuse
        fused = self.conv(torch.cat([high_up, low_feat], dim=1))  # concatenate along channel dim and fuse
        # Selective attention
        gate = self.gate(fused).unsqueeze(-1).unsqueeze(-1)  # compute channel gate weights, reshape to (B, C, 1, 1)
        return fused * gate  # apply selective gating to fused features


# ──────────────────────────────────────────────────────────────
# Irregular-Aware Module (IAM)
# ──────────────────────────────────────────────────────────────

class IrregularAwareModule(nn.Module):  # models irregular crack topology via dilated and directional convs
    """
    Models irregular crack topology using multi-scale dilated convolutions
    and directional features.
    """  # docstring
    def __init__(self, dim):  # constructor with feature channel dimension
        super().__init__()  # initialize parent nn.Module
        # Multi-scale dilated convolutions to capture cracks of varying widths
        self.dil1 = ConvBnRelu(dim, dim // 4, 3, dilation=1)  # 3x3 conv with dilation=1 (standard)
        self.dil2 = ConvBnRelu(dim, dim // 4, 3, dilation=2)  # 3x3 conv with dilation=2 (wider receptive field)
        self.dil3 = ConvBnRelu(dim, dim // 4, 3, dilation=4)  # 3x3 conv with dilation=4 (even wider)
        self.dil4 = ConvBnRelu(dim, dim // 4, 3, dilation=8)  # 3x3 conv with dilation=8 (widest receptive field)

        # Directional convolutions (horizontal + vertical kernels)
        self.h_conv = nn.Conv2d(dim, dim // 2, (1, 7), padding=(0, 3), bias=False)  # horizontal 1x7 conv for horizontal cracks
        self.v_conv = nn.Conv2d(dim, dim // 2, (7, 1), padding=(3, 0), bias=False)  # vertical 7x1 conv for vertical cracks
        self.dir_bn = nn.BatchNorm2d(dim)  # batch norm for concatenated directional features
        self.dir_relu = nn.ReLU(inplace=True)  # ReLU for directional features

        # Fusion
        self.fuse = nn.Sequential(  # fusion block combining dilated and directional features
            ConvBnRelu(dim * 2, dim, 1),  # 1x1 conv to reduce from 2*dim to dim
            ConvBnRelu(dim, dim, 3),  # 3x3 conv for spatial refinement
        )  # end of fusion sequential

    def forward(self, x):  # forward pass combining multi-scale dilated and directional features
        # Multi-scale dilated features
        d = torch.cat([self.dil1(x), self.dil2(x), self.dil3(x), self.dil4(x)], dim=1)  # concatenate 4 dilated outputs along channel dim

        # Directional features
        h = self.h_conv(x)  # extract horizontal directional features
        v = self.v_conv(x)  # extract vertical directional features
        dir_feat = self.dir_relu(self.dir_bn(torch.cat([h, v], dim=1)))  # concatenate, normalize, and activate directional features

        # Combine
        combined = torch.cat([d, dir_feat], dim=1)  # concatenate dilated and directional features
        return self.fuse(combined) + x  # residual  # fuse combined features and add residual connection


# ──────────────────────────────────────────────────────────────
# Decoder
# ──────────────────────────────────────────────────────────────

class SFIANDecoder(nn.Module):  # decoder using SFF modules and IAM for top-down feature refinement
    def __init__(self, dims=[64, 128, 256, 512], num_classes=1):  # constructor with channel dims and class count
        super().__init__()  # initialize parent nn.Module
        # SFF modules (top-down)
        self.sff3 = SelectiveFeatureFusion(dims[3], dims[2])  # SFF fusing /32 into /16
        self.sff2 = SelectiveFeatureFusion(dims[2], dims[1])  # SFF fusing /16 into /8
        self.sff1 = SelectiveFeatureFusion(dims[1], dims[0])  # SFF fusing /8 into /4

        # IAM at bottleneck
        self.iam = IrregularAwareModule(dims[3])  # irregular-aware module at deepest scale

        # Final upsampling
        self.final = nn.Sequential(  # final prediction head
            ConvBnRelu(dims[0], dims[0], 3),  # 3x3 conv for feature refinement
            nn.Conv2d(dims[0], num_classes, 1),  # 1x1 classification head
        )  # end of final sequential

    def forward(self, features, target_size):  # forward pass with encoder features and target output size
        f1, f2, f3, f4 = features  # unpack multi-scale encoder features

        # Apply IAM at bottleneck
        f4 = self.iam(f4)  # refine deepest features with irregular-aware module

        # Top-down path with SFF
        p3 = self.sff3(f4, f3)  # fuse /32 features into /16 scale
        p2 = self.sff2(p3, f2)  # fuse /16 features into /8 scale
        p1 = self.sff1(p2, f1)  # fuse /8 features into /4 scale

        # Final prediction
        out = self.final(p1)  # apply classification head on /4 features
        out = F.interpolate(out, size=target_size, mode='bilinear', align_corners=False)  # upsample to original resolution
        return out  # return segmentation logits


# ──────────────────────────────────────────────────────────────
# SFIAN Full Model
# ──────────────────────────────────────────────────────────────

class SFIAN(nn.Module):  # complete SFIAN segmentation network
    def __init__(self, dims=[64, 128, 256, 512], num_classes=1):  # constructor with channel dims and class count
        super().__init__()  # initialize parent nn.Module
        self.encoder = MultiScaleEncoder(dims)  # multi-scale CNN encoder
        self.decoder = SFIANDecoder(dims, num_classes)  # decoder with SFF and IAM
        self.apply(self._init_weights)  # apply custom weight initialization

    def _init_weights(self, m):  # custom weight initializer for all submodules
        if isinstance(m, nn.Linear):  # initialize linear layers
            nn.init.trunc_normal_(m.weight, std=0.02)  # truncated normal for linear weights
            if m.bias is not None:  # if bias exists
                nn.init.zeros_(m.bias)  # zero-initialize bias
        elif isinstance(m, nn.Conv2d):  # initialize convolutional layers
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')  # He initialization for conv weights
            if m.bias is not None:  # if bias exists
                nn.init.zeros_(m.bias)  # zero-initialize bias
        elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):  # initialize normalization layers
            nn.init.ones_(m.weight)  # set weight (gamma) to 1
            nn.init.zeros_(m.bias)  # set bias (beta) to 0

    def forward(self, x):  # forward pass of the full SFIAN model
        target_size = x.shape[2:]  # save original spatial dimensions as target
        features = self.encoder(x)  # extract multi-scale encoder features
        logits = self.decoder(features, target_size)  # decode features to segmentation logits
        return logits  # return segmentation logits


class SFIANBaseline(nn.Module):  # wrapper class matching the FMA-ViT interface
    """SFIAN wrapper matching FMA-ViT interface."""  # docstring
    def __init__(self, num_classes=1, **kwargs):  # constructor accepting num_classes and extra kwargs
        super().__init__()  # initialize parent nn.Module
        self.model = SFIAN(dims=[64, 128, 256, 512], num_classes=num_classes)  # instantiate the SFIAN model

    def forward(self, x):  # forward pass wrapping SFIAN output
        logits = self.model(x)  # run input through SFIAN
        preds = {'mask': logits}  # wrap logits in dict with 'mask' key
        return preds, None, None, None  # return 4-tuple matching FMA-ViT interface
