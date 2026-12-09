"""  # opening docstring for module
crackformer_wrapper.py - CrackFormer-II baseline (self-contained implementation).

CrackFormer-II: Transformer-based crack detection (Liu et al., 2023)

Paper reference:
  - Table 1, row "CrackFormer-II": F1=0.710, mIoU=0.767, 18.1M params
  - Fig. 6a: F1 comparison bar chart (crack-specific method)
  - Fig. 7: Qualitative comparison
  - Tables S14-S17: Per-dataset CrackFormer-II results

Architecture:
  - Multi-scale encoder with crack-specific attention modules
  - Self-attention blocks designed for thin, elongated structures
  - Multi-scale decoder with deep supervision

Wraps to match FMA-ViT's interface:
  Input:  (B, 3, H, W)
  Output: (preds_dict, None, None, None)
"""  # closing docstring for module

import torch  # PyTorch core tensor library
import torch.nn as nn  # neural network modules and layers
import torch.nn.functional as F  # functional API for activations, interpolation, etc.


# ──────────────────────────────────────────────────────────────
# Crack-Aware Attention Module
# ──────────────────────────────────────────────────────────────

class CrackAttention(nn.Module):  # attention module tailored for elongated crack structures
    """Attention module designed for elongated crack structures.
    Uses strip-shaped pooling (horizontal + vertical) to capture
    directional context."""  # docstring
    def __init__(self, dim):  # constructor with feature channel dimension
        super().__init__()  # initialize parent nn.Module
        # Horizontal strip pooling
        self.h_pool = nn.AdaptiveAvgPool2d((1, None))  # pool height to 1, keep width (horizontal strip)
        self.h_conv = nn.Sequential(  # conv block for horizontal attention
            nn.Conv2d(dim, dim // 4, 1, bias=False),  # 1x1 squeeze conv reducing channels by 4x
            nn.BatchNorm2d(dim // 4),  # batch norm on squeezed features
            nn.ReLU(inplace=True),  # ReLU activation
            nn.Conv2d(dim // 4, dim, 1, bias=False),  # 1x1 excite conv restoring channels
        )  # end of horizontal conv sequential
        # Vertical strip pooling
        self.v_pool = nn.AdaptiveAvgPool2d((None, 1))  # pool width to 1, keep height (vertical strip)
        self.v_conv = nn.Sequential(  # conv block for vertical attention
            nn.Conv2d(dim, dim // 4, 1, bias=False),  # 1x1 squeeze conv reducing channels by 4x
            nn.BatchNorm2d(dim // 4),  # batch norm on squeezed features
            nn.ReLU(inplace=True),  # ReLU activation
            nn.Conv2d(dim // 4, dim, 1, bias=False),  # 1x1 excite conv restoring channels
        )  # end of vertical conv sequential
        self.sigmoid = nn.Sigmoid()  # sigmoid to produce attention weights in [0,1]

    def forward(self, x):  # forward pass computing directional attention
        # Horizontal attention
        h = self.h_pool(x)  # (B, C, 1, W)  # pool along height for horizontal context
        h = self.h_conv(h)  # (B, C, 1, W)  # transform horizontal strip features
        # Vertical attention
        v = self.v_pool(x)  # (B, C, H, 1)  # pool along width for vertical context
        v = self.v_conv(v)  # (B, C, H, 1)  # transform vertical strip features
        # Combine
        attn = self.sigmoid(h + v)  # combine horizontal and vertical via broadcasting, then sigmoid
        return x * attn  # element-wise multiply input by attention weights


# ──────────────────────────────────────────────────────────────
# Encoder Block
# ──────────────────────────────────────────────────────────────

class EncoderBlock(nn.Module):  # encoder block with crack-aware attention and residual connection
    def __init__(self, in_ch, out_ch, stride=1):  # constructor with input/output channels and stride
        super().__init__()  # initialize parent nn.Module
        self.conv1 = nn.Sequential(  # first conv-bn-relu group
            nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False),  # 3x3 conv, may downsample via stride
            nn.BatchNorm2d(out_ch),  # batch normalization
            nn.ReLU(inplace=True),  # ReLU activation
        )  # end of conv1 sequential
        self.conv2 = nn.Sequential(  # second conv-bn group (no ReLU, added after residual)
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),  # 3x3 conv, stride=1
            nn.BatchNorm2d(out_ch),  # batch normalization
        )  # end of conv2 sequential
        self.crack_attn = CrackAttention(out_ch)  # crack-aware attention applied after conv2
        self.relu = nn.ReLU(inplace=True)  # final ReLU after residual addition
        self.downsample = None  # identity shortcut by default
        if stride != 1 or in_ch != out_ch:  # need projection if dims change
            self.downsample = nn.Sequential(  # 1x1 conv shortcut for dimension matching
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),  # 1x1 projection conv
                nn.BatchNorm2d(out_ch),  # batch normalization on shortcut
            )  # end of downsample sequential

    def forward(self, x):  # forward pass of the encoder block
        identity = x  # save input for residual connection
        out = self.conv1(x)  # apply first conv-bn-relu
        out = self.conv2(out)  # apply second conv-bn
        out = self.crack_attn(out)  # apply crack-aware attention
        if self.downsample is not None:  # if shortcut projection exists
            identity = self.downsample(x)  # project input to match output dims
        out += identity  # add residual connection
        return self.relu(out)  # apply final ReLU and return


# ──────────────────────────────────────────────────────────────
# Self-Attention Block (simplified Transformer block)
# ──────────────────────────────────────────────────────────────

class SelfAttentionBlock(nn.Module):  # spatial self-attention block for long-range dependencies
    """Spatial self-attention for capturing long-range crack connectivity."""  # docstring
    def __init__(self, dim, num_heads=4):  # constructor with feature dim and number of heads
        super().__init__()  # initialize parent nn.Module
        self.norm = nn.LayerNorm(dim)  # pre-attention layer normalization
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)  # multi-head self-attention module
        self.norm2 = nn.LayerNorm(dim)  # pre-FFN layer normalization
        self.ffn = nn.Sequential(  # feed-forward network after attention
            nn.Linear(dim, dim * 4), nn.GELU(),  # expand with GELU activation
            nn.Linear(dim * 4, dim),  # project back to original dim
        )  # end of FFN sequential

    def forward(self, x):  # forward pass of the self-attention block
        B, C, H, W = x.shape  # extract tensor dimensions
        x_flat = x.flatten(2).transpose(1, 2)  # (B, N, C)  # flatten spatial dims to token sequence
        x_norm = self.norm(x_flat)  # apply pre-attention normalization
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)  # compute self-attention (Q=K=V)
        x_flat = x_flat + attn_out  # residual connection after attention
        x_flat = x_flat + self.ffn(self.norm2(x_flat))  # residual connection after FFN
        return x_flat.transpose(1, 2).reshape(B, C, H, W)  # reshape tokens back to (B, C, H, W)


# ──────────────────────────────────────────────────────────────
# Decoder Block
# ──────────────────────────────────────────────────────────────

class DecoderBlock(nn.Module):  # decoder block with upsampling and skip connection
    def __init__(self, in_ch, skip_ch, out_ch):  # constructor with input, skip, and output channels
        super().__init__()  # initialize parent nn.Module
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, 2)  # 2x upsample via transposed convolution
        self.conv = nn.Sequential(  # conv block after skip concatenation
            nn.Conv2d(out_ch + skip_ch, out_ch, 3, 1, 1, bias=False),  # 3x3 conv on concatenated features
            nn.BatchNorm2d(out_ch),  # batch normalization
            nn.ReLU(inplace=True),  # ReLU activation
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),  # second 3x3 conv for refinement
            nn.BatchNorm2d(out_ch),  # batch normalization
            nn.ReLU(inplace=True),  # ReLU activation
        )  # end of decoder conv sequential

    def forward(self, x, skip):  # forward pass with skip connection
        x = self.up(x)  # upsample the input feature map by 2x
        if x.shape[2:] != skip.shape[2:]:  # handle potential spatial size mismatch
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)  # resize to match skip
        x = torch.cat([x, skip], dim=1)  # concatenate upsampled features with skip connection
        return self.conv(x)  # apply conv block and return


# ──────────────────────────────────────────────────────────────
# CrackFormer-II Full Model
# ──────────────────────────────────────────────────────────────

class CrackFormerII(nn.Module):  # complete CrackFormer-II segmentation network
    def __init__(self, dims=[64, 128, 256, 512], num_classes=1):  # constructor with channel dims and class count
        super().__init__()  # initialize parent nn.Module
        # Stem
        self.stem = nn.Sequential(  # initial stem for spatial reduction
            nn.Conv2d(3, dims[0], 7, 2, 3, bias=False),  # 7x7 conv, stride 2, from RGB to dims[0]
            nn.BatchNorm2d(dims[0]),  # batch normalization after stem conv
            nn.ReLU(inplace=True),  # ReLU activation
            nn.MaxPool2d(3, 2, 1),  # 3x3 max pool, stride 2, total /4 reduction
        )  # end of stem sequential

        # Encoder stages with crack-aware attention
        self.enc1 = nn.Sequential(EncoderBlock(dims[0], dims[0]), EncoderBlock(dims[0], dims[0]))  # stage 1: two blocks at /4
        self.enc2 = nn.Sequential(EncoderBlock(dims[0], dims[1], stride=2), EncoderBlock(dims[1], dims[1]))  # stage 2: downsample to /8
        self.enc3 = nn.Sequential(EncoderBlock(dims[1], dims[2], stride=2), EncoderBlock(dims[2], dims[2]))  # stage 3: downsample to /16
        self.enc4 = nn.Sequential(EncoderBlock(dims[2], dims[3], stride=2), EncoderBlock(dims[3], dims[3]))  # stage 4: downsample to /32

        # Self-attention at bottleneck
        self.bottleneck_attn = SelfAttentionBlock(dims[3], num_heads=8)  # transformer attention at deepest scale

        # Decoder
        self.dec3 = DecoderBlock(dims[3], dims[2], dims[2])  # decoder block: /32 -> /16 with enc3 skip
        self.dec2 = DecoderBlock(dims[2], dims[1], dims[1])  # decoder block: /16 -> /8 with enc2 skip
        self.dec1 = DecoderBlock(dims[1], dims[0], dims[0])  # decoder block: /8 -> /4 with enc1 skip

        # Final head
        self.final = nn.Sequential(  # final upsampling and classification head
            nn.ConvTranspose2d(dims[0], 32, 4, 4),  # 4x transposed conv upsample from /4 to full
            nn.BatchNorm2d(32),  # batch normalization
            nn.ReLU(inplace=True),  # ReLU activation
            nn.Conv2d(32, num_classes, 1),  # 1x1 classification head
        )  # end of final head sequential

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

    def forward(self, x):  # forward pass of the full CrackFormer-II model
        H_orig, W_orig = x.shape[2:]  # save original spatial dimensions for final resize

        x = self.stem(x)  # apply stem for initial feature extraction and 4x downsampling
        e1 = self.enc1(x)  # encoder stage 1 features at /4
        e2 = self.enc2(e1)  # encoder stage 2 features at /8
        e3 = self.enc3(e2)  # encoder stage 3 features at /16
        e4 = self.enc4(e3)  # encoder stage 4 features at /32

        # Bottleneck self-attention
        e4 = self.bottleneck_attn(e4)  # apply transformer self-attention at bottleneck

        # Decode
        d3 = self.dec3(e4, e3)  # decode /32 -> /16 with enc3 skip
        d2 = self.dec2(d3, e2)  # decode /16 -> /8 with enc2 skip
        d1 = self.dec1(d2, e1)  # decode /8 -> /4 with enc1 skip

        out = self.final(d1)  # apply final upsample and classification head
        if out.shape[2:] != (H_orig, W_orig):  # if output size doesn't match input
            out = F.interpolate(out, size=(H_orig, W_orig), mode='bilinear', align_corners=False)  # resize to exact input dims
        return out  # return segmentation logits


class CrackFormerBaseline(nn.Module):  # wrapper class matching the FMA-ViT interface
    """CrackFormer-II wrapper matching FMA-ViT interface."""  # docstring
    def __init__(self, num_classes=1, **kwargs):  # constructor accepting num_classes and extra kwargs
        super().__init__()  # initialize parent nn.Module
        self.model = CrackFormerII(dims=[64, 128, 256, 512], num_classes=num_classes)  # instantiate the CrackFormer-II model

    def forward(self, x):  # forward pass wrapping CrackFormer-II output
        logits = self.model(x)  # run input through CrackFormer-II
        preds = {'mask': logits}  # wrap logits in dict with 'mask' key
        return preds, None, None, None  # return 4-tuple matching FMA-ViT interface
