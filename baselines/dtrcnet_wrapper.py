"""  # opening docstring for module
dtrcnet_wrapper.py - DTrC-Net baseline (self-contained implementation).

DTrC-Net: A crack-segmentation algorithm fusing Transformers and
Convolutional neural networks for complex detection scenarios
(Xiang et al., Automation in Construction, 2023)

Paper reference:
  - Table 1, row "DTrC-Net": F1=0.708, mIoU=0.765, 35.2M params
  - Fig. 6a: F1 comparison bar chart (crack-specific method)
  - Tables S14-S17: Per-dataset DTrC-Net results

Architecture:
  - Dual-encoder: CNN encoder (ResNet-like) + Transformer encoder
  - Feature Fusion Module (FFM) at each scale
  - Residual Path Module (RPM) between encoder and decoder
  - Standard decoder with skip connections

Wraps to match FMA-ViT's interface:
  Input:  (B, 3, H, W)
  Output: (preds_dict, None, None, None)
"""  # closing docstring for module

import math  # math utilities (unused but kept for compatibility)
import torch  # PyTorch core tensor library
import torch.nn as nn  # neural network modules and layers
import torch.nn.functional as F  # functional API for activations, interpolation, etc.


# ──────────────────────────────────────────────────────────────
# CNN Encoder (lightweight ResNet-style)
# ──────────────────────────────────────────────────────────────

class ResBlock(nn.Module):  # residual block used in the CNN encoder
    def __init__(self, in_ch, out_ch, stride=1):  # constructor with input/output channels and optional stride
        super().__init__()  # initialize parent nn.Module
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)  # first 3x3 conv, may downsample via stride
        self.bn1 = nn.BatchNorm2d(out_ch)  # batch normalization after first conv
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)  # second 3x3 conv, stride=1
        self.bn2 = nn.BatchNorm2d(out_ch)  # batch normalization after second conv
        self.relu = nn.ReLU(inplace=True)  # ReLU activation shared across the block
        self.downsample = None  # identity shortcut by default
        if stride != 1 or in_ch != out_ch:  # need projection if spatial or channel dims change
            self.downsample = nn.Sequential(  # 1x1 conv shortcut for dimension matching
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),  # 1x1 projection conv
                nn.BatchNorm2d(out_ch),  # batch norm on the shortcut path
            )  # end of downsample sequential

    def forward(self, x):  # forward pass of the residual block
        identity = x  # save input for skip connection
        out = self.relu(self.bn1(self.conv1(x)))  # conv1 -> bn1 -> relu
        out = self.bn2(self.conv2(out))  # conv2 -> bn2 (no relu yet)
        if self.downsample is not None:  # if shortcut projection exists
            identity = self.downsample(x)  # project input to match output dimensions
        out += identity  # add residual connection
        return self.relu(out)  # final ReLU and return


class CNNEncoder(nn.Module):  # multi-stage CNN encoder producing 4 feature scales
    def __init__(self, dims=[64, 128, 256, 512]):  # constructor with channel dims per stage
        super().__init__()  # initialize parent nn.Module
        self.stem = nn.Sequential(  # initial stem for spatial reduction
            nn.Conv2d(3, dims[0], 7, 2, 3, bias=False),  # 7x7 conv, stride 2, from RGB to dims[0]
            nn.BatchNorm2d(dims[0]),  # batch norm after stem conv
            nn.ReLU(inplace=True),  # ReLU activation
            nn.MaxPool2d(3, 2, 1),  # 3x3 max pool, stride 2, total /4 reduction
        )  # end of stem sequential
        self.stage1 = nn.Sequential(ResBlock(dims[0], dims[0]), ResBlock(dims[0], dims[0]))  # stage 1: two res blocks at /4
        self.stage2 = nn.Sequential(ResBlock(dims[0], dims[1], stride=2), ResBlock(dims[1], dims[1]))  # stage 2: downsample to /8
        self.stage3 = nn.Sequential(ResBlock(dims[1], dims[2], stride=2), ResBlock(dims[2], dims[2]))  # stage 3: downsample to /16
        self.stage4 = nn.Sequential(ResBlock(dims[2], dims[3], stride=2), ResBlock(dims[3], dims[3]))  # stage 4: downsample to /32

    def forward(self, x):  # forward pass through all encoder stages
        x = self.stem(x)       # /4  # apply stem for initial feature extraction and downsampling
        f1 = self.stage1(x)    # /4  # stage 1 features at 1/4 resolution
        f2 = self.stage2(f1)   # /8  # stage 2 features at 1/8 resolution
        f3 = self.stage3(f2)   # /16  # stage 3 features at 1/16 resolution
        f4 = self.stage4(f3)   # /32  # stage 4 features at 1/32 resolution
        return [f1, f2, f3, f4]  # return multi-scale feature list


# ──────────────────────────────────────────────────────────────
# Transformer Encoder (lightweight ViT-style)
# ──────────────────────────────────────────────────────────────

class PatchEmbed(nn.Module):  # patch embedding layer for tokenizing spatial features
    def __init__(self, in_ch, embed_dim, patch_size=4):  # constructor with input channels, embed dim, patch size
        super().__init__()  # initialize parent nn.Module
        self.proj = nn.Conv2d(in_ch, embed_dim, kernel_size=patch_size, stride=patch_size)  # conv projection to create patch tokens
        self.norm = nn.LayerNorm(embed_dim)  # layer norm applied to token embeddings

    def forward(self, x):  # forward pass for patch embedding
        x = self.proj(x)  # (B, C, H, W)  # project patches into embedding space
        B, C, H, W = x.shape  # extract spatial dimensions after projection
        x = x.flatten(2).transpose(1, 2)  # (B, N, C)  # reshape to sequence of tokens
        x = self.norm(x)  # normalize token embeddings
        return x, H, W  # return tokens and spatial dimensions


class TransformerEncoderBlock(nn.Module):  # single transformer block with spatial-reduction attention
    """Transformer block with spatial-reduction attention (memory-efficient)."""  # docstring
    def __init__(self, dim, num_heads=4, mlp_ratio=4., drop=0., attn_drop=0.,  # constructor with attention params
                 sr_ratio=1):  # spatial reduction ratio for key/value
        super().__init__()  # initialize parent nn.Module
        self.norm1 = nn.LayerNorm(dim)  # pre-attention layer normalization
        self.num_heads = num_heads  # number of attention heads
        head_dim = dim // num_heads  # dimension per attention head
        self.scale = head_dim ** -0.5  # scaling factor for dot-product attention
        self.q = nn.Linear(dim, dim)  # query projection
        self.kv = nn.Linear(dim, dim * 2)  # combined key-value projection
        self.attn_drop = nn.Dropout(attn_drop)  # dropout on attention weights
        self.proj = nn.Linear(dim, dim)  # output projection after attention

        self.sr_ratio = sr_ratio  # store spatial reduction ratio
        if sr_ratio > 1:  # if spatial reduction is needed
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)  # spatial reduction conv for k,v
            self.sr_norm = nn.LayerNorm(dim)  # layer norm after spatial reduction

        self.norm2 = nn.LayerNorm(dim)  # pre-FFN layer normalization
        mlp_hidden = int(dim * mlp_ratio)  # hidden dimension of the MLP
        self.mlp = nn.Sequential(  # feed-forward network (MLP)
            nn.Linear(dim, mlp_hidden), nn.GELU(), nn.Dropout(drop),  # expand with GELU activation and dropout
            nn.Linear(mlp_hidden, dim), nn.Dropout(drop),  # project back to original dim with dropout
        )  # end of MLP sequential

    def forward(self, x, H, W):  # forward pass with spatial dimensions for reshaping
        B, N, C = x.shape  # batch size, token count, channel dim
        x_norm = self.norm1(x)  # apply pre-attention normalization
        q = self.q(x_norm).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)  # compute query and reshape to multi-head format

        if self.sr_ratio > 1:  # if using spatial reduction for efficiency
            x_ = x_norm.permute(0, 2, 1).reshape(B, C, H, W)  # reshape tokens back to 2D feature map
            x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)  # apply spatial reduction conv and flatten
            x_ = self.sr_norm(x_)  # normalize spatially-reduced features
            kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)  # compute k,v from reduced features
        else:  # no spatial reduction, full attention
            kv = self.kv(x_norm).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)  # compute k,v from full resolution

        k, v = kv[0], kv[1]  # split key and value tensors
        attn = (q @ k.transpose(-2, -1)) * self.scale  # scaled dot-product attention scores
        attn = attn.softmax(dim=-1)  # normalize attention weights with softmax
        attn = self.attn_drop(attn)  # apply attention dropout
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)  # attend to values and reshape back
        out = self.proj(out)  # apply output projection

        x = x + out  # residual connection after attention
        x = x + self.mlp(self.norm2(x))  # residual connection after FFN
        return x  # return updated token sequence


class TransformerEncoder(nn.Module):  # hierarchical transformer encoder with 4 stages
    """Hierarchical Transformer encoder matching CNN encoder scales.
    Uses spatial reduction attention to keep memory manageable."""  # docstring
    def __init__(self, dims=[64, 128, 256, 512], depths=[2, 2, 2, 2],  # constructor with dims and block depths
                 num_heads=[2, 4, 8, 8], sr_ratios=[8, 4, 2, 1]):  # heads and spatial reduction per stage
        super().__init__()  # initialize parent nn.Module
        self.patch_embeds = nn.ModuleList()  # list of patch embedding layers per stage
        self.stages = nn.ModuleList()  # list of transformer block lists per stage
        self.norms = nn.ModuleList()  # list of output layer norms per stage

        for i in range(4):  # iterate over 4 hierarchical stages
            in_ch = 3 if i == 0 else dims[i - 1]  # first stage takes RGB, others take previous dim
            ps = 4 if i == 0 else 2  # first stage uses patch_size=4, others use 2
            self.patch_embeds.append(PatchEmbed(in_ch, dims[i], patch_size=ps))  # create patch embedding for this stage
            stage = nn.ModuleList([  # list of transformer blocks for this stage
                TransformerEncoderBlock(dims[i], num_heads[i],  # create each block with stage-specific params
                                        sr_ratio=sr_ratios[i])  # spatial reduction ratio for this stage
                for _ in range(depths[i])  # repeat for the specified depth
            ])  # end of block list
            self.stages.append(stage)  # add stage blocks to module list
            self.norms.append(nn.LayerNorm(dims[i]))  # add output norm for this stage

    def forward(self, x):  # forward pass through all transformer stages
        outs = []  # collect outputs from each stage
        for i in range(4):  # iterate over 4 stages
            x, H, W = self.patch_embeds[i](x)  # embed patches and get spatial dims
            for blk in self.stages[i]:  # process through each transformer block
                x = blk(x, H, W)  # apply transformer block with spatial info
            x = self.norms[i](x)  # apply output layer norm
            B, N, C = x.shape  # get tensor dimensions
            x = x.reshape(B, H, W, C).permute(0, 3, 1, 2)  # reshape tokens back to (B, C, H, W) feature map
            outs.append(x)  # store this stage's output
        return outs  # return list of 4 multi-scale feature maps


# ──────────────────────────────────────────────────────────────
# Feature Fusion Module (FFM)
# ──────────────────────────────────────────────────────────────

class FeatureFusionModule(nn.Module):  # fuses CNN and Transformer features at one scale
    """Fuses CNN and Transformer features at the same scale."""  # docstring
    def __init__(self, dim):  # constructor with feature dimension
        super().__init__()  # initialize parent nn.Module
        self.conv = nn.Sequential(  # conv block for fusing concatenated features
            nn.Conv2d(dim * 2, dim, 1, bias=False),  # 1x1 conv to reduce concatenated channels
            nn.BatchNorm2d(dim),  # batch norm
            nn.ReLU(inplace=True),  # ReLU activation
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False),  # 3x3 conv for spatial refinement
            nn.BatchNorm2d(dim),  # batch norm
            nn.ReLU(inplace=True),  # ReLU activation
        )  # end of fusion conv sequential
        # Channel attention
        self.gap = nn.AdaptiveAvgPool2d(1)  # global average pooling for channel attention
        self.fc = nn.Sequential(  # channel attention FC layers
            nn.Linear(dim, dim // 4), nn.ReLU(inplace=True),  # squeeze: reduce channels by 4x
            nn.Linear(dim // 4, dim), nn.Sigmoid(),  # excite: restore channels with sigmoid gating
        )  # end of channel attention sequential

    def forward(self, cnn_feat, tr_feat):  # forward pass fusing CNN and Transformer features
        # Resize transformer features to match CNN features
        if tr_feat.shape[2:] != cnn_feat.shape[2:]:  # check if spatial dims differ
            tr_feat = F.interpolate(tr_feat, size=cnn_feat.shape[2:],  # upsample transformer features
                                    mode='bilinear', align_corners=False)  # bilinear interpolation
        x = torch.cat([cnn_feat, tr_feat], dim=1)  # concatenate CNN and Transformer features along channel dim
        x = self.conv(x)  # apply fusion convolutions
        # Channel attention
        w = self.gap(x).flatten(1)  # global average pool and flatten to (B, C)
        w = self.fc(w).unsqueeze(-1).unsqueeze(-1)  # compute channel weights and reshape to (B, C, 1, 1)
        return x * w  # apply channel attention weighting


# ──────────────────────────────────────────────────────────────
# Residual Path Module (RPM)
# ──────────────────────────────────────────────────────────────

class ResidualPathModule(nn.Module):  # residual path module between encoder and decoder
    def __init__(self, dim, n_blocks=2):  # constructor with feature dim and number of residual blocks
        super().__init__()  # initialize parent nn.Module
        blocks = []  # temporary list to build blocks
        for _ in range(n_blocks):  # create n_blocks residual sub-blocks
            blocks.append(nn.Sequential(  # each sub-block is a conv-bn-relu sequence
                nn.Conv2d(dim, dim, 3, 1, 1, bias=False),  # 3x3 conv preserving spatial dims
                nn.BatchNorm2d(dim),  # batch normalization
                nn.ReLU(inplace=True),  # ReLU activation
            ))  # end of sub-block sequential
        self.blocks = nn.ModuleList(blocks)  # register as nn.ModuleList for parameter tracking

    def forward(self, x):  # forward pass with residual additions
        for blk in self.blocks:  # iterate through each sub-block
            x = x + blk(x)  # add residual connection for each sub-block
        return x  # return refined features


# ──────────────────────────────────────────────────────────────
# Decoder
# ──────────────────────────────────────────────────────────────

class DecoderBlock(nn.Module):  # single decoder block with upsampling and skip connection
    def __init__(self, in_ch, skip_ch, out_ch):  # constructor with input, skip, and output channels
        super().__init__()  # initialize parent nn.Module
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, 2)  # 2x upsample via transposed convolution
        self.conv = nn.Sequential(  # conv block after concatenation with skip
            nn.Conv2d(out_ch + skip_ch, out_ch, 3, 1, 1, bias=False),  # 3x3 conv on concatenated features
            nn.BatchNorm2d(out_ch),  # batch normalization
            nn.ReLU(inplace=True),  # ReLU activation
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),  # second 3x3 conv for refinement
            nn.BatchNorm2d(out_ch),  # batch normalization
            nn.ReLU(inplace=True),  # ReLU activation
        )  # end of decoder conv sequential

    def forward(self, x, skip):  # forward pass with skip connection input
        x = self.up(x)  # upsample the input feature map by 2x
        if x.shape[2:] != skip.shape[2:]:  # handle potential size mismatch
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)  # resize to match skip
        x = torch.cat([x, skip], dim=1)  # concatenate upsampled features with skip connection
        return self.conv(x)  # apply conv block and return


class DTrCNet(nn.Module):  # main DTrC-Net model combining dual encoders, FFM, RPM, and decoder
    """DTrC-Net: Dual-encoder Transformer-CNN network for crack segmentation."""  # docstring
    def __init__(self, dims=[64, 128, 256, 512], num_classes=1):  # constructor with channel dims and class count
        super().__init__()  # initialize parent nn.Module
        self.cnn_encoder = CNNEncoder(dims)  # CNN branch of the dual encoder
        self.tr_encoder = TransformerEncoder(dims)  # Transformer branch of the dual encoder

        # Feature Fusion Modules at each scale
        self.ffms = nn.ModuleList([FeatureFusionModule(d) for d in dims])  # one FFM per encoder scale

        # Residual Path Modules
        self.rpms = nn.ModuleList([ResidualPathModule(d) for d in dims])  # one RPM per encoder scale

        # Decoder
        self.dec4 = DecoderBlock(dims[3], dims[2], dims[2])  # decoder block: /32 -> /16
        self.dec3 = DecoderBlock(dims[2], dims[1], dims[1])  # decoder block: /16 -> /8
        self.dec2 = DecoderBlock(dims[1], dims[0], dims[0])  # decoder block: /8 -> /4

        # Final upsample + head
        self.final_up = nn.Sequential(  # upsample from /4 to full resolution
            nn.ConvTranspose2d(dims[0], 32, 4, 4),  # 4x transposed conv upsample
            nn.BatchNorm2d(32),  # batch normalization
            nn.ReLU(inplace=True),  # ReLU activation
        )  # end of final upsample sequential
        self.head = nn.Conv2d(32, num_classes, 1)  # 1x1 classification head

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

    def forward(self, x):  # forward pass of the full DTrC-Net
        H_orig, W_orig = x.shape[2:]  # save original spatial dimensions for final resize

        cnn_feats = self.cnn_encoder(x)   # [f1, f2, f3, f4]  # extract CNN encoder features at 4 scales
        tr_feats = self.tr_encoder(x)     # [t1, t2, t3, t4]  # extract Transformer encoder features at 4 scales

        # Fuse CNN + Transformer features
        fused = [self.ffms[i](cnn_feats[i], tr_feats[i]) for i in range(4)]  # apply FFM at each scale

        # Apply residual path
        fused = [self.rpms[i](fused[i]) for i in range(4)]  # refine fused features via RPM at each scale

        # Decode
        x = self.dec4(fused[3], fused[2])  # decode from scale 4 with scale 3 skip
        x = self.dec3(x, fused[1])  # decode from scale 3 with scale 2 skip
        x = self.dec2(x, fused[0])  # decode from scale 2 with scale 1 skip

        # Final upsample to original resolution
        x = self.final_up(x)  # upsample to near-original resolution
        x = self.head(x)  # apply 1x1 classification head

        if x.shape[2:] != (H_orig, W_orig):  # if output size doesn't match input
            x = F.interpolate(x, size=(H_orig, W_orig), mode='bilinear', align_corners=False)  # resize to exact input dims

        return x  # return segmentation logits


class DTrCNetBaseline(nn.Module):  # wrapper class matching the FMA-ViT interface
    """DTrC-Net wrapper matching FMA-ViT interface."""  # docstring
    def __init__(self, num_classes=1, **kwargs):  # constructor accepting num_classes and extra kwargs
        super().__init__()  # initialize parent nn.Module
        self.model = DTrCNet(dims=[64, 128, 256, 512], num_classes=num_classes)  # instantiate the DTrC-Net model

    def forward(self, x):  # forward pass wrapping DTrC-Net output
        logits = self.model(x)  # run input through DTrC-Net
        preds = {'mask': logits}  # wrap logits in dict with 'mask' key
        return preds, None, None, None  # return 4-tuple matching FMA-ViT interface
