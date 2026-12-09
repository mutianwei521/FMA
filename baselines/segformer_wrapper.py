"""  # opening docstring for module
segformer_wrapper.py - SegFormer-B1 baseline (self-contained implementation).

SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers
(Xie et al., NeurIPS 2021)

Paper reference:
  - Table 1, row "SegFormer": comparable performance with transformer backbone
  - Fig. 6: Multi-panel comparison
  - Tables S14-S17: Per-dataset SegFormer results

Architecture:
  - MixTransformer (MiT) encoder with 4 stages
  - Lightweight All-MLP decoder
  - B1 variant: embed_dims=[64,128,320,512], depths=[2,2,2,2]

Wraps to match FMA-ViT's interface:
  Input:  (B, 3, H, W)
  Output: (preds_dict, None, None, None)
"""  # closing docstring for module

import math  # standard math utilities
import torch  # PyTorch core library
import torch.nn as nn  # neural network modules
import torch.nn.functional as F  # functional API (interpolation, activation, etc.)
from functools import partial  # partial function application for default arguments


# ──────────────────────────────────────────────────────────────
# Overlap Patch Embedding
# ──────────────────────────────────────────────────────────────

class OverlapPatchEmbed(nn.Module):  # overlapping patch embedding using strided convolution
    """Overlapping patch embedding: conv with stride < kernel_size."""  # docstring
    def __init__(self, patch_size=7, stride=4, in_chans=3, embed_dim=64):  # constructor with patch params
        super().__init__()  # initialize parent nn.Module
        self.proj = nn.Conv2d(in_chans, embed_dim,  # convolution for patch projection
                              kernel_size=patch_size, stride=stride,  # overlapping when stride < kernel_size
                              padding=patch_size // 2)  # same-style padding to preserve alignment
        self.norm = nn.LayerNorm(embed_dim)  # layer norm applied to embedded patches

    def forward(self, x):  # forward pass for patch embedding
        x = self.proj(x)           # (B, C, H, W) - project input to patch embeddings
        B, C, H, W = x.shape  # unpack batch, channels, height, width
        x = x.flatten(2).transpose(1, 2)  # (B, N, C) - flatten spatial dims and transpose
        x = self.norm(x)  # normalize patch embeddings
        return x, H, W  # return embeddings and spatial dimensions


# ──────────────────────────────────────────────────────────────
# Efficient Self-Attention (with spatial reduction)
# ──────────────────────────────────────────────────────────────

class EfficientAttention(nn.Module):  # efficient multi-head self-attention with spatial reduction
    """Multi-head self-attention with spatial reduction ratio (SR)."""  # docstring
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0.,  # constructor with attention config
                 proj_drop=0., sr_ratio=1):  # spatial reduction ratio (1 = no reduction)
        super().__init__()  # initialize parent nn.Module
        self.num_heads = num_heads  # store number of attention heads
        head_dim = dim // num_heads  # compute per-head dimension
        self.scale = head_dim ** -0.5  # scaling factor for dot-product attention

        self.q = nn.Linear(dim, dim, bias=qkv_bias)  # query projection
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)  # key-value projection (combined)
        self.attn_drop = nn.Dropout(attn_drop)  # dropout on attention weights
        self.proj = nn.Linear(dim, dim)  # output projection
        self.proj_drop = nn.Dropout(proj_drop)  # dropout on output projection

        self.sr_ratio = sr_ratio  # store spatial reduction ratio
        if sr_ratio > 1:  # apply spatial reduction for early stages
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)  # strided conv to reduce key/value resolution
            self.sr_norm = nn.LayerNorm(dim)  # normalize after spatial reduction

    def forward(self, x, H, W):  # forward pass with spatial dimensions
        B, N, C = x.shape  # unpack batch, sequence length, channels
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)  # project and reshape query

        if self.sr_ratio > 1:  # apply spatial reduction to key/value
            x_ = x.permute(0, 2, 1).reshape(B, C, H, W)  # reshape to spatial layout for conv
            x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)  # apply strided conv and flatten
            x_ = self.sr_norm(x_)  # normalize spatially-reduced features
            kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)  # project and reshape k, v from reduced features
        else:  # no spatial reduction for late stages
            kv = self.kv(x).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)  # project and reshape k, v from full features

        k, v = kv[0], kv[1]  # split into key and value tensors
        attn = (q @ k.transpose(-2, -1)) * self.scale  # compute scaled dot-product attention scores
        attn = attn.softmax(dim=-1)  # normalize attention weights with softmax
        attn = self.attn_drop(attn)  # apply dropout to attention weights
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)  # weighted sum of values and reshape
        x = self.proj(x)  # apply output linear projection
        x = self.proj_drop(x)  # apply dropout to projected output
        return x  # return attention output


# ──────────────────────────────────────────────────────────────
# Mix-FFN (Conv-based FFN for positional info)
# ──────────────────────────────────────────────────────────────

class MixFFN(nn.Module):  # MLP with depthwise conv for implicit positional encoding
    """MLP with 3x3 depth-wise conv for positional information."""  # docstring
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.):  # constructor with MLP dims
        super().__init__()  # initialize parent nn.Module
        out_features = out_features or in_features  # default output dim = input dim
        hidden_features = hidden_features or in_features  # default hidden dim = input dim
        self.fc1 = nn.Linear(in_features, hidden_features)  # first linear projection (expand)
        self.dwconv = nn.Conv2d(hidden_features, hidden_features, 3, 1, 1,  # 3x3 depthwise conv for positional info
                                groups=hidden_features)  # groups=C makes it depthwise separable
        self.fc2 = nn.Linear(hidden_features, out_features)  # second linear projection (contract)
        self.drop = nn.Dropout(drop)  # dropout layer

    def forward(self, x, H, W):  # forward pass with spatial dimensions
        x = self.fc1(x)  # expand features via first linear layer
        B, N, C = x.shape  # unpack batch, sequence length, channels
        x = x.transpose(1, 2).reshape(B, C, H, W)  # reshape to 2D spatial layout for conv
        x = self.dwconv(x)  # apply 3x3 depthwise conv (encodes position)
        x = x.flatten(2).transpose(1, 2)  # flatten back to sequence format
        x = F.gelu(x)  # apply GELU activation
        x = self.drop(x)  # apply dropout
        x = self.fc2(x)  # contract features via second linear layer
        x = self.drop(x)  # apply dropout
        return x  # return MLP output


# ──────────────────────────────────────────────────────────────
# Transformer Block
# ──────────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):  # single MiT transformer block with efficient attention + Mix-FFN
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False,  # constructor with block config
                 drop=0., attn_drop=0., drop_path=0., sr_ratio=1,  # dropout rates and spatial reduction ratio
                 norm_layer=nn.LayerNorm):  # normalization layer type
        super().__init__()  # initialize parent nn.Module
        self.norm1 = norm_layer(dim)  # layer norm before attention
        self.attn = EfficientAttention(  # efficient self-attention with optional spatial reduction
            dim, num_heads=num_heads, qkv_bias=qkv_bias,  # dimension, heads, and bias config
            attn_drop=attn_drop, proj_drop=drop, sr_ratio=sr_ratio)  # dropout rates and reduction ratio
        from timm.layers import DropPath  # import stochastic depth from timm
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()  # stochastic depth or identity
        self.norm2 = norm_layer(dim)  # layer norm before MLP
        self.mlp = MixFFN(dim, int(dim * mlp_ratio), drop=drop)  # Mix-FFN with depthwise conv

    def forward(self, x, H, W):  # forward pass with spatial dimensions
        x = x + self.drop_path(self.attn(self.norm1(x), H, W))  # attention with residual and stochastic depth
        x = x + self.drop_path(self.mlp(self.norm2(x), H, W))  # Mix-FFN with residual and stochastic depth
        return x  # return block output


# ──────────────────────────────────────────────────────────────
# MixTransformer Encoder (MiT)
# ──────────────────────────────────────────────────────────────

class MixTransformerEncoder(nn.Module):  # hierarchical 4-stage Mix Transformer encoder
    """  # opening docstring
    MiT-B1: 4-stage hierarchical Transformer encoder.
    """  # closing docstring
    def __init__(self, in_chans=3,  # constructor with input channels
                 embed_dims=[64, 128, 320, 512],  # embedding dimensions per stage
                 num_heads=[1, 2, 5, 8],  # attention heads per stage
                 mlp_ratios=[4, 4, 4, 4],  # MLP expansion ratios per stage
                 depths=[2, 2, 2, 2],  # number of transformer blocks per stage
                 sr_ratios=[8, 4, 2, 1],  # spatial reduction ratios per stage
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,  # dropout and stochastic depth rates
                 norm_layer=partial(nn.LayerNorm, eps=1e-6)):  # layer norm with custom epsilon
        super().__init__()  # initialize parent nn.Module
        self.depths = depths  # store depths for iteration

        # Patch embeddings for each stage
        self.patch_embeds = nn.ModuleList([  # list of overlapping patch embeddings
            OverlapPatchEmbed(  # overlapping patch embed for each stage
                patch_size=7 if i == 0 else 3,  # 7x7 for first stage, 3x3 for subsequent stages
                stride=4 if i == 0 else 2,  # stride 4 for first stage (4x downsample), 2 for rest
                in_chans=in_chans if i == 0 else embed_dims[i-1],  # RGB input for first stage, prior stage output for rest
                embed_dim=embed_dims[i])  # output embedding dimension for this stage
            for i in range(4)  # create 4 patch embedding layers
        ])  # end of patch embeddings list

        # Transformer blocks for each stage
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # linearly increasing drop path rates
        cur = 0  # cursor to track position in global dpr schedule
        self.blocks = nn.ModuleList()  # list to hold blocks for each stage
        for i in range(4):  # iterate over 4 encoder stages
            stage_blocks = nn.ModuleList([  # create transformer blocks for this stage
                TransformerBlock(  # MiT transformer block
                    dim=embed_dims[i], num_heads=num_heads[i],  # dimension and heads for this stage
                    mlp_ratio=mlp_ratios[i], qkv_bias=True,  # MLP ratio and enable qkv bias
                    drop=drop_rate, attn_drop=attn_drop_rate,  # dropout rates
                    drop_path=dpr[cur + j], sr_ratio=sr_ratios[i],  # stochastic depth and spatial reduction
                    norm_layer=norm_layer)  # normalization layer
                for j in range(depths[i])  # create depth[i] blocks per stage
            ])  # end of stage blocks
            self.blocks.append(stage_blocks)  # add stage blocks to encoder
            cur += depths[i]  # advance cursor past this stage's blocks

        # Norms for each stage output
        self.norms = nn.ModuleList([norm_layer(embed_dims[i]) for i in range(4)])  # layer norm for each stage output

        self.apply(self._init_weights)  # apply weight initialization to all submodules

    def _init_weights(self, m):  # custom weight initialization function
        if isinstance(m, nn.Linear):  # initialize linear layers
            nn.init.trunc_normal_(m.weight, std=0.02)  # truncated normal for weights
            if m.bias is not None:  # initialize bias if present
                nn.init.zeros_(m.bias)  # zero-initialize bias
        elif isinstance(m, nn.Conv2d):  # initialize conv layers
            nn.init.kaiming_normal_(m.weight, mode='fan_out')  # Kaiming init for conv weights
            if m.bias is not None:  # initialize bias if present
                nn.init.zeros_(m.bias)  # zero-initialize bias
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):  # initialize normalization layers
            nn.init.ones_(m.weight)  # set scale to 1
            nn.init.zeros_(m.bias)  # set shift to 0

    def forward(self, x):  # forward pass through all 4 encoder stages
        outs = []  # list to collect multi-scale feature maps
        for i in range(4):  # iterate through each encoder stage
            x, H, W = self.patch_embeds[i](x)  # apply overlapping patch embedding and get spatial dims
            for blk in self.blocks[i]:  # apply each transformer block in this stage
                x = blk(x, H, W)  # process through transformer block
            x = self.norms[i](x)  # normalize stage output
            B, N, C = x.shape  # unpack batch, sequence length, channels
            x = x.reshape(B, H, W, C).permute(0, 3, 1, 2)  # reshape to (B, C, H, W) for next stage
            outs.append(x)  # collect output feature map
        return outs  # return list of 4 multi-scale feature maps


# ──────────────────────────────────────────────────────────────
# All-MLP Decoder
# ──────────────────────────────────────────────────────────────

class SegFormerDecoder(nn.Module):  # lightweight All-MLP decoder for multi-scale feature fusion
    """Lightweight All-MLP decoder for SegFormer."""  # docstring
    def __init__(self, encoder_dims=[64, 128, 320, 512], decoder_dim=256, num_classes=1):  # constructor with dims
        super().__init__()  # initialize parent nn.Module
        self.linear_layers = nn.ModuleList([  # 1x1 conv to project each encoder output to decoder_dim
            nn.Conv2d(dim, decoder_dim, 1) for dim in encoder_dims  # one projection per encoder stage
        ])  # end of linear layers list
        self.fuse = nn.Sequential(  # fusion module for concatenated multi-scale features
            nn.Conv2d(decoder_dim * 4, decoder_dim, 1),  # 1x1 conv to fuse 4 scales into one
            nn.BatchNorm2d(decoder_dim),  # batch normalization
            nn.ReLU(inplace=True),  # ReLU activation
        )  # end of fusion sequential
        self.head = nn.Conv2d(decoder_dim, num_classes, 1)  # 1x1 conv to produce class logits

    def forward(self, features, target_size):  # forward pass with encoder features and target size
        """  # opening docstring
        features: list of 4 feature maps from encoder stages
        target_size: (H, W) of original input
        """  # closing docstring
        projected = []  # list to collect projected feature maps
        for i, (feat, linear) in enumerate(zip(features, self.linear_layers)):  # iterate over scales
            p = linear(feat)  # project encoder features to decoder_dim via 1x1 conv
            p = F.interpolate(p, size=features[0].shape[2:],  # upsample all scales to match largest feature map
                             mode='bilinear', align_corners=False)  # bilinear interpolation
            projected.append(p)  # collect projected and upsampled features

        fused = self.fuse(torch.cat(projected, dim=1))  # concatenate all scales and fuse with 1x1 conv
        out = self.head(fused)  # produce segmentation logits with 1x1 conv
        out = F.interpolate(out, size=target_size, mode='bilinear', align_corners=False)  # upsample to original input resolution
        return out  # return segmentation logits at original resolution


# ──────────────────────────────────────────────────────────────
# SegFormer-B1 Wrapper
# ──────────────────────────────────────────────────────────────

class SegFormerBaseline(nn.Module):  # SegFormer-B1 wrapper matching FMA-ViT interface
    """  # opening docstring
    SegFormer-B1: MiT-B1 encoder + All-MLP decoder.
    Trained from scratch (no pretrained weights).
    """  # closing docstring
    def __init__(self, num_classes=1, **kwargs):  # constructor with number of output classes
        super().__init__()  # initialize parent nn.Module
        self.encoder = MixTransformerEncoder(  # instantiate MiT-B1 encoder
            in_chans=3,  # 3 input channels (RGB)
            embed_dims=[64, 128, 320, 512],  # embedding dimensions per stage
            num_heads=[1, 2, 5, 8],  # attention heads per stage
            mlp_ratios=[4, 4, 4, 4],  # MLP expansion ratio for all stages
            depths=[2, 2, 2, 2],  # 2 transformer blocks per stage
            sr_ratios=[8, 4, 2, 1],  # spatial reduction ratios (decreasing)
            drop_rate=0.0,  # no standard dropout
            attn_drop_rate=0.0,  # no attention dropout
            drop_path_rate=0.1,  # stochastic depth rate
        )  # end of encoder instantiation
        self.decoder = SegFormerDecoder(  # instantiate All-MLP decoder
            encoder_dims=[64, 128, 320, 512],  # must match encoder output dims
            decoder_dim=256,  # unified decoder feature dimension
            num_classes=num_classes,  # number of segmentation classes
        )  # end of decoder instantiation

    def forward(self, x):  # forward pass matching FMA-ViT output format
        target_size = x.shape[2:]  # save original spatial dimensions (H, W)
        features = self.encoder(x)   # 4 multi-scale feature maps from MiT encoder
        logits = self.decoder(features, target_size)  # (B, 1, H, W) - decode to segmentation logits
        preds = {'mask': logits}  # wrap logits in prediction dictionary
        return preds, None, None, None  # return (preds_dict, None, None, None) to match interface
