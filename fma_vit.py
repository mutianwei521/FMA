"""
FMA-ViT: Fracture Manifold Attention Vision Transformer (Main Architecture)

Paper: "Fracture Manifold Attention Vision Transformer for Automated Crack Segmentation"
       Nature Communications, 2025

This file implements the complete FMA-ViT architecture described in:
  - Section "FMA-ViT architecture" (Methods)
  - Fig. 1b: Architecture overview
  - Table S1: Architecture specifications (D=192, L=6, H=4, K=4)

Key components and their paper references:
  1. Fractal-resolution convolutional encoder (Section "Multi-scale feature extraction")
     - 3-stage CNN stem preserving sub-patch spatial details
     - Fig. 1b, left branch

  2. Fracture Manifold Attention (FMA) blocks (Section "Fracture Manifold Attention mechanism")
     - Directional projection bases: Eq. 7
     - Energy-gated router: Eq. 9
     - Statistics-weighted attention: Eq. 10
     - Inhibitory output gain control: Eq. 12
     - Fig. 1b, center

  3. U-Net decoder with skip connections (Section "Decoder and deep supervision")
     - Multi-scale feature fusion with deep supervision at each level
     - Fig. 1b, right branch

  4. Ablation variants A2-A6, B1-B2 (Section "Ablation studies", Fig. 5, Tables S5-S13)
     - Controlled via `variant` parameter in create_model()

Model registry name: tost_crack_v2_small
"""

import math  # Standard math library (unused but kept for compatibility)
from functools import partial  # Create partial function objects with preset arguments

import torch  # PyTorch core library
import torch.nn as nn  # Neural network modules (layers, losses, etc.)
import torch.nn.functional as F  # Functional API for ops like interpolate, softmax, etc.
from einops import rearrange  # Tensor reshaping with readable Einstein notation
from timm.models.registry import register_model  # Decorator to register models in timm's registry
from timm.models.layers import DropPath, trunc_normal_  # DropPath (stochastic depth) and truncated normal init

"""
Ablation baseline blocks (Section "Ablation studies", Tables S5-S13).

  - StandardMHSABlock: replaces FMA with vanilla multi-head self-attention
    (ablation variant A4, Table S8).
  - RigidPatchEmbed: replaces the CNN stem with non-overlapping patch
    projection (ablation variant B1, Table S10).
"""
# ============================================================
# 1.5 Ablation Blocks
# ============================================================
class StandardMHSABlock(nn.Module):  # Standard multi-head self-attention block (ablation baseline)
    def __init__(self, dim, num_heads=8, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0., drop_path=0., norm_layer=nn.LayerNorm):  # Initialize with embedding dim and hyperparams
        super().__init__()  # Initialize nn.Module base class
        self.norm1 = norm_layer(dim)  # Pre-attention layer normalization
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=attn_drop, bias=qkv_bias, batch_first=True)  # Standard PyTorch multi-head attention
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()  # Stochastic depth or identity pass-through
        self.norm2 = norm_layer(dim)  # Pre-MLP layer normalization
        mlp_hidden = int(dim * mlp_ratio)  # Compute MLP hidden layer width
        self.mlp = nn.Sequential(  # Feed-forward MLP: expand -> GELU -> shrink
            nn.Linear(dim, mlp_hidden), nn.GELU(), nn.Dropout(drop),  # Expand to hidden dim with GELU activation and dropout
            nn.Linear(mlp_hidden, dim), nn.Dropout(drop),  # Project back to embedding dim with dropout
        )  # End of MLP definition

    def forward(self, x):  # Forward pass: x is (B, N, dim)
        normed_x = self.norm1(x)  # Apply pre-attention normalization
        attn_out, attn_map = self.attn(normed_x, normed_x, normed_x, need_weights=True)  # Self-attention with Q=K=V, return attention weights
        x = x + self.drop_path(attn_out)  # Residual connection with stochastic depth on attention output
        x = x + self.drop_path(self.mlp(self.norm2(x)))  # Residual connection with stochastic depth on MLP output
        return x, attn_map  # Return updated tokens and attention map

class RigidPatchEmbed(nn.Module):  # Simple non-overlapping patch embedding (ablation: replaces CNN stem)
    def __init__(self, in_chans=3, embed_dim=256):  # Initialize with input channels and target embedding dim
        super().__init__()  # Initialize nn.Module base class
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=8, stride=8)  # 8x8 non-overlapping patch projection (stride=patch_size)

    def forward(self, x):  # Forward pass: x is (B, C, H, W) input image
        s3 = self.proj(x)  # Project image to patch embeddings at 1/8 resolution
        B, C, H, W = s3.shape  # Extract batch size and spatial dims of patch grid
        s1 = torch.zeros((B, 64, H*4, W*4), device=x.device)  # Create zero placeholder for skip connection at 1/2 resolution
        s2 = torch.zeros((B, 128, H*2, W*2), device=x.device)  # Create zero placeholder for skip connection at 1/4 resolution
        return s1, s2, s3  # Return dummy skips and real patch embeddings (compatible with MultiScaleCNNStem interface)


"""
Fracture Manifold Attention (FMA) mechanism
(Section "Fracture Manifold Attention mechanism", Eq. 7-12, Fig. 1b center).

Implementation of the core attention operator:
  - Eq. 7:  Multi-directional projection bases  (proj_multi)
  - Eq. 9:  Energy-gated router                 (router + softmax)
  - Eq. 10: Statistics-weighted attention        (Pi via attend)
  - Eq. 12: Inhibitory output gain control       (negative gain modulation)

Ablation variants handled inside forward():
  - A3: uniform gate (disables learned routing, Eq. 9 -> 1/K)
  - A5: uniform attention (disables Eq. 10, Pi -> 1/N)
  - A6: no inhibitory mechanism (removes Eq. 12 negative gain)
"""
# ============================================================
# 1.  Topo_AttentionTSSA  (same proven version from V1)
# ============================================================

class Topo_AttentionTSSA(nn.Module):  # Topological Self-Structuring Attention with multi-directional gating
    """Faithful TSSA + multi-directional gated projection."""

    def __init__(self, dim, num_heads=8, num_dirs=4, qkv_bias=False,  # Initialize TSSA with embedding dim, heads, directions
                 attn_drop=0., proj_drop=0., variant='full'):  # Dropout rates and ablation variant selector
        super().__init__()  # Initialize nn.Module base class
        self.variant = variant  # Store ablation variant flag ('full', 'A3', 'A5', 'A6', etc.)
        assert dim % num_heads == 0  # Ensure embedding dim is divisible by number of heads
        self.num_heads = num_heads  # Store number of attention heads
        self.head_dim = dim // num_heads  # Compute per-head feature dimension
        self.proj_multi = nn.Linear(dim, dim * num_dirs, bias=qkv_bias)  # Project input to K directional subspaces at once
        self.router = nn.Sequential(  # Energy-based gating network to select among directions
            nn.Linear(num_dirs, num_dirs * 2, bias=False),  # Expand direction energies to 2x width
            nn.GELU(),  # Smooth nonlinear activation for gating
            nn.Linear(num_dirs * 2, num_dirs, bias=False),  # Compress back to per-direction gate logits
        )  # End of router network
        self.temp = nn.Parameter(torch.ones(num_heads, 1))  # Learnable per-head temperature scaling for attention sharpness
        self.attend = nn.Softmax(dim=1)  # Softmax over token dimension to compute attention weights
        self.attn_drop = nn.Dropout(attn_drop)  # Dropout applied to attention weights
        self.to_out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(proj_drop))  # Output projection with dropout
        self.num_dirs = num_dirs  # Store number of directional projections

    def forward(self, x):  # Forward pass: x is (B, N, C) token sequence
        B, N, C = x.shape  # Unpack batch size, number of tokens, channel dim
        H, D, K = self.num_heads, self.head_dim, self.num_dirs  # Shorthand for heads, head dim, directions
        w_multi = self.proj_multi(x).view(B, N, H, D, K).permute(0, 2, 1, 3, 4)  # Project to multi-dir features: (B, H, N, D, K)
        energy = w_multi.pow(2).mean(dim=3)  # Compute per-direction energy by squaring and averaging over D: (B, H, N, K)

        if self.variant == 'A3':  # Ablation A3: disable learned directional routing
            # Uniform gate: all directions weighted equally, no selective routing
            gate = torch.ones_like(energy) / K  # Equal weight 1/K for each direction
        else:  # Default: learned energy-gated routing
            gate = F.softmax(self.router(energy), dim=-1)  # Softmax over directions to get gating weights

        w = (w_multi * gate.unsqueeze(3)).sum(dim=-1)  # Gate-weighted sum across directions: (B, H, N, D)
        w_normed = F.normalize(w, dim=-2)  # L2-normalize along the token axis
        w_sq = w_normed ** 2  # Square normalized features for energy computation

        Pi = self.attend(torch.sum(w_sq, dim=-1) * self.temp)  # Compute token importance scores via softmax over energy * temperature

        if self.variant == 'A5':  # Ablation A5: replace learned attention with uniform distribution
            # CRITICAL: must replace Pi EVERYWHERE it appears, not just Pi_norm
            Pi_uniform = torch.ones_like(Pi) / N  # Uniform attention: each token gets 1/N weight
            Pi_norm = Pi_uniform / (Pi_uniform.sum(dim=-1, keepdim=True) + 1e-8)  # Normalize uniform weights (already uniform, safety normalization)
            Pi_out = Pi_uniform  # Use uniform weights in final output computation
        else:  # Default: use learned attention weights
            Pi_norm = Pi / (Pi.sum(dim=-1, keepdim=True) + 1e-8)  # Normalize learned Pi to sum to 1 with epsilon for stability
            Pi_out = Pi  # Original learned attention weights for output

        if self.variant == 'A6':  # Ablation A6: skip inhibitory mechanism
            # Remove inhibitory mechanism: simple Pi-weighted features (no negative gain)
            # w: (B, H, N, D), Pi_out: (B, H, N) -> weight each token by its attention
            out = w * Pi_out.unsqueeze(-1)  # Scale features by attention weights: (B, H, N, D)
            attn_map = Pi_out.mean(dim=1)  # Average attention across heads for visualization: (B, N)
            out = rearrange(out, 'b h n d -> b n (h d)')  # Merge heads back to full dim: (B, N, C)
            return self.to_out(out), attn_map  # Return projected output and attention map

        dots = torch.matmul(Pi_norm.unsqueeze(-2), w ** 2)  # Manifold dot product: Pi-weighted sum of squared features: (B, H, N, 1)
        attn = 1.0 / (1.0 + dots)  # Inhibitory attention: inverse of (1 + energy), high energy -> low weight
        attn = self.attn_drop(attn)  # Apply dropout to inhibitory attention weights
        # Use Pi_out instead of raw Pi -- this is where the A5 bug was hiding
        out = -torch.mul(w.mul(Pi_out.unsqueeze(-1)), attn)  # Inhibitory output: negative gain modulated by attention and Pi
        attn_map = Pi_out.mean(dim=1)  # Average attention across heads for visualization: (B, N)
        out = rearrange(out, 'b h n d -> b n (h d)')  # Merge heads back to full embedding dim: (B, N, C)
        return self.to_out(out), attn_map  # Return projected output and attention map


# ============================================================
# 2.  Transformer Block
# ============================================================

class TSSABlock(nn.Module):  # Transformer block wrapping TSSA attention with pre-norm, MLP, and residual connections
    def __init__(self, dim, num_heads=8, num_dirs=4, mlp_ratio=4.,  # Initialize with embedding dim, heads, dirs, MLP expansion ratio
                 qkv_bias=False, drop=0., attn_drop=0., drop_path=0.,  # Bias flag, dropout rates, stochastic depth rate
                 norm_layer=nn.LayerNorm, variant='full'):  # Normalization layer class and ablation variant
        super().__init__()  # Initialize nn.Module base class
        self.norm1 = norm_layer(dim)  # Pre-attention layer normalization
        self.attn = Topo_AttentionTSSA(dim, num_heads, num_dirs,  # Instantiate TSSA attention module
                                        qkv_bias, attn_drop, drop, variant=variant)  # Pass dropout rates and variant
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()  # Stochastic depth for regularization
        self.norm2 = norm_layer(dim)  # Pre-MLP layer normalization
        mlp_hidden = int(dim * mlp_ratio)  # Compute hidden dim for the feed-forward MLP
        self.mlp = nn.Sequential(  # Two-layer feed-forward network with GELU
            nn.Linear(dim, mlp_hidden), nn.GELU(), nn.Dropout(drop),  # Expand to mlp_hidden with GELU and dropout
            nn.Linear(mlp_hidden, dim), nn.Dropout(drop),  # Project back to dim with dropout
        )  # End of MLP definition

    def forward(self, x):  # Forward pass: x is (B, N, dim) token sequence
        attn_out, attn_map = self.attn(self.norm1(x))  # Apply pre-norm then TSSA attention, get output and attention map
        x = x + self.drop_path(attn_out)  # Residual connection with stochastic depth on attention output
        x = x + self.drop_path(self.mlp(self.norm2(x)))  # Residual connection with stochastic depth on MLP output
        return x, attn_map  # Return updated tokens and attention map


"""
Multi-scale fractal-resolution convolutional encoder
(Section "Multi-scale feature extraction", Fig. 1b left branch).

3-stage hierarchical CNN stem that progressively downsamples the input
image while extracting multi-scale spatial features:
  - Stage 1: H/2 x W/2,  C=64   (fine cracks, surface texture)
  - Stage 2: H/4 x W/4,  C=128  (medium-scale crack patterns)
  - Stage 3: H/8 x W/8,  C=256  (coarse structural features)

Each stage output serves as a skip connection to the U-Net decoder
(Section "Decoder and deep supervision"), preserving sub-patch spatial
details that the transformer bottleneck cannot capture alone.
"""
# ============================================================
# 3.  Multi-Scale CNN Stem
# ============================================================

class ConvBNReLU(nn.Module):  # Convolution + BatchNorm + ReLU building block
    def __init__(self, in_c, out_c, k=3, s=1, p=1):  # Initialize with channel counts, kernel size, stride, padding
        super().__init__()  # Initialize nn.Module base class
        self.conv = nn.Conv2d(in_c, out_c, k, s, p, bias=False)  # 2D convolution without bias (BN provides bias)
        self.bn = nn.BatchNorm2d(out_c)  # Batch normalization over channels
        self.relu = nn.ReLU(inplace=True)  # In-place ReLU activation

    def forward(self, x):  # Forward pass: apply conv -> BN -> ReLU
        return self.relu(self.bn(self.conv(x)))  # Chain convolution, batch norm, and ReLU


class ResBlock(nn.Module):  # Simple residual block with two convolutions and skip connection
    """Simple residual block for CNN stem."""
    def __init__(self, channels):  # Initialize with fixed channel count (input == output)
        super().__init__()  # Initialize nn.Module base class
        self.conv1 = ConvBNReLU(channels, channels, 3, 1, 1)  # First 3x3 conv with BN and ReLU
        self.conv2 = nn.Sequential(  # Second 3x3 conv with BN only (no ReLU before residual add)
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),  # 3x3 convolution without bias
            nn.BatchNorm2d(channels),  # Batch normalization
        )  # End of second conv block
        self.relu = nn.ReLU(inplace=True)  # ReLU applied after residual addition

    def forward(self, x):  # Forward pass: two convs + skip connection
        return self.relu(self.conv2(self.conv1(x)) + x)  # Apply conv1 -> conv2, add input, then ReLU


class MultiScaleCNNStem(nn.Module):  # 3-stage hierarchical CNN encoder producing multi-scale features
    """
    3-stage CNN that extracts hierarchical features:
      Stage 1: H/2  x W/2,  C=64
      Stage 2: H/4  x W/4,  C=128
      Stage 3: H/8  x W/8,  C=256
    Each stage provides skip features to the decoder.
    """
    def __init__(self, in_chans=3, dims=(64, 128, 256)):  # Initialize with input channels and per-stage channel dims
        super().__init__()  # Initialize nn.Module base class
        # Stage 1: /2
        self.stage1 = nn.Sequential(  # Stage 1: downsample by 2x, output 64 channels
            ConvBNReLU(in_chans, dims[0], 3, 2, 1),  # Strided 3x3 conv: 3 -> 64 channels, halve spatial dims
            ResBlock(dims[0]),  # Residual block at 64 channels for feature refinement
        )  # End of stage 1
        # Stage 2: /4
        self.stage2 = nn.Sequential(  # Stage 2: downsample by 2x more, output 128 channels
            ConvBNReLU(dims[0], dims[1], 3, 2, 1),  # Strided 3x3 conv: 64 -> 128 channels, halve spatial dims
            ResBlock(dims[1]),  # Residual block at 128 channels for feature refinement
        )  # End of stage 2
        # Stage 3: /8
        self.stage3 = nn.Sequential(  # Stage 3: downsample by 2x more, output 256 channels
            ConvBNReLU(dims[1], dims[2], 3, 2, 1),  # Strided 3x3 conv: 128 -> 256 channels, halve spatial dims
            ResBlock(dims[2]),  # Residual block at 256 channels for feature refinement
        )  # End of stage 3

    def forward(self, x):  # Forward pass: extract hierarchical features from input image
        s1 = self.stage1(x)   # (B, 64,  H/2, W/2)
        s2 = self.stage2(s1)  # (B, 128, H/4, W/4)
        s3 = self.stage3(s2)  # (B, 256, H/8, W/8)
        return s1, s2, s3  # Return features at all three scales for skip connections


"""
U-Net decoder with skip connections and deep supervision
(Section "Decoder and deep supervision", Fig. 1b right branch).

Progressively upsamples the transformer bottleneck features and fuses
them with multi-scale encoder skip connections:
  - Up3: H/8 -> H/4, fused with Stage 2 skip (128-ch)
  - Up2: H/4 -> H/2, fused with Stage 1 skip (64-ch)
  - Up1: H/2 -> H,   final upsample to input resolution

Deep supervision auxiliary heads at Up3 and Up2 produce intermediate
predictions that are supervised during training (Eq. 17, auxiliary
loss term). Ablation variant B2 zeros out skip connections; variant C3
disables deep supervision (aux_weight=0).
"""
# ============================================================
# 4.  U-Net Decoder with Skip Connections + Deep Supervision
# ============================================================

class UpBlock(nn.Module):  # Upsample + skip concatenation + double convolution decoder block
    """Upsample + concat skip + 2xconv."""
    def __init__(self, in_c, skip_c, out_c):  # Initialize with input channels, skip channels, output channels
        super().__init__()  # Initialize nn.Module base class
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)  # 2x bilinear upsampling layer
        self.conv = nn.Sequential(  # Two ConvBNReLU blocks after concatenation
            ConvBNReLU(in_c + skip_c, out_c, 3, 1, 1),  # First 3x3 conv: fused (upsampled + skip) -> out_c channels
            ConvBNReLU(out_c, out_c, 3, 1, 1),  # Second 3x3 conv: refine features at out_c channels
        )  # End of double conv block

    def forward(self, x, skip):  # Forward pass: upsample x, concatenate with skip, apply convs
        x = self.up(x)  # Upsample feature map by 2x using bilinear interpolation
        # Handle size mismatch
        if x.shape[2:] != skip.shape[2:]:  # Check if spatial dimensions differ between upsampled and skip
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear',  # Resize to match skip connection spatial dims
                              align_corners=False)  # Use bilinear interpolation without corner alignment
        x = torch.cat([x, skip], dim=1)  # Concatenate upsampled features with skip features along channel dim
        return self.conv(x)  # Apply double convolution to fused features


class UNetDecoder(nn.Module):  # U-Net style decoder with deep supervision auxiliary heads
    """
    U-Net style decoder with deep supervision.
    Takes encoder features (s1, s2, s3) + TSSA-processed s3 as bottleneck.
    """
    def __init__(self, stem_dims=(64, 128, 256), embed_dim=192, variant='full'):  # Initialize decoder with encoder dims and transformer dim
        super().__init__()  # Initialize nn.Module base class
        self.variant = variant  # Store ablation variant flag
        # Bottleneck projection: embed_dim -> stem_dims[2]
        self.bottleneck_proj = nn.Sequential(  # Project transformer output back to encoder's bottleneck dim
            nn.Conv2d(embed_dim, stem_dims[2], 1),  # 1x1 conv to change channel count: embed_dim -> 256
            nn.BatchNorm2d(stem_dims[2]),  # Batch normalization at 256 channels
            nn.ReLU(inplace=True),  # ReLU activation
        )  # End of bottleneck projection
        # Up3: stem_dims[2] + skip2(128) -> 128  (H/4)
        self.up3 = UpBlock(stem_dims[2], stem_dims[1], stem_dims[1])  # Decode from H/8 to H/4, fuse with stage2 skip
        # Up2: 128 + skip1(64) -> 64  (H/2)
        self.up2 = UpBlock(stem_dims[1], stem_dims[0], stem_dims[0])  # Decode from H/4 to H/2, fuse with stage1 skip
        # Up1: 64 -> 64 (H)  (no skip, just upsample)
        self.up1 = nn.Sequential(  # Final upsample from H/2 to full resolution H
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 2x bilinear upsampling
            ConvBNReLU(stem_dims[0], stem_dims[0], 3, 1, 1),  # 3x3 conv to refine at full resolution
        )  # End of final upsample block

        # Final mask head
        self.head_dropout = nn.Dropout2d(0.2)  # Spatial dropout before final prediction (20% drop rate)
        self.head_mask = nn.Conv2d(stem_dims[0], 1, 1)  # 1x1 conv to produce single-channel binary mask

        # Deep supervision aux heads (at each up stage)
        self.aux_head3 = nn.Conv2d(stem_dims[1], 1, 1)  # Auxiliary head at H/4 scale (128 -> 1 channel)
        self.aux_head2 = nn.Conv2d(stem_dims[0], 1, 1)  # Auxiliary head at H/2 scale (64 -> 1 channel)

    def forward(self, bottleneck_tokens, grid_h, grid_w, s1, s2):  # Forward pass: decode tokens to segmentation mask
        """
        bottleneck_tokens: (B, N, embed_dim) - TSSA output
        s1: (B, 64, H/2, W/2), s2: (B, 128, H/4, W/4)
        """
        if self.variant in ['B1', 'B2']:  # Ablation B1/B2: zero out skip connections
            s1 = torch.zeros_like(s1)  # Replace stage1 skip with zeros
            s2 = torch.zeros_like(s2)  # Replace stage2 skip with zeros

        B, N, C = bottleneck_tokens.shape  # Unpack batch size, token count, channel dim
        # Reshape to spatial
        feat = rearrange(bottleneck_tokens, 'b (h w) c -> b c h w',  # Reshape flat tokens back to 2D feature map
                         h=grid_h, w=grid_w)  # Use grid_h x grid_w spatial layout
        feat = self.bottleneck_proj(feat)  # (B, 256, H/8, W/8)

        # Decode with skips
        d3 = self.up3(feat, s2)            # (B, 128, H/4, W/4)
        d2 = self.up2(d3, s1)             # (B, 64, H/2, W/2)
        d1 = self.up1(d2)                 # (B, 64, H, W)

        # Heads
        mask = self.head_mask(self.head_dropout(d1))  # (B, 1, H, W)

        preds = {'mask': mask}  # Store primary mask prediction in output dict
        # Deep supervision
        if self.training:  # Only compute auxiliary losses during training
            preds['aux1'] = self.aux_head3(d3)  # H/4 auxiliary prediction for deep supervision
            preds['aux2'] = self.aux_head2(d2)  # H/2 auxiliary prediction for deep supervision
        return preds  # Return dict of predictions (mask + optional aux)


"""
Full FMA-ViT model assembly (Section "FMA-ViT architecture", Fig. 1b).

Connects all three stages of the pipeline:
  CNN Stem (Section "Multi-scale feature extraction")
    -> Positional embedding + L x FMA blocks (Section "Fracture Manifold Attention mechanism")
    -> U-Net Decoder (Section "Decoder and deep supervision")

Default hyperparameters follow Table S1:
  D=192 (embed_dim), L=6 (depth), H=4 (num_heads), K=4 (num_dirs)

Ablation variant logic (Section "Ablation studies", Tables S5-S13):
  - A2: embed_dim reduced (architecture-level change outside this file)
  - A3: uniform directional gate (no learned routing)
  - A4: standard MHSA replaces FMA blocks
  - A5: uniform attention (no learned Pi)
  - A6: no inhibitory mechanism
  - B1: rigid patch embedding replaces CNN stem
  - B2: skip connections zeroed in decoder
"""
# ============================================================
# 5.  TopoCrackNet V2
# ============================================================

class TopoCrackNetV2(nn.Module):  # Main model: CNN stem + TSSA transformer + U-Net decoder
    """
    V2 Architecture:
      CNN Stem (3 stages, /2, /4, /8)
        -> Project to embed_dim
        -> N x Topo_AttentionTSSA blocks
        -> U-Net Decoder with skip connections + deep supervision
    """

    def __init__(  # Initialize the full model with all hyperparameters
        self,
        img_size=512,  # Input image resolution (assumed square)
        in_chans=3,  # Number of input image channels (RGB)
        embed_dim=192,  # Transformer embedding dimension
        depth=6,  # Number of TSSA transformer blocks
        num_heads=4,  # Number of attention heads per block
        num_dirs=4,  # Number of directional projections in TSSA
        mlp_ratio=4.0,  # MLP hidden dim expansion ratio
        qkv_bias=True,  # Whether to use bias in attention projections
        drop_rate=0.1,  # General dropout rate
        attn_drop_rate=0.1,  # Attention-specific dropout rate
        drop_path_rate=0.15,  # Maximum stochastic depth rate (linearly scheduled)
        stem_dims=(64, 128, 256),  # Channel dimensions for the 3 CNN stem stages
        norm_layer=partial(nn.LayerNorm, eps=1e-6),  # Layer normalization with small epsilon
        variant='full',  # Ablation variant selector ('full' for complete model)
        **kwargs  # Extra keyword args for forward compatibility
    ):
        super().__init__()  # Initialize nn.Module base class
        self.variant = variant  # Store ablation variant flag
        self.img_size = img_size  # Store input image resolution
        self.embed_dim = embed_dim  # Store transformer embedding dimension

        # CNN Stem
        if variant == 'B1':  # Ablation B1: replace CNN stem with simple patch embedding
            self.stem = RigidPatchEmbed(in_chans, stem_dims[2])  # Use non-overlapping 8x8 patch projection
        else:  # Default: use multi-scale CNN stem
            self.stem = MultiScaleCNNStem(in_chans, stem_dims)  # 3-stage CNN producing hierarchical features

        # Linear projection: stem3 output -> embed_dim tokens
        self.token_proj = nn.Sequential(  # Project CNN stage3 features to transformer embedding dim
            nn.Conv2d(stem_dims[2], embed_dim, 1, bias=False),  # 1x1 conv: 256 -> embed_dim channels
            nn.BatchNorm2d(embed_dim),  # Batch normalization at embed_dim channels
        )  # End of token projection

        grid_size = img_size // 8  # Compute spatial grid size after 8x downsampling
        self.grid_h = self.grid_w = grid_size  # Store grid height and width (square assumption)
        num_patches = grid_size * grid_size  # Total number of spatial tokens

        # Positional embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))  # Learnable positional embeddings for all tokens
        self.pos_drop = nn.Dropout(p=drop_rate)  # Dropout after adding positional embeddings
        trunc_normal_(self.pos_embed, std=0.02)  # Initialize positional embeddings with truncated normal

        # TSSA Blocks
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # Linearly increasing drop path rates per block
        if variant == 'A4':  # Ablation A4: replace TSSA with standard multi-head self-attention
            self.blocks = nn.ModuleList([  # Create list of standard MHSA blocks
                StandardMHSABlock(embed_dim, num_heads, mlp_ratio, qkv_bias,  # Standard attention block
                          drop_rate, attn_drop_rate, dpr[i], norm_layer)  # With per-block stochastic depth rate
                for i in range(depth)  # One block per layer
            ])  # End of standard MHSA block list
        else:  # Default: use TSSA blocks with topological attention
            self.blocks = nn.ModuleList([  # Create list of TSSA transformer blocks
                TSSABlock(embed_dim, num_heads, num_dirs, mlp_ratio, qkv_bias,  # TSSA block with directional projections
                          drop_rate, attn_drop_rate, dpr[i], norm_layer, variant=variant)  # Pass variant for per-block ablation
                for i in range(depth)  # One block per layer
            ])  # End of TSSA block list
        self.norm = norm_layer(embed_dim)  # Final layer normalization after all transformer blocks

        # Decoder
        self.decoder = UNetDecoder(stem_dims, embed_dim, variant=variant)  # U-Net decoder with skip connections and deep supervision

        self.apply(self._init_weights)  # Apply custom weight initialization to all submodules

    def _init_weights(self, m):  # Custom weight initialization for all layers
        if isinstance(m, nn.Linear):  # Initialize linear layers
            trunc_normal_(m.weight, std=0.02)  # Truncated normal init for weights
            if m.bias is not None: nn.init.zeros_(m.bias)  # Zero init for bias if present
        elif isinstance(m, nn.Conv2d):  # Initialize convolutional layers
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')  # Kaiming init for conv weights
            if m.bias is not None: nn.init.zeros_(m.bias)  # Zero init for bias if present
        elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):  # Initialize normalization layers
            nn.init.ones_(m.weight)  # Set scale (gamma) to 1
            nn.init.zeros_(m.bias)  # Set shift (beta) to 0

    def forward(self, x):  # Forward pass: full image -> segmentation predictions
        B = x.shape[0]  # Extract batch size
        target_h, target_w = x.shape[2], x.shape[3]  # Store original input spatial dimensions for output matching

        # CNN Stem -> multi-scale features
        s1, s2, s3 = self.stem(x)  # Extract hierarchical features: s1(H/2), s2(H/4), s3(H/8)

        # Project s3 to tokens
        tok = self.token_proj(s3)  # (B, embed_dim, gh, gw) project stage3 features to embedding dim
        tok = rearrange(tok, 'b c h w -> b (h w) c')  # Flatten spatial dims to token sequence: (B, N, embed_dim)
        tok = tok + self.pos_embed  # Add learnable positional embeddings to tokens
        tok = self.pos_drop(tok)  # Apply dropout to token embeddings

        # TSSA Blocks
        attn_maps = []  # Collect attention maps from each block
        for blk in self.blocks:  # Iterate through transformer blocks
            tok, am = blk(tok)  # Process tokens through block, get updated tokens and attention map
            attn_maps.append(am)  # Store attention map for potential visualization
        tok = self.norm(tok)  # Apply final layer normalization to transformer output

        # Decode with skip connections
        preds = self.decoder(tok, self.grid_h, self.grid_w, s1, s2)  # Decode tokens to segmentation mask using skip connections

        # Ensure output matches input size
        if preds['mask'].shape[2:] != (target_h, target_w):  # Check if predicted mask matches input spatial dims
            preds['mask'] = F.interpolate(preds['mask'], (target_h, target_w),  # Resize mask to match input resolution
                                           mode='bilinear', align_corners=False)  # Use bilinear interpolation

        attn_map = attn_maps[-1] if attn_maps else None  # Use last block's attention map for output
        return preds, attn_map, None, None  # Return predictions, attention map, and two None placeholders

    def forward_tta(self, x):  # Test-Time Augmentation: average predictions over 8 augmented views
        """Test-Time Augmentation: 8 variants (4 rot x 2 flip), average."""
        self.eval()  # Set model to evaluation mode (disable dropout, BN uses running stats)
        B, C, H, W = x.shape  # Unpack input dimensions
        accum = torch.zeros(B, 1, H, W, device=x.device)  # Accumulator for averaged probability maps
        count = 0  # Count number of augmented predictions

        with torch.no_grad():  # Disable gradient computation for inference
            for flip in [False, True]:  # Loop over horizontal flip variants
                for k in range(4):  # Loop over 4 rotation variants (0, 90, 180, 270 degrees)
                    xi = x.clone()  # Clone input to avoid in-place modification
                    if flip:  # Apply horizontal flip if enabled
                        xi = torch.flip(xi, dims=[3])  # Flip along width dimension
                    if k > 0:  # Apply rotation if angle > 0
                        xi = torch.rot90(xi, k, dims=[2, 3])  # Rotate by k*90 degrees in H-W plane

                    preds, _, _, _ = self(xi)  # Forward pass on augmented input
                    prob = torch.sigmoid(preds['mask'])  # Convert logits to probabilities via sigmoid

                    # Reverse transforms
                    if k > 0:  # Undo rotation
                        prob = torch.rot90(prob, -k, dims=[2, 3])  # Rotate back by -k*90 degrees
                    if flip:  # Undo horizontal flip
                        prob = torch.flip(prob, dims=[3])  # Flip back along width dimension

                    if prob.shape[2:] != (H, W):  # Handle potential size mismatch after transforms
                        prob = F.interpolate(prob, (H, W), mode='bilinear',  # Resize to original input dimensions
                                             align_corners=False)  # Use bilinear interpolation
                    accum += prob  # Add this augmentation's prediction to accumulator
                    count += 1  # Increment augmentation count

        return accum / count  # (B, 1, H, W) averaged probabilities across all 8 augmentations


"""
Model factory and timm registry entries.

Registered variants:
  - tost_crack_v2_tiny:  D=192, L=6, H=4, K=4  (Table S1, primary model)
  - tost_crack_v2_small: D=256, L=8, H=8, K=4  (larger variant)

The `variant` kwarg controls ablation studies (Section "Ablation studies"):
  'full' (default), 'A2', 'A3', 'A4', 'A5', 'A6', 'B1', 'B2'
"""
# ============================================================
# 6.  Model Factory
# ============================================================

def _make_v2(img_size=512, embed_dim=192, depth=6, num_heads=4,  # Factory function to construct TopoCrackNetV2 with specified params
             num_dirs=4, drop_path_rate=0.15, drop_rate=0.1,  # Default directional count and dropout rates
             attn_drop_rate=0.1, variant='full', **kwargs):  # Attention dropout, variant selector, extra kwargs
    return TopoCrackNetV2(  # Instantiate and return a TopoCrackNetV2 model
        img_size=img_size, embed_dim=embed_dim, depth=depth,  # Pass spatial, embedding, and depth params
        num_heads=num_heads, num_dirs=num_dirs,  # Pass attention head and direction counts
        drop_path_rate=drop_path_rate, drop_rate=drop_rate,  # Pass dropout rates
        attn_drop_rate=attn_drop_rate, variant=variant, **kwargs  # Pass attention dropout, variant, and extra kwargs
    )  # End of model construction


@register_model  # Register as a timm model for easy instantiation via create_model()
def tost_crack_v2_tiny(pretrained=False, **kwargs):  # Tiny variant: 192-dim, 6 blocks, 4 heads
    """V2 Tiny: CNN Stem + 6 TSSA blocks + U-Net Decoder."""
    kwargs.setdefault('num_dirs', 4)  # Default to 4 directional projections if not specified
    return _make_v2(embed_dim=192, depth=6, num_heads=4, **kwargs)  # Build tiny model with 192-dim, 6 layers, 4 heads


@register_model  # Register as a timm model for easy instantiation via create_model()
def tost_crack_v2_small(pretrained=False, **kwargs):  # Small variant: 256-dim, 8 blocks, 8 heads
    """V2 Small: deeper TSSA blocks."""
    kwargs.setdefault('num_dirs', 4)  # Default to 4 directional projections if not specified
    return _make_v2(embed_dim=256, depth=8, num_heads=8, **kwargs)  # Build small model with 256-dim, 8 layers, 8 heads
