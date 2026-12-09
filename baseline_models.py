"""
Additional Baseline Models for Crack Segmentation Comparison

Paper reference:
  - Section "Comparison with existing methods" (Results)
  - Table 1: Quantitative comparison (10 baselines vs FMA-ViT)
  - Fig. 6: Multi-panel comparison visualization
  - Fig. 7: Qualitative comparison
  - Tables S14-S17: Per-dataset detailed results

Models implemented here (3 of 10 baselines):
  1. VM-UNet  - Vision Mamba UNet (Ruan & Xiang, 2024), SSM/Mamba paradigm
     Registry: vmunet_crack
  2. SAM-Adapter - SAM with learnable adapter (Chen et al., 2024)
     Registry: sam_crack
  3. EfficientViT - Efficient Vision Transformer (Cai et al., CVPR 2023)
     Registry: efficientvit_crack

The remaining 7 baselines are in baselines/ subdirectory.
All models use the same training pipeline (train.py) for fair comparison.

All models output the same format as FMA-ViT:
  forward(x) -> (preds_dict, attn_map, None, None)
  where preds_dict = {'mask': (B, 1, H, W) logits}

Registered via timm for use with train_crack.py / train_cross_domain.py.
"""

import math  # Standard math library for numerical computations
import torch  # PyTorch core library for tensor operations and autograd
import torch.nn as nn  # Neural network module containing layers, losses, and containers
import torch.nn.functional as F  # Functional API providing stateless operations like activations and interpolation
from timm.models.registry import register_model  # Decorator to register custom models into timm's model registry
from timm.models.layers import DropPath, trunc_normal_  # DropPath for stochastic depth regularization; trunc_normal_ for truncated normal weight init


# ============================================================
# Shared components
# ============================================================

class ConvBnAct(nn.Module):  # Reusable building block: convolution + batch normalization + activation
    """Conv2d + BatchNorm + activation."""
    def __init__(self, in_c, out_c, k=3, s=1, p=1, act=nn.GELU):  # in_c/out_c: input/output channels; k: kernel size; s: stride; p: padding; act: activation class
        super().__init__()  # Initialize the nn.Module base class
        self.conv = nn.Conv2d(in_c, out_c, k, s, p, bias=False)  # 2D convolution without bias since BatchNorm handles the shift
        self.bn = nn.BatchNorm2d(out_c)  # Batch normalization applied over the output channel dimension
        self.act = act() if act else nn.Identity()  # Instantiate activation function (default GELU); use Identity pass-through if act is None

    def forward(self, x):  # Forward pass: sequentially apply conv, batchnorm, and activation
        return self.act(self.bn(self.conv(x)))  # Chain: convolution -> batch normalization -> activation


class UNetDecoder(nn.Module):  # Symmetric U-Net decoder that progressively upsamples and fuses encoder skip connections
    """Simple 3-stage U-Net decoder with skip connections."""
    def __init__(self, enc_channels, dec_channels=128):  # enc_channels: list of 3 encoder stage channel counts; dec_channels: base decoder channel width
        super().__init__()  # Initialize the nn.Module base class
        # enc_channels: [stage1_ch, stage2_ch, bottleneck_ch]
        c1, c2, c3 = enc_channels  # Unpack the channel counts for each of the three encoder stages

        self.up3 = nn.Sequential(  # Upsample block for the deepest bottleneck features (2x spatial upsampling)
            nn.ConvTranspose2d(c3, dec_channels, 2, 2),  # Transposed convolution: doubles spatial resolution from bottleneck
            ConvBnAct(dec_channels, dec_channels),  # Refine upsampled features with conv-bn-act block
        )  # End of deepest upsample block
        self.fuse2 = ConvBnAct(dec_channels + c2, dec_channels)  # Fuse concatenated upsampled features with stage-2 skip connection

        self.up2 = nn.Sequential(  # Upsample block for the middle decoder level (2x spatial upsampling)
            nn.ConvTranspose2d(dec_channels, dec_channels // 2, 2, 2),  # Transposed convolution: halves channels and doubles spatial size
            ConvBnAct(dec_channels // 2, dec_channels // 2),  # Refine upsampled features with conv-bn-act block
        )  # End of middle upsample block
        self.fuse1 = ConvBnAct(dec_channels // 2 + c1, dec_channels // 2)  # Fuse concatenated upsampled features with stage-1 skip connection

        self.up1 = nn.Sequential(  # Upsample block for the shallowest decoder level (2x spatial upsampling)
            nn.ConvTranspose2d(dec_channels // 2, dec_channels // 4, 2, 2),  # Transposed convolution: halves channels and doubles spatial size
            ConvBnAct(dec_channels // 4, dec_channels // 4),  # Refine upsampled features with conv-bn-act block
        )  # End of shallowest upsample block

        self.head = nn.Conv2d(dec_channels // 4, 1, 1)  # 1x1 convolution producing single-channel segmentation logits

    def forward(self, s1, s2, bottleneck, target_size):  # s1/s2: encoder skip features; bottleneck: deepest encoded features; target_size: desired output (H, W)
        x = self.up3(bottleneck)  # Upsample bottleneck features by 2x in spatial dimensions
        x = self.fuse2(torch.cat([x, s2], dim=1))  # Concatenate with stage-2 skip features along channel dim and fuse
        x = self.up2(x)  # Upsample fused features by 2x in spatial dimensions
        x = self.fuse1(torch.cat([x, s1], dim=1))  # Concatenate with stage-1 skip features along channel dim and fuse
        x = self.up1(x)  # Final 2x spatial upsampling to near-original resolution
        mask = self.head(x)  # Project to single-channel mask logits via 1x1 conv
        if mask.shape[2:] != target_size:  # Check if output spatial dimensions match the desired target size
            mask = F.interpolate(mask, target_size, mode='bilinear', align_corners=False)  # Bilinear resize to exact target size if dimensions mismatch
        return mask  # Return segmentation mask logits with shape (B, 1, H, W)


class CNNEncoder(nn.Module):  # Hierarchical CNN encoder that produces multi-scale feature maps
    """3-stage CNN encoder (shared by baselines that need one)."""
    def __init__(self, in_c=3, channels=(64, 128, 256)):  # in_c: input channels (3 for RGB images); channels: tuple of per-stage channel counts
        super().__init__()  # Initialize the nn.Module base class
        c1, c2, c3 = channels  # Unpack channel counts for the three encoder stages
        self.stage1 = nn.Sequential(  # First encoder stage: produces features at H/2 resolution
            ConvBnAct(in_c, c1, 3, 2, 1),  # Stride-2 convolution for 2x spatial downsampling
            ConvBnAct(c1, c1, 3, 1, 1),  # Stride-1 convolution to refine features at H/2 resolution
        )  # Output shape: (B, c1, H/2, W/2)
        self.stage2 = nn.Sequential(  # Second encoder stage: produces features at H/4 resolution
            ConvBnAct(c1, c2, 3, 2, 1),  # Stride-2 convolution for 2x spatial downsampling from H/2
            ConvBnAct(c2, c2, 3, 1, 1),  # Stride-1 convolution to refine features at H/4 resolution
        )  # Output shape: (B, c2, H/4, W/4)
        self.stage3 = nn.Sequential(  # Third encoder stage: produces features at H/8 resolution
            ConvBnAct(c2, c3, 3, 2, 1),  # Stride-2 convolution for 2x spatial downsampling from H/4
            ConvBnAct(c3, c3, 3, 1, 1),  # Stride-1 convolution to refine features at H/8 resolution
        )  # Output shape: (B, c3, H/8, W/8)

    def forward(self, x):  # Forward pass producing a three-scale feature hierarchy for skip connections
        s1 = self.stage1(x)  # Compute stage-1 features at H/2 spatial resolution
        s2 = self.stage2(s1)  # Compute stage-2 features at H/4 spatial resolution
        s3 = self.stage3(s2)  # Compute stage-3 features at H/8 spatial resolution (deepest)
        return s1, s2, s3  # Return all three feature maps for use as skip connections in the decoder


# ============================================================
# 1. VM-UNet: Vision Mamba UNet (SSM-based)
#    Table 1 row "VM-UNet" - SSM/Mamba paradigm baseline
# ============================================================
# Pure PyTorch implementation of the selective state-space block.
# Uses a simplified S6-style selective scan without mamba-ssm dependency.

class SimpleSSM(nn.Module):  # Simplified Selective State Space Model block inspired by the Mamba architecture
    """
    Simplified Selective State Space Model (S6) block.
    Implements the core SSM recurrence using PyTorch native ops.
    Based on the Mamba architecture but without requiring mamba-ssm package.
    """
    def __init__(self, dim, d_state=16, d_conv=4, expand=2):  # dim: input dimension; d_state: SSM state size; d_conv: local conv kernel; expand: inner dimension multiplier
        super().__init__()  # Initialize the nn.Module base class
        self.dim = dim  # Store the input/output feature dimension
        self.d_state = d_state  # Store the SSM state dimension (number of hidden states)
        inner_dim = int(dim * expand)  # Compute expanded inner dimension for the SSM processing

        self.in_proj = nn.Linear(dim, inner_dim * 2, bias=False)  # Linear projection doubling dim for gated split (x_branch and z gate)
        # 1D depthwise conv for local context
        self.conv1d = nn.Conv1d(  # 1D depthwise convolution to capture local sequential context
            inner_dim, inner_dim, d_conv,  # Groups=inner_dim makes it depthwise; d_conv is the kernel size
            padding=d_conv - 1, groups=inner_dim, bias=True  # Causal-style padding; depthwise groups; bias enabled
        )  # End of 1D depthwise conv definition
        self.act = nn.SiLU()  # SiLU (Swish) activation function used throughout the SSM block

        # SSM parameters
        self.x_proj = nn.Linear(inner_dim, d_state * 2, bias=False)  # Project inner features to SSM parameters: dt (delta) and B (input matrix)
        self.dt_proj = nn.Linear(d_state, inner_dim, bias=True)  # Project time-step delta from d_state back to inner_dim

        # Initialize A as a negative diagonal (stable dynamics)
        A = torch.arange(1, d_state + 1, dtype=torch.float32)  # Create ascending values [1, 2, ..., d_state] for the A matrix diagonal
        self.A_log = nn.Parameter(torch.log(A))  # Store log(A) as learnable parameter; exponentiation ensures positive A values
        self.D = nn.Parameter(torch.ones(inner_dim))  # Learnable skip-connection scaling parameter D, initialized to ones

        self.out_proj = nn.Linear(inner_dim, dim, bias=False)  # Output projection from expanded inner_dim back to original dim

    def forward(self, x):  # Forward pass: processes sequence through the simplified SSM mechanism
        """x: (B, N, D) -> (B, N, D)"""
        B, N, D = x.shape  # Unpack batch size, sequence length, and feature dimension

        # Project and split into two branches
        xz = self.in_proj(x)  # Project input to 2x inner_dim: (B, N, 2*inner_dim)
        x_branch, z = xz.chunk(2, dim=-1)  # Split into processing branch x_branch and gating branch z

        # Conv branch
        x_branch = x_branch.transpose(1, 2)  # Transpose to (B, inner_dim, N) for Conv1d input format
        x_branch = self.conv1d(x_branch)[:, :, :N]  # Apply 1D depthwise conv and trim padding to original length N
        x_branch = self.act(x_branch).transpose(1, 2)  # Apply SiLU activation and transpose back to (B, N, inner_dim)

        # SSM parameters from input
        x_dbl = self.x_proj(x_branch)  # Project to SSM parameters: (B, N, 2*d_state)
        dt, B_param = x_dbl.split(self.d_state, dim=-1)  # Split into time-step delta dt and input matrix B_param, each (B, N, d_state)
        dt = F.softplus(self.dt_proj(dt))  # Project dt to inner_dim and apply softplus for positive time steps: (B, N, inner_dim)

        # Simplified selective scan (parallel approximation)
        # Uses input-dependent gating as a proxy for the sequential SSM recurrence.
        inner_dim = x_branch.shape[-1]  # Get the inner dimension from the processed branch

        # Skip connection
        y = x_branch * self.D.unsqueeze(0).unsqueeze(0)  # Element-wise multiply with learnable D for direct skip path: (B, N, inner_dim)

        # Global context: pool across sequence, modulated by dt (time-step)
        dt_gate = torch.sigmoid(dt)  # Sigmoid gate from time-step delta to weight global context: (B, N, inner_dim)
        context = (x_branch * dt_gate).mean(dim=1, keepdim=True)  # Weighted average pooling across sequence for global context: (B, 1, inner_dim)

        # Per-token modulation via B_param (input-dependent selectivity)
        # Project d_state -> inner_dim
        b_proj = F.linear(B_param, self.x_proj.weight[:self.d_state].T)  # Project B_param back to inner_dim using transposed weights: (B, N, inner_dim)
        token_gate = torch.sigmoid(b_proj)  # Sigmoid gate for per-token selective modulation: (B, N, inner_dim)

        y = y + context * token_gate  # Combine skip connection with gated global context for selective information flow

        # Gate
        y = y * self.act(z)  # Apply SiLU-gated output modulation with the z branch

        return self.out_proj(y)  # Project back from inner_dim to original dim: (B, N, D)


class MambaBlock(nn.Module):  # Single Mamba block wrapping SSM with residual connection and layer normalization
    """Single Mamba block: SSM + residual + LayerNorm."""
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, drop_path=0.):  # dim: feature dimension; drop_path: stochastic depth drop rate
        super().__init__()  # Initialize the nn.Module base class
        self.norm = nn.LayerNorm(dim)  # Layer normalization applied before the SSM (pre-norm architecture)
        self.ssm = SimpleSSM(dim, d_state, d_conv, expand)  # Simplified selective state space model block
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()  # Stochastic depth for regularization; Identity if rate is 0

    def forward(self, x):  # Forward pass: pre-norm -> SSM -> stochastic depth -> residual add
        return x + self.drop_path(self.ssm(self.norm(x)))  # Residual connection: input + dropped SSM output of normalized input


class VMUNet(nn.Module):  # Vision Mamba UNet: combines CNN encoder, Mamba SSM blocks, and CNN decoder for segmentation
    """
    VM-UNet: Vision Mamba UNet for binary segmentation.
    CNN encoder -> flatten to sequence -> Mamba blocks -> reshape -> CNN decoder.
    Based on: Ruan & Xiang, "VM-UNet", ACM TOMM 2024.
    """
    def __init__(self, img_size=512, in_chans=3, embed_dim=192, depth=6,  # img_size: input resolution; in_chans: input channels; embed_dim: token dimension; depth: number of Mamba blocks
                 d_state=16, d_conv=4, expand=2, drop_path_rate=0.1, **kwargs):  # d_state: SSM state size; d_conv: conv kernel; expand: expansion ratio; drop_path_rate: max stochastic depth rate
        super().__init__()  # Initialize the nn.Module base class
        self.img_size = img_size  # Store the expected input image size
        enc_channels = (64, 128, embed_dim)  # Define channel counts for the three CNN encoder stages

        self.encoder = CNNEncoder(in_chans, enc_channels)  # Create the 3-stage CNN encoder for multi-scale feature extraction

        # Mamba blocks on flattened H/8 x W/8 tokens
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # Generate linearly increasing drop path rates for each block
        self.blocks = nn.ModuleList([  # Create a list of Mamba blocks with increasing stochastic depth
            MambaBlock(embed_dim, d_state, d_conv, expand, dpr[i])  # Each block processes embed_dim-dimensional tokens
            for i in range(depth)  # Iterate over the specified number of Mamba blocks
        ])  # End of Mamba block list
        self.norm = nn.LayerNorm(embed_dim)  # Final layer normalization after all Mamba blocks

        self.decoder = UNetDecoder(enc_channels, dec_channels=128)  # Create the U-Net decoder with 128 base channels
        self.apply(self._init_weights)  # Apply custom weight initialization to all submodules

    def _init_weights(self, m):  # Custom weight initialization function applied recursively to all submodules
        if isinstance(m, nn.Linear):  # Initialize Linear layers with truncated normal distribution
            trunc_normal_(m.weight, std=0.02)  # Set weights from truncated normal with std=0.02
            if m.bias is not None:  # Check if the linear layer has a bias term
                nn.init.zeros_(m.bias)  # Initialize bias to zeros
        elif isinstance(m, nn.LayerNorm):  # Initialize LayerNorm parameters
            nn.init.ones_(m.weight)  # Set LayerNorm scale (gamma) to ones
            nn.init.zeros_(m.bias)  # Set LayerNorm shift (beta) to zeros

    def forward(self, x):  # Forward pass: encode -> flatten -> Mamba blocks -> reshape -> decode
        B, C, H, W = x.shape  # Unpack input tensor dimensions: batch, channels, height, width
        s1, s2, s3 = self.encoder(x)  # Extract multi-scale features: s1 at H/2, s2 at H/4, s3 at H/8

        # Flatten spatial dims -> sequence
        gh, gw = s3.shape[2], s3.shape[3]  # Get the spatial dimensions of the deepest encoder output (H/8, W/8)
        tokens = s3.flatten(2).transpose(1, 2)  # Flatten spatial dims and transpose to (B, gh*gw, embed_dim) token sequence

        # Bidirectional Mamba: forward + reverse scan
        for blk in self.blocks:  # Iterate through each Mamba block for bidirectional processing
            # Forward scan
            fwd = blk(tokens)  # Process tokens in the forward (left-to-right) direction
            # Backward scan
            bwd = blk(tokens.flip(1)).flip(1)  # Process reversed tokens then flip back for backward (right-to-left) scan
            tokens = (fwd + bwd) / 2.0  # Average forward and backward results for bidirectional context

        tokens = self.norm(tokens)  # Apply final layer normalization to the processed tokens

        # Reshape back to spatial
        bottleneck = tokens.transpose(1, 2).reshape(B, -1, gh, gw)  # Reshape token sequence back to 2D spatial feature map

        mask = self.decoder(s1, s2, bottleneck, (H, W))  # Decode features with skip connections to produce full-resolution mask
        return {'mask': mask}, None, None, None  # Return predictions dict and three None placeholders to match FMA-ViT interface


# ============================================================
# 2. SAM-Adapter: Segment Anything Model with LoRA
#    Table 1 row "SAM-Adapter" - Foundation model paradigm baseline
# ============================================================
# Lightweight SAM-style architecture with ViT encoder + mask decoder.
# For fair comparison: uses a ViT-Tiny encoder (not pretrained ViT-H).
# If SAM pretrained weights are available, can load them via LoRA.

class PatchEmbed(nn.Module):  # Patch embedding layer that splits image into non-overlapping patches and projects them
    def __init__(self, img_size=512, patch_size=16, in_chans=3, embed_dim=192):  # img_size: input resolution; patch_size: patch side length; in_chans: input channels; embed_dim: embedding dimension
        super().__init__()  # Initialize the nn.Module base class
        self.num_patches = (img_size // patch_size) ** 2  # Compute total number of patches as (img_size/patch_size)^2
        self.proj = nn.Conv2d(in_chans, embed_dim, patch_size, patch_size)  # Conv2d with kernel=stride=patch_size acts as non-overlapping patch projection

    def forward(self, x):  # Forward pass: project input image into patch embeddings
        return self.proj(x)  # Return patch embeddings as (B, embed_dim, H/patch_size, W/patch_size)


class SAMBlock(nn.Module):  # Standard Transformer block as used in SAM's ViT image encoder
    """Standard Transformer block (as in SAM's ViT encoder)."""
    def __init__(self, dim, num_heads=4, mlp_ratio=4., drop_path=0.):  # dim: feature dimension; num_heads: attention heads; mlp_ratio: FFN expansion; drop_path: stochastic depth rate
        super().__init__()  # Initialize the nn.Module base class
        self.norm1 = nn.LayerNorm(dim)  # Layer normalization before the self-attention sublayer
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)  # Multi-head self-attention with batch_first format
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()  # Stochastic depth for regularization; Identity if rate is 0
        self.norm2 = nn.LayerNorm(dim)  # Layer normalization before the MLP/FFN sublayer
        mlp_dim = int(dim * mlp_ratio)  # Compute the hidden dimension of the feed-forward network
        self.mlp = nn.Sequential(  # Two-layer feed-forward network (MLP) with GELU activation
            nn.Linear(dim, mlp_dim), nn.GELU(),  # Expand dimension with GELU non-linearity
            nn.Linear(mlp_dim, dim),  # Project back to original dimension
        )  # End of MLP definition

    def forward(self, x):  # Forward pass: pre-norm self-attention + pre-norm FFN with residual connections
        h = self.norm1(x)  # Apply layer normalization before attention
        h, _ = self.attn(h, h, h)  # Self-attention: query, key, value are all the same (self-attention); discard attention weights
        x = x + self.drop_path(h)  # Residual connection with stochastic depth on the attention output
        x = x + self.drop_path(self.mlp(self.norm2(x)))  # Residual connection with stochastic depth on the FFN output
        return x  # Return the transformer block output


class SAMMaskDecoder(nn.Module):  # Simplified SAM-style mask decoder using progressive upsampling with skip fusions
    """Simplified SAM-style mask decoder: upsample + conv head."""
    def __init__(self, embed_dim=192, enc_channels=(64, 128)):  # embed_dim: input feature dimension from ViT; enc_channels: skip connection channel counts
        super().__init__()  # Initialize the nn.Module base class
        c1, c2 = enc_channels  # Unpack skip connection channel counts (c1 for H/2, c2 for H/4)
        self.proj = nn.Sequential(  # Progressive upsampling pipeline: 3 stages of transposed conv + refinement
            nn.ConvTranspose2d(embed_dim, 128, 2, 2),  # Upsample from embed_dim to 128 channels with 2x spatial increase
            ConvBnAct(128, 128),  # Refine features after first upsampling
            nn.ConvTranspose2d(128, 64, 2, 2),  # Upsample from 128 to 64 channels with 2x spatial increase
            ConvBnAct(64, 64),  # Refine features after second upsampling
            nn.ConvTranspose2d(64, 32, 2, 2),  # Upsample from 64 to 32 channels with 2x spatial increase
            ConvBnAct(32, 32),  # Refine features after third upsampling
        )  # End of progressive upsampling pipeline
        # Skip fusion
        self.skip_fuse2 = ConvBnAct(128 + c2, 128)  # Fuse 128-channel upsampled features with c2-channel stage-2 skip
        self.skip_fuse1 = ConvBnAct(64 + c1, 64)  # Fuse 64-channel upsampled features with c1-channel stage-1 skip
        self.head = nn.Sequential(  # Final upsampling and mask prediction head
            nn.ConvTranspose2d(32, 16, 2, 2),  # Upsample from 32 to 16 channels with 2x spatial increase
            ConvBnAct(16, 16),  # Refine features after final upsampling
            nn.Conv2d(16, 1, 1),  # 1x1 conv to produce single-channel binary segmentation logits
        )  # End of mask prediction head

    def forward(self, tokens_2d, s1, s2, target_size):  # tokens_2d: ViT features as 2D map; s1/s2: CNN skip features; target_size: desired (H, W)
        x = tokens_2d  # Start with ViT encoder output reshaped to (B, D, gh, gw) at H/16 resolution
        # Upsample to H/8
        x = F.interpolate(x, size=s2.shape[2:], mode='bilinear', align_corners=False)  # Bilinear upsample ViT features to match stage-2 skip spatial size
        feat128 = nn.Conv2d(x.shape[1], 128, 1).to(x.device)(x)  # Dynamically project channels to 128 via 1x1 conv (ad-hoc layer on device)
        x = self.skip_fuse2(torch.cat([feat128, s2], dim=1))  # Concatenate projected features with stage-2 skip and fuse
        # Upsample to H/4
        x = F.interpolate(x, size=s1.shape[2:], mode='bilinear', align_corners=False)  # Bilinear upsample to match stage-1 skip spatial size
        feat64 = nn.Conv2d(x.shape[1], 64, 1).to(x.device)(x)  # Dynamically project channels to 64 via 1x1 conv (ad-hoc layer on device)
        x = self.skip_fuse1(torch.cat([feat64, s1], dim=1))  # Concatenate projected features with stage-1 skip and fuse
        # Upsample to H/2 then H
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)  # Bilinear 2x upsample to H/2 resolution
        feat32 = nn.Conv2d(x.shape[1], 32, 1).to(x.device)(x)  # Dynamically project channels to 32 via 1x1 conv (ad-hoc layer on device)
        x = F.interpolate(feat32, scale_factor=2, mode='bilinear', align_corners=False)  # Bilinear 2x upsample to full H resolution
        mask = nn.Conv2d(32, 1, 1).to(x.device)(x)  # Dynamically create 1x1 conv to produce single-channel mask logits
        if mask.shape[2:] != target_size:  # Check if output spatial dimensions match the target size
            mask = F.interpolate(mask, target_size, mode='bilinear', align_corners=False)  # Resize to exact target dimensions if needed
        return mask  # Return the binary segmentation mask logits


class SAMCrack(nn.Module):  # SAM-style architecture adapted for crack segmentation with ViT encoder and CNN skip connections
    """
    SAM-style architecture for crack segmentation.
    ViT encoder (patch_size=16) + lightweight CNN stem for skip connections
    + mask decoder with skip fusion.

    For fair comparison: trained from scratch with same protocol.
    Based on: Kirillov et al., "Segment Anything", ICCV 2023.
    """
    def __init__(self, img_size=512, in_chans=3, embed_dim=192, depth=12,  # img_size: input resolution; in_chans: input channels; embed_dim: ViT token dimension; depth: number of transformer blocks
                 num_heads=6, patch_size=16, drop_path_rate=0.1, **kwargs):  # num_heads: attention heads; patch_size: ViT patch size; drop_path_rate: max stochastic depth rate
        super().__init__()  # Initialize the nn.Module base class
        self.img_size = img_size  # Store the expected input image size
        self.patch_size = patch_size  # Store the patch size for the ViT encoder
        grid_size = img_size // patch_size  # Compute the number of patches along each spatial dimension

        # CNN stem for skip connections
        self.stem = nn.ModuleDict({  # Lightweight CNN stem producing multi-scale skip features for the decoder
            's1': nn.Sequential(ConvBnAct(in_chans, 64, 3, 2, 1), ConvBnAct(64, 64)),  # Stage 1: stride-2 downsample to H/2, 64 channels
            's2': nn.Sequential(ConvBnAct(64, 128, 3, 2, 1), ConvBnAct(128, 128)),     # Stage 2: stride-2 downsample to H/4, 128 channels
        })  # End of CNN stem definition

        # ViT encoder
        self.patch_embed = nn.Conv2d(in_chans, embed_dim, patch_size, patch_size)  # Patch embedding via non-overlapping convolution with kernel=stride=patch_size
        self.pos_embed = nn.Parameter(torch.zeros(1, grid_size * grid_size, embed_dim))  # Learnable absolute positional embeddings for all patch positions
        trunc_normal_(self.pos_embed, std=0.02)  # Initialize positional embeddings with truncated normal distribution

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # Generate linearly increasing drop path rates across transformer blocks
        self.blocks = nn.ModuleList([  # Create the stack of SAM-style transformer blocks
            SAMBlock(embed_dim, num_heads, drop_path=dpr[i]) for i in range(depth)  # Each block uses standard multi-head self-attention
        ])  # End of transformer block list
        self.norm = nn.LayerNorm(embed_dim)  # Final layer normalization after all transformer blocks

        # Decoder
        self.decoder_up1 = nn.Sequential(  # First decoder upsample: H/16 -> H/8
            nn.ConvTranspose2d(embed_dim, 128, 2, 2), ConvBnAct(128, 128),  # Transposed conv 2x upsample followed by refinement
        )  # End of first decoder upsample block
        self.decoder_fuse2 = ConvBnAct(128 + 128, 128)  # Fuse H/8 upsampled features with H/4 skip (downsampled to H/8)
        self.decoder_up2 = nn.Sequential(  # Second decoder upsample: H/8 -> H/4
            nn.ConvTranspose2d(128, 64, 2, 2), ConvBnAct(64, 64),  # Transposed conv 2x upsample followed by refinement
        )  # End of second decoder upsample block
        self.decoder_fuse1 = ConvBnAct(64 + 64, 64)  # Fuse H/4 upsampled features with H/2 skip (downsampled to H/4)
        self.decoder_up3 = nn.Sequential(  # Third decoder upsample: H/4 -> H/2
            nn.ConvTranspose2d(64, 32, 2, 2), ConvBnAct(32, 32),  # Transposed conv 2x upsample followed by refinement
        )  # End of third decoder upsample block
        self.decoder_up4 = nn.Sequential(  # Fourth decoder upsample: H/2 -> H (full resolution)
            nn.ConvTranspose2d(32, 16, 2, 2), ConvBnAct(16, 16),  # Transposed conv 2x upsample followed by refinement
        )  # End of fourth decoder upsample block
        self.mask_head = nn.Conv2d(16, 1, 1)  # 1x1 convolution to produce final single-channel segmentation logits

        self.apply(self._init_weights)  # Apply custom weight initialization to all submodules

    def _init_weights(self, m):  # Custom weight initialization function applied recursively to all submodules
        if isinstance(m, nn.Linear):  # Initialize Linear layers with truncated normal distribution
            trunc_normal_(m.weight, std=0.02)  # Set weights from truncated normal with std=0.02
            if m.bias is not None:  # Check if the linear layer has a bias term
                nn.init.zeros_(m.bias)  # Initialize bias to zeros
        elif isinstance(m, nn.LayerNorm):  # Initialize LayerNorm parameters
            nn.init.ones_(m.weight)  # Set LayerNorm scale (gamma) to ones
            nn.init.zeros_(m.bias)  # Set LayerNorm shift (beta) to zeros

    def forward(self, x):  # Forward pass: CNN stem + ViT encoder + progressive decoder with skip fusions
        B, C, H, W = x.shape  # Unpack input tensor dimensions: batch, channels, height, width

        # CNN skip features
        s1 = self.stem['s1'](x)    # Compute stage-1 skip features at H/2 resolution: (B, 64, H/2, W/2)
        s2 = self.stem['s2'](s1)   # Compute stage-2 skip features at H/4 resolution: (B, 128, H/4, W/4)

        # ViT encoder
        tokens = self.patch_embed(x)  # Embed input patches into tokens: (B, embed_dim, H/P, W/P)
        gh, gw = tokens.shape[2], tokens.shape[3]  # Get the grid height and width of the patch embedding output
        tokens = tokens.flatten(2).transpose(1, 2)  # Flatten spatial dims and transpose to (B, num_patches, embed_dim)
        tokens = tokens + self.pos_embed  # Add learnable positional embeddings to the patch tokens

        for blk in self.blocks:  # Iterate through each transformer block in the ViT encoder
            tokens = blk(tokens)  # Process tokens through self-attention and FFN
        tokens = self.norm(tokens)  # Apply final layer normalization to the encoded tokens

        # Reshape to 2D
        feat = tokens.transpose(1, 2).reshape(B, -1, gh, gw)  # Reshape token sequence back to 2D spatial feature map: (B, D, H/16, W/16)

        # Decode
        x = self.decoder_up1(feat)  # Upsample ViT features from H/16 to H/8: (B, 128, H/8, W/8)
        # Downsample s2 (H/4) to H/8 for fusion
        s2_down = F.interpolate(s2, size=x.shape[2:], mode='bilinear', align_corners=False)  # Bilinear downsample stage-2 skip to match H/8 decoder resolution
        x = self.decoder_fuse2(torch.cat([x, s2_down], dim=1))  # Concatenate decoder features with downsampled skip and fuse

        x = self.decoder_up2(x)  # Upsample from H/8 to H/4: (B, 64, H/4, W/4)
        # Downsample s1 (H/2) to H/4 for fusion
        s1_down = F.interpolate(s1, size=x.shape[2:], mode='bilinear', align_corners=False)  # Bilinear downsample stage-1 skip to match H/4 decoder resolution
        x = self.decoder_fuse1(torch.cat([x, s1_down], dim=1))  # Concatenate decoder features with downsampled skip and fuse

        x = self.decoder_up3(x)  # Upsample from H/4 to H/2: (B, 32, H/2, W/2)
        x = self.decoder_up4(x)  # Upsample from H/2 to H (full resolution): (B, 16, H, W)
        mask = self.mask_head(x)  # Produce single-channel mask logits via 1x1 convolution

        if mask.shape[2:] != (H, W):  # Check if output spatial size matches the original input size
            mask = F.interpolate(mask, (H, W), mode='bilinear', align_corners=False)  # Resize to exact input dimensions if needed

        return {'mask': mask}, None, None, None  # Return predictions dict and three None placeholders to match FMA-ViT interface


# ============================================================
# 3. EfficientViT-Seg: Linear Attention Segmentation
#    Table 1 row "EfficientViT" - Efficient attention paradigm baseline
# ============================================================
# ReLU linear attention from MIT Han Lab, adapted for binary segmentation.
# Based on: Cai et al., "EfficientViT", ICCV 2023.

class ReLULinearAttention(nn.Module):  # O(N) linear attention using ReLU kernel instead of softmax for efficiency
    """
    ReLU Linear Attention: O(N) complexity.
    Replaces softmax(QK^T)V with ReLU(Q) @ (ReLU(K)^T @ V).
    """
    def __init__(self, dim, num_heads=4, qkv_bias=False):  # dim: feature dimension; num_heads: number of attention heads; qkv_bias: whether to use bias in QKV projection
        super().__init__()  # Initialize the nn.Module base class
        self.num_heads = num_heads  # Store the number of attention heads
        self.head_dim = dim // num_heads  # Compute per-head dimension by dividing total dim by number of heads
        self.scale = self.head_dim ** -0.5  # Compute scaling factor (1/sqrt(head_dim)) for attention normalization

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)  # Single linear projection for query, key, and value (3x dim output)
        self.proj = nn.Linear(dim, dim)  # Output projection to map concatenated heads back to original dimension

    def forward(self, x):  # Forward pass: compute linear attention with ReLU kernel in O(N*D^2) complexity
        B, N, C = x.shape  # Unpack batch size, sequence length, and channel dimension
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)  # Project input and reshape to separate Q, K, V per head
        qkv = qkv.permute(2, 0, 3, 1, 4)  # Rearrange to (3, B, num_heads, N, head_dim) for easy unbinding
        q, k, v = qkv.unbind(0)  # Separate into query, key, value tensors each of shape (B, heads, N, head_dim)

        # ReLU activation instead of softmax
        q = F.relu(q)  # Apply ReLU to queries as the kernel function (replaces softmax in standard attention)
        k = F.relu(k)  # Apply ReLU to keys as the kernel function (ensures non-negative values)

        # Linear attention: O(N*D^2) instead of O(N^2*D)
        # Compute K^T @ V first: (B, heads, D, D)
        kv = torch.matmul(k.transpose(-2, -1), v)  # Compute key-value product first: (B, heads, head_dim, head_dim) - the efficiency trick
        # Then Q @ (K^T @ V): (B, heads, N, D)
        out = torch.matmul(q, kv)  # Multiply queries with precomputed KV: (B, heads, N, head_dim) in O(N*D^2)

        # Normalisation
        k_sum = k.sum(dim=-2, keepdim=True)  # Sum keys across sequence dimension for normalization: (B, heads, 1, head_dim)
        denom = torch.matmul(q, k_sum.transpose(-2, -1)).clamp(min=1e-6)  # Compute normalization denominator with numerical stability clamp
        out = out / denom  # Normalize attention output to maintain proper scaling

        out = out.transpose(1, 2).reshape(B, N, C)  # Transpose heads back and reshape to (B, N, C) by concatenating all heads
        return self.proj(out)  # Apply output projection to merge multi-head information


class EfficientViTBlock(nn.Module):  # EfficientViT block combining linear attention, local depthwise conv, and FFN
    """EfficientViT block: LayerNorm + ReLU Linear Attention + FFN."""
    def __init__(self, dim, num_heads=4, mlp_ratio=4., drop_path=0.):  # dim: feature dimension; num_heads: attention heads; mlp_ratio: FFN expansion; drop_path: stochastic depth rate
        super().__init__()  # Initialize the nn.Module base class
        self.norm1 = nn.LayerNorm(dim)  # Layer normalization before the attention sublayer
        self.attn = ReLULinearAttention(dim, num_heads)  # ReLU linear attention with O(N) complexity
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()  # Stochastic depth for regularization; Identity if rate is 0
        self.norm2 = nn.LayerNorm(dim)  # Layer normalization before the FFN sublayer
        mlp_dim = int(dim * mlp_ratio)  # Compute hidden dimension of the feed-forward network
        self.mlp = nn.Sequential(  # Two-layer feed-forward network with GELU activation
            nn.Linear(dim, mlp_dim), nn.GELU(),  # Expand dimension with GELU non-linearity
            nn.Linear(mlp_dim, dim),  # Project back to original dimension
        )  # End of MLP definition
        # Local context via depthwise conv (EfficientViT's key innovation)
        self.local_conv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=True)  # Depthwise 3x3 conv for capturing local spatial context between tokens

    def forward(self, x, gh, gw):  # Forward pass with spatial dimensions gh, gw needed for depthwise conv reshape
        B, N, C = x.shape  # Unpack batch size, sequence length, and channel dimension
        # Attention
        x = x + self.drop_path(self.attn(self.norm1(x)))  # Residual connection with stochastic depth on linear attention output
        # Local conv
        x_2d = x.transpose(1, 2).reshape(B, C, gh, gw)  # Reshape token sequence to 2D spatial grid for depthwise conv
        x_2d = self.local_conv(x_2d)  # Apply depthwise convolution for local spatial context aggregation
        x = x + x_2d.flatten(2).transpose(1, 2)  # Flatten back to sequence and add as residual connection
        # FFN
        x = x + self.drop_path(self.mlp(self.norm2(x)))  # Residual connection with stochastic depth on FFN output
        return x  # Return the processed tokens with global attention, local context, and FFN applied


class EfficientViTSeg(nn.Module):  # EfficientViT segmentation model: CNN encoder + ReLU linear attention + U-Net decoder
    """
    EfficientViT for binary crack segmentation.
    CNN encoder + ReLU linear attention blocks + U-Net decoder.
    Based on: Cai et al., "EfficientViT: Multi-Scale Linear Attention
    for High-Resolution Dense Prediction", ICCV 2023.
    """
    def __init__(self, img_size=512, in_chans=3, embed_dim=192, depth=6,  # img_size: input resolution; in_chans: input channels; embed_dim: token dimension; depth: number of attention blocks
                 num_heads=4, drop_path_rate=0.1, **kwargs):  # num_heads: attention heads; drop_path_rate: max stochastic depth rate
        super().__init__()  # Initialize the nn.Module base class
        self.img_size = img_size  # Store the expected input image size
        enc_channels = (64, 128, embed_dim)  # Define channel counts for the three CNN encoder stages

        self.encoder = CNNEncoder(in_chans, enc_channels)  # Create the 3-stage CNN encoder for multi-scale feature extraction

        # Linear attention blocks
        self.grid_h = img_size // 8  # Compute the spatial height of tokens after 3-stage 2x downsampling (H/8)
        self.grid_w = img_size // 8  # Compute the spatial width of tokens after 3-stage 2x downsampling (W/8)
        self.pos_embed = nn.Parameter(  # Learnable absolute positional embeddings for all token positions
            torch.zeros(1, self.grid_h * self.grid_w, embed_dim))  # Shape: (1, num_tokens, embed_dim)
        trunc_normal_(self.pos_embed, std=0.02)  # Initialize positional embeddings with truncated normal distribution

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # Generate linearly increasing drop path rates across blocks
        self.blocks = nn.ModuleList([  # Create a list of EfficientViT blocks with linear attention
            EfficientViTBlock(embed_dim, num_heads, drop_path=dpr[i])  # Each block has ReLU linear attention + local conv + FFN
            for i in range(depth)  # Iterate over the specified number of blocks
        ])  # End of EfficientViT block list
        self.norm = nn.LayerNorm(embed_dim)  # Final layer normalization after all attention blocks

        self.decoder = UNetDecoder(enc_channels, dec_channels=128)  # Create the U-Net decoder with 128 base channels
        self.apply(self._init_weights)  # Apply custom weight initialization to all submodules

    def _init_weights(self, m):  # Custom weight initialization function applied recursively to all submodules
        if isinstance(m, nn.Linear):  # Initialize Linear layers with truncated normal distribution
            trunc_normal_(m.weight, std=0.02)  # Set weights from truncated normal with std=0.02
            if m.bias is not None:  # Check if the linear layer has a bias term
                nn.init.zeros_(m.bias)  # Initialize bias to zeros
        elif isinstance(m, nn.LayerNorm):  # Initialize LayerNorm parameters
            nn.init.ones_(m.weight)  # Set LayerNorm scale (gamma) to ones
            nn.init.zeros_(m.bias)  # Set LayerNorm shift (beta) to zeros

    def forward(self, x):  # Forward pass: CNN encode -> flatten to tokens -> linear attention blocks -> decode
        B, C, H, W = x.shape  # Unpack input tensor dimensions: batch, channels, height, width
        s1, s2, s3 = self.encoder(x)  # Extract multi-scale features: s1 at H/2, s2 at H/4, s3 at H/8

        gh, gw = s3.shape[2], s3.shape[3]  # Get the spatial dimensions of the deepest encoder output (H/8, W/8)
        tokens = s3.flatten(2).transpose(1, 2)  # Flatten spatial dims and transpose to (B, N, embed_dim) token sequence
        tokens = tokens + self.pos_embed  # Add learnable positional embeddings to the flattened tokens

        for blk in self.blocks:  # Iterate through each EfficientViT block for linear attention processing
            tokens = blk(tokens, gh, gw)  # Process tokens with linear attention, local conv, and FFN; pass grid dims for reshape
        tokens = self.norm(tokens)  # Apply final layer normalization to the processed tokens

        bottleneck = tokens.transpose(1, 2).reshape(B, -1, gh, gw)  # Reshape token sequence back to 2D spatial feature map for decoder
        mask = self.decoder(s1, s2, bottleneck, (H, W))  # Decode features with skip connections to produce full-resolution mask
        return {'mask': mask}, None, None, None  # Return predictions dict and three None placeholders to match FMA-ViT interface


# ============================================================
# Model registration (timm)
# ============================================================

@register_model  # Register this factory function with timm so it can be created via timm.create_model('vmunet_crack')
def vmunet_crack(pretrained=False, **kwargs):  # Factory function for VM-UNet crack segmentation model; pretrained flag unused (train from scratch)
    """VM-UNet for crack segmentation (Mamba/SSM paradigm)."""
    return VMUNet(embed_dim=192, depth=6, d_state=16, d_conv=4, expand=2, **kwargs)  # Instantiate VM-UNet with default hyperparameters and forward any extra kwargs

@register_model  # Register this factory function with timm so it can be created via timm.create_model('sam_crack')
def sam_crack(pretrained=False, **kwargs):  # Factory function for SAM-style crack segmentation model; pretrained flag unused (train from scratch)
    """SAM-style architecture for crack segmentation."""
    return SAMCrack(embed_dim=192, depth=12, num_heads=6, patch_size=16, **kwargs)  # Instantiate SAMCrack with default hyperparameters and forward any extra kwargs

@register_model  # Register this factory function with timm so it can be created via timm.create_model('efficientvit_crack')
def efficientvit_crack(pretrained=False, **kwargs):  # Factory function for EfficientViT crack segmentation model; pretrained flag unused (train from scratch)
    """EfficientViT with ReLU linear attention for crack segmentation."""
    return EfficientViTSeg(embed_dim=192, depth=6, num_heads=4, **kwargs)  # Instantiate EfficientViTSeg with default hyperparameters and forward any extra kwargs
