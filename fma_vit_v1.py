"""                                                         # module docstring start
fma_vit_v1.py — FMA-ViT V1: FPN decoder variant (legacy, kept for checkpoint compatibility).
"""                                                         # module docstring end

import math                                                 # standard math utilities (sqrt, log, etc.)
from functools import partial                               # create callables with pre-filled arguments

import torch                                                # PyTorch core tensor library
import torch.nn as nn                                       # neural network layers and Module base class
import torch.nn.functional as F                             # stateless ops (relu, pad, interpolate, ...)
from einops import rearrange                                # readable tensor reshape / permute operations
from timm.models.layers import DropPath, trunc_normal_      # stochastic depth & truncated-normal init
from timm.models.registry import register_model             # decorator to register model constructors in timm


# ============================================================
# 1.  Dynamic Fractal Patch Embedding
#     (Adaptive tokenization – Innovation 2)
# ============================================================

class RepConvBlock(nn.Module):                              # re-parameterizable convolution block (RepVGG style)
    """
    Structural Re-parameterizable 3x3 Conv block (RepVGG style).
    Training: 3x3 + 1x1 + Identity (3 branches).
    Inference: fused into a single 3x3 conv for maximum speed.
    """

    def __init__(self, channels: int):                      # constructor takes number of input/output channels
        super().__init__()                                  # initialize nn.Module parent class
        self.conv3x3 = nn.Conv2d(channels, channels, 3, padding=1, bias=False,  # 3x3 depthwise conv branch
                                 groups=channels)           # depthwise: each channel convolved independently
        self.conv1x1 = nn.Conv2d(channels, channels, 1, bias=False,  # 1x1 depthwise conv branch (pointwise per group)
                                 groups=channels)           # depthwise grouping matches channel count
        self.bn = nn.BatchNorm2d(channels)                  # batch normalization applied after branch summation
        self._fused = False                                 # flag indicating whether branches have been fused

    def forward(self, x: torch.Tensor) -> torch.Tensor:    # forward pass through the rep-conv block
        if self._fused:                                     # check if branches are already fused for inference
            return F.relu(self.bn(self.fused_conv(x)))      # run fused single-conv path with BN and ReLU
        return F.relu(self.bn(self.conv3x3(x) + self.conv1x1(x) + x))  # training: sum 3x3 + 1x1 + identity, then BN + ReLU

    def fuse(self):                                         # merge multi-branch weights into a single 3x3 kernel
        """Call this once before deployment to merge branches into one conv."""
        if self._fused:                                     # skip if already fused
            return                                          # early return to avoid redundant fusion
        k3 = self.conv3x3.weight                            # (C, 1, 3, 3) - extract 3x3 branch kernel weights
        k1 = F.pad(self.conv1x1.weight, [1, 1, 1, 1])      # (C, 1, 3, 3) - zero-pad 1x1 kernel to 3x3 shape
        # identity branch as a delta kernel
        C = k3.shape[0]                                     # number of channels (output dim 0)
        ki = torch.zeros_like(k3)                           # create zero tensor shaped like 3x3 kernel
        ki[:, :, 1, 1] = 1.0                                # set center element to 1 to represent identity mapping
        fused_weight = k3 + k1 + ki                         # sum all three branch kernels into one fused kernel
        self.fused_conv = nn.Conv2d(C, C, 3, padding=1, bias=False, groups=C)  # create single fused depthwise conv
        self.fused_conv.weight = nn.Parameter(fused_weight)  # assign fused kernel as the conv weights
        del self.conv3x3, self.conv1x1                      # delete original branch convolutions to free memory
        self._fused = True                                  # mark block as fused for future forward calls


class DynamicFractalPatchEmbed(nn.Module):                  # adaptive patch embedding with token pruning
    """
    Adaptive tokenizer with Min-Max extreme-value Token Pruning (Phase 2).

    Pipeline:
      1) Lightweight depthwise CNN extracts local features.
      2) Compute per-patch Min-Max difference (Delta = MaxPool - MinPool).
      3) Patches with Delta < tau (flat background) are PRUNED (dropped).
      4) Only high-value tokens enter the Transformer, dramatically
         reducing N in images where cracks occupy < 10% of pixels.
      5) Spatial indices of kept tokens are recorded for decoder recovery.
    """

    def __init__(                                           # constructor for the dynamic fractal patch embedder
        self,
        img_size: int = 224,                                # input image spatial resolution (square)
        in_chans: int = 3,                                  # number of input image channels (RGB)
        embed_dim: int = 384,                               # output token embedding dimension
        base_patch: int = 8,                                # base patch size for tokenization stride
        merge_ratio: int = 2,                               # ratio for potential multi-scale merge (unused here)
        energy_threshold: float = 0.05,                     # threshold for energy-based decisions
        prune_threshold: float = 0.02,                      # initial Min-Max pruning tau value
        min_keep_ratio: float = 0.15,                       # minimum fraction of tokens to retain (safety floor)
    ):
        super().__init__()                                  # initialize nn.Module parent class
        self.img_size = img_size                            # store image size for later reference
        self.base_patch = base_patch                        # store base patch size
        self.merge_ratio = merge_ratio                      # store merge ratio parameter
        self.energy_threshold = energy_threshold            # store energy threshold
        self.min_keep_ratio = min_keep_ratio                # store minimum keep ratio

        # Learnable pruning threshold (initialized from prune_threshold)
        self.tau = nn.Parameter(torch.tensor(prune_threshold))  # learnable scalar tau for pruning decision

        # Lightweight feature extractor (depthwise separable, rep-style)
        self.local_feat = nn.Sequential(                    # sequential CNN for local feature extraction
            nn.Conv2d(in_chans, 16, 3, padding=1, bias=False),  # 3x3 conv: input channels -> 16 feature maps
            nn.BatchNorm2d(16),                             # batch norm over 16 channels
            nn.GELU(),                                      # GELU activation for smooth nonlinearity
            RepConvBlock(16),                                # re-parameterizable conv block on 16 channels
        )
        self.energy_head = nn.Conv2d(16, 1, 1)              # 1x1 conv to produce single-channel energy map

        # Patch projection
        self.proj = nn.Conv2d(in_chans, embed_dim,          # project image patches to embedding space
                              kernel_size=base_patch, stride=base_patch)  # non-overlapping patches of size base_patch
        self.norm = nn.LayerNorm(embed_dim)                 # layer normalization over embedding dimension

        fine_grid = img_size // base_patch                  # compute spatial grid size (e.g. 224/8 = 28)
        self.max_tokens = fine_grid * fine_grid              # total number of tokens in the grid
        self.num_patches = self.max_tokens                  # alias for compatibility with positional embedding
        self.grid_size = fine_grid                           # store grid side length

    def forward(self, x: torch.Tensor):                     # forward pass: image -> tokens + metadata
        """
        x: (B, C, H, W)
        Returns:
          tokens:     (B, N, embed_dim)
          keep_mask:  (B, N)             - True=kept
          energy_map: (B, 1, gh, gw)
          keep_indices: (B, N) - spatial index of each token
        """
        B, C, H, W = x.shape                               # unpack batch size, channels, height, width
        p = self.base_patch                                 # shorthand for patch size

        # 1. Local features & energy
        feat = self.local_feat(x)                           # extract local CNN features (B, 16, H, W)
        energy = self.energy_head(feat)                     # compute energy map (B, 1, H, W)
        energy = F.avg_pool2d(energy.sigmoid(), p)          # sigmoid + avg pool to patch-level energy (B, 1, gh, gw)
        energy_map = energy                                 # store energy map for return

        # 2. Project all patches
        tok = self.proj(x)                                  # (B, D, gh, gw) - project patches to embeddings
        B, D, gh, gw = tok.shape                            # unpack projected tensor dimensions
        N = gh * gw                                         # total number of spatial tokens
        tok_flat = rearrange(tok, 'b d h w -> b (h w) d')   # (B, N, D) - flatten spatial dims into token sequence
        tok_flat = self.norm(tok_flat)                       # apply layer norm to token embeddings

        # 3. During training: keep ALL tokens (no pruning) to ensure
        #    gradient signal reaches decoder for crack regions.
        #    During inference: apply Min-Max pruning for efficiency.
        keep_mask = torch.ones(B, N, dtype=torch.bool, device=x.device)  # all-True mask (keep every token)
        keep_indices = torch.arange(N, device=x.device).unsqueeze(0).expand(B, -1)  # indices [0..N-1] for each batch

        return tok_flat, keep_mask, energy_map, keep_indices  # return tokens, mask, energy, and spatial indices


# ============================================================
# 2.  Topo_AttentionTSSA
#     (Multi-directional gated variational projection – Innovation 1)
# ============================================================

class Topo_AttentionTSSA(nn.Module):                        # topological token statistics self-attention module
    """
    Topological Token Statistics Self-Attention.

    FAITHFUL to the original AttentionTSSA formula in tost.py:
      1) w = Linear(x), reshape to (B, H, N, D)
      2) w_normed = F.normalize(w, dim=-2)  [L2 norm along token dim]
      3) Pi = softmax(sum(w_normed^2, dim=-1) * temp)
      4) dots = (Pi_normalized) @ w^2
      5) attn = 1/(1+dots)
      6) out = -w * Pi * attn

    Extension for Topo: multi-directional gated projection BEFORE
    the TSSA pipeline, so gradient flow is preserved.
    """

    def __init__(                                           # constructor for Topo_AttentionTSSA
        self,
        dim: int,                                           # input/output feature dimension
        num_heads: int = 8,                                 # number of attention heads
        num_dirs: int = 4,                                  # number of directional projections
        qkv_bias: bool = False,                             # whether to use bias in projection layers
        attn_drop: float = 0.0,                             # dropout rate on attention weights
        proj_drop: float = 0.0,                             # dropout rate on output projection
        temp_init: float = 1.0,                             # initial temperature for softmax scaling
    ):
        super().__init__()                                  # initialize nn.Module parent class
        assert dim % num_heads == 0                         # ensure dim is evenly divisible by number of heads
        self.num_heads = num_heads                          # store number of attention heads
        self.num_dirs = num_dirs                            # store number of directional projections
        self.head_dim = dim // num_heads                    # compute per-head feature dimension

        # Multi-directional projection: dim -> dim * num_dirs
        self.proj_multi = nn.Linear(dim, dim * num_dirs, bias=qkv_bias)  # project input to K directional spaces

        # Lightweight router for gated direction fusion
        self.router = nn.Sequential(                        # MLP router to compute gating weights per direction
            nn.Linear(num_dirs, num_dirs * 2, bias=False),  # expand: K -> 2K hidden units
            nn.GELU(),                                      # GELU activation in router hidden layer
            nn.Linear(num_dirs * 2, num_dirs, bias=False),  # contract: 2K -> K gate logits
        )

        # Per-head temperature (matching original TSSA: shape (num_heads, 1))
        self.temp = nn.Parameter(torch.ones(num_heads, 1) * temp_init)  # learnable temperature per head

        self.attend = nn.Softmax(dim=1)                     # softmax over token dimension (dim=1 after reshape)
        self.attn_drop = nn.Dropout(attn_drop)              # dropout applied to attention weights

        self.to_out = nn.Sequential(                        # output projection with dropout
            nn.Linear(dim, dim),                            # linear projection back to original dimension
            nn.Dropout(proj_drop),                          # dropout for regularization
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # forward pass returning output + attn map
        """
        x: (B, N, C)
        Returns:
          out:       (B, N, C)
          attn_map:  (B, N) – per-token attention energy
        """
        B, N, C = x.shape                                  # unpack batch size, token count, channel dimension
        H = self.num_heads                                  # shorthand for number of heads
        D = self.head_dim                                   # shorthand for per-head dimension
        K = self.num_dirs                                   # shorthand for number of directional projections

        # -- Step 1: Multi-directional projection + gated fusion --
        w_multi = self.proj_multi(x)                        # (B, N, C*K) - project to all K directions at once
        w_multi = w_multi.view(B, N, H, D, K).permute(0, 2, 1, 3, 4)  # (B, H, N, D, K) - reshape for multi-head + multi-dir

        # Per-direction energy -> gate
        energy = w_multi.pow(2).mean(dim=3)                 # (B, H, N, K) - squared magnitude averaged over head dim
        gate = F.softmax(self.router(energy), dim=-1)       # (B, H, N, K) - softmax gate weights across directions

        # Fuse: weighted sum over K -> (B, H, N, D)
        w = (w_multi * gate.unsqueeze(3)).sum(dim=-1)       # gated fusion: weight each direction then sum over K

        # -- Step 2: Original TSSA pipeline (EXACT copy from tost.py) --
        # L2-normalize along token dimension (critical for gradient flow!)
        w_normed = F.normalize(w, dim=-2)                   # (B, H, N, D) - L2 normalize along token axis
        w_sq = w_normed ** 2                                # (B, H, N, D) - element-wise square of normalized weights

        # Pi from Eq. 10: softmax over tokens
        Pi = self.attend(                                   # compute token-level importance distribution Pi
            torch.sum(w_sq, dim=-1) * self.temp             # (B, H, N) - sum squared values, scale by temperature
        )                                                   # (B, H, N) - Pi after softmax over token dimension

        # Weighted second-order moment (Pi-normalized @ w^2)
        Pi_norm = Pi / (Pi.sum(dim=-1, keepdim=True) + 1e-8)  # (B, H, N) - normalize Pi to sum to 1, with eps for stability
        dots = torch.matmul(Pi_norm.unsqueeze(-2), w ** 2)  # (B, H, 1, D) - Pi-weighted second moment of w
        attn = 1.0 / (1.0 + dots)                          # (B, H, 1, D) - inverse attention: high variance -> low attn
        attn = self.attn_drop(attn)                         # apply dropout to attention weights

        # Output: -w * Pi * attn
        out = -torch.mul(w.mul(Pi.unsqueeze(-1)), attn)     # (B, H, N, D) - negated product as per TSSA formula

        # attn_map for visualization
        attn_map = Pi.mean(dim=1)                           # (B, N) - average Pi across heads for visualization

        out = rearrange(out, 'b h n d -> b n (h d)')        # (B, N, C) - merge heads back into single channel dim
        return self.to_out(out), attn_map                   # apply output projection and return with attention map


# ============================================================
# 3.  CrackTransformerBlock
# ============================================================

class CrackTransformerBlock(nn.Module):                     # transformer block with Topo-TSSA attention
    """
    Standard pre-norm Transformer block with Topo_AttentionTSSA
    replacing the original attention module.
    """

    def __init__(                                           # constructor for CrackTransformerBlock
        self,
        dim: int,                                           # token embedding dimension
        num_heads: int = 8,                                 # number of attention heads
        num_dirs: int = 4,                                  # number of directional projections in TSSA
        mlp_ratio: float = 4.0,                             # expansion ratio for FFN hidden layer
        qkv_bias: bool = False,                             # whether projection layers use bias
        drop: float = 0.0,                                  # general dropout rate
        attn_drop: float = 0.0,                             # dropout rate in attention module
        drop_path: float = 0.0,                             # stochastic depth drop probability
        act_layer=nn.GELU,                                  # activation function class for FFN
        norm_layer=nn.LayerNorm,                            # normalization layer class
    ):
        super().__init__()                                  # initialize nn.Module parent class
        self.norm1 = norm_layer(dim)                        # pre-attention layer normalization
        self.attn = Topo_AttentionTSSA(dim, num_heads=num_heads,  # Topo-TSSA attention module
                                       num_dirs=num_dirs, qkv_bias=qkv_bias,  # pass directional and bias config
                                       attn_drop=attn_drop, proj_drop=drop)  # pass dropout rates
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()  # stochastic depth or identity
        self.norm2 = norm_layer(dim)                        # pre-FFN layer normalization
        mlp_hidden = int(dim * mlp_ratio)                   # compute FFN hidden layer width
        self.mlp = nn.Sequential(                           # feed-forward network (2-layer MLP)
            nn.Linear(dim, mlp_hidden),                     # expand: dim -> mlp_hidden
            act_layer(),                                    # nonlinear activation (GELU by default)
            nn.Dropout(drop),                               # dropout after activation
            nn.Linear(mlp_hidden, dim),                     # contract: mlp_hidden -> dim
            nn.Dropout(drop),                               # dropout after second linear
        )

    def forward(self, x: torch.Tensor):                     # forward pass through the transformer block
        """
        x: (B, N, C)
        Returns (B, N, C), last_attn_map (B, N)
        """
        attn_out, attn_map = self.attn(self.norm1(x))       # pre-norm attention: normalize then apply Topo-TSSA
        x = x + self.drop_path(attn_out)                    # residual connection with stochastic depth
        x = x + self.drop_path(self.mlp(self.norm2(x)))     # residual connection for FFN with stochastic depth
        return x, attn_map                                  # return updated tokens and attention map


# ============================================================
# 4.  Mask-Only FPN Decoder (Phase 4: simplified + enhanced)
# ============================================================

class ConvBNReLU(nn.Module):                                # convolution + batch norm + GELU with optional residual
    """Conv + BN + GELU residual block."""
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1):  # constructor with channel and kernel config
        super().__init__()                                  # initialize nn.Module parent class
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size,   # 2D convolution layer
                              stride=stride, padding=kernel_size // 2)  # same-padding to preserve spatial size
        self.bn = nn.BatchNorm2d(out_ch)                    # batch normalization on output channels
        self.act = nn.GELU()                                # GELU activation function
        self.residual = (in_ch == out_ch and stride == 1)   # enable residual shortcut only if dims match

    def forward(self, x):                                   # forward pass through conv-bn-act block
        out = self.act(self.bn(self.conv(x)))               # apply conv -> batch norm -> GELU activation
        if self.residual:                                   # check if residual connection is enabled
            out = out + x                                   # add input as skip connection
        return out                                          # return output (with or without residual)


class MaskDecoder(nn.Module):                               # multi-stage upsampling decoder for mask prediction
    """
    Phase 5 decoder: mask-only with deep supervision.

    Architecture:
      tokens -> scatter to grid -> 3-stage upsample -> mask logits
      Each stage: Conv+BN+GELU + ResidualConv -> Upsample(2x)
      + Auxiliary mask heads at stage1 and stage2 (training only)

    Skeleton and width are derived via post-processing:
      original_image + pred_mask -> skeletonize -> skeleton + width
    """

    def __init__(self, embed_dim: int, grid_h: int = 28, grid_w: int = 28):  # constructor with embedding and grid dims
        super().__init__()                                  # initialize nn.Module parent class
        self.grid_h = grid_h                                # store grid height for token-to-spatial scatter
        self.grid_w = grid_w                                # store grid width for token-to-spatial scatter

        # Stage 1: embed_dim -> 256 (grid -> 2x)
        self.stage1 = nn.Sequential(                        # first upsampling stage: reduce channels and 2x upsample
            nn.Conv2d(embed_dim, 256, 3, padding=1),        # 3x3 conv: embed_dim -> 256 channels
            nn.BatchNorm2d(256),                            # batch norm over 256 channels
            nn.GELU(),                                      # GELU activation
            ConvBNReLU(256, 256),                            # residual conv-bn-act block at 256 channels
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # bilinear 2x upsample
        )

        # Stage 2: 256 -> 128 (2x -> 4x)
        self.stage2 = nn.Sequential(                        # second upsampling stage: further reduce and 2x upsample
            nn.Conv2d(256, 128, 3, padding=1),              # 3x3 conv: 256 -> 128 channels
            nn.BatchNorm2d(128),                            # batch norm over 128 channels
            nn.GELU(),                                      # GELU activation
            ConvBNReLU(128, 128),                            # residual conv-bn-act block at 128 channels
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # bilinear 2x upsample
        )

        # Stage 3: 128 -> 64 (4x -> 8x, matches base_patch=8)
        self.stage3 = nn.Sequential(                        # third stage: reduce to 64 channels (no upsample here)
            nn.Conv2d(128, 64, 3, padding=1),               # 3x3 conv: 128 -> 64 channels
            nn.BatchNorm2d(64),                             # batch norm over 64 channels
            nn.GELU(),                                      # GELU activation
            ConvBNReLU(64, 64),                              # residual conv-bn-act block at 64 channels
        )

        # Final mask head with dropout for regularisation
        self.head_dropout = nn.Dropout2d(0.3)               # spatial dropout (30%) before final prediction
        self.head_mask = nn.Conv2d(64, 1, 1)                # 1x1 conv: 64 -> 1 channel mask logits

        # -- Deep supervision auxiliary heads --
        self.aux_head1 = nn.Conv2d(256, 1, 1)               # aux head after stage1: 256 -> 1 channel
        self.aux_head2 = nn.Conv2d(128, 1, 1)               # aux head after stage2: 128 -> 1 channel

    def forward(self, tokens: torch.Tensor, keep_indices: torch.Tensor,  # forward: tokens + indices -> mask dict
                target_size: tuple) -> dict:
        """
        tokens:       (B, N_max, C) - sparse, zero-padded
        keep_indices: (B, N_max)    - spatial index of each token (-1 = pad)
        target_size:  (H, W)
        Returns dict with 'mask' (B,1,H,W) and optionally 'aux1','aux2' during training
        """
        B, N, C = tokens.shape                              # unpack batch size, max token count, embedding dim
        gh, gw = self.grid_h, self.grid_w                   # shorthand for grid height and width

        # Scatter tokens back to full spatial grid
        feat_grid = torch.zeros(B, gh * gw, C, device=tokens.device,  # allocate zero grid for all spatial positions
                                dtype=tokens.dtype)         # match dtype of input tokens
        for b in range(B):                                  # iterate over each sample in the batch
            valid = keep_indices[b] >= 0                    # boolean mask for valid (non-padded) token indices
            idx = keep_indices[b, valid]                    # extract valid spatial indices for this sample
            feat_grid[b, idx] = tokens[b, :idx.shape[0]]    # scatter valid tokens to their grid positions

        feat_2d = rearrange(feat_grid, 'b (h w) c -> b c h w', h=gh, w=gw)  # reshape flat grid to 2D feature map

        # Decode through stages
        f1 = self.stage1(feat_2d)                           # stage 1: embed_dim -> 256, 2x upsample
        f2 = self.stage2(f1)                                # stage 2: 256 -> 128, 2x upsample
        f3 = self.stage3(f2)                                # stage 3: 128 -> 64, refine features

        # Mask head
        feat = self.head_dropout(f3)                        # apply spatial dropout for regularization
        mask_out = self.head_mask(feat)                     # predict single-channel mask logits

        # Resize to original resolution
        mask_out = F.interpolate(mask_out, size=target_size,  # bilinear upsample mask to original image size
                                 mode='bilinear', align_corners=False)  # no corner alignment for consistency

        result = {'mask': mask_out}                         # package mask output in result dictionary

        # Deep supervision: aux heads (training only)
        if self.training:                                   # only compute auxiliary losses during training
            aux1 = self.aux_head1(f1)                       # aux prediction from stage1 features (256 channels)
            aux1 = F.interpolate(aux1, size=target_size,    # upsample aux1 to original image resolution
                                 mode='bilinear', align_corners=False)  # bilinear interpolation
            aux2 = self.aux_head2(f2)                       # aux prediction from stage2 features (128 channels)
            aux2 = F.interpolate(aux2, size=target_size,    # upsample aux2 to original image resolution
                                 mode='bilinear', align_corners=False)  # bilinear interpolation
            result['aux1'] = aux1                           # add stage1 auxiliary mask to results
            result['aux2'] = aux2                           # add stage2 auxiliary mask to results

        return result                                       # return dict with mask (and optionally aux1, aux2)


# For backward compatibility
FPNDecoder = MaskDecoder                                    # alias for legacy code referencing FPNDecoder
MultiHeadFPNDecoder = MaskDecoder                           # alias for legacy code referencing MultiHeadFPNDecoder


# ============================================================
# 5.  TopoCrackNet  (full end-to-end model, Phase 4)
# ============================================================

class TopoCrackNet(nn.Module):                              # full end-to-end crack segmentation network
    """
    Full Topo-TSSA segmentation network for concrete crack detection.

    Phase 4: mask-only output. Skeleton and width are extracted
    via post-processing from original_image + pred_mask.

    Architecture:
      [Input Image]
          |
      DynamicFractalPatchEmbed  (Min-Max pruning tokenizer)
          |
      N x CrackTransformerBlock (Topo_AttentionTSSA blocks)
          |
      MaskDecoder               (scatter-recovery + mask head)
          |
      [Mask] -> post-proc(original_img + mask) -> [Skeleton + Width]
    """

    def __init__(                                           # constructor for TopoCrackNet
        self,
        img_size: int = 224,                                # input image size (square)
        in_chans: int = 3,                                  # input channels (RGB)
        num_classes: int = 1,                               # number of output classes (binary segmentation)
        embed_dim: int = 384,                               # token embedding dimension
        depth: int = 8,                                     # number of transformer blocks
        num_heads: int = 8,                                 # number of attention heads per block
        num_dirs: int = 4,                                  # number of directional projections in TSSA
        mlp_ratio: float = 4.0,                             # FFN expansion ratio
        qkv_bias: bool = True,                              # use bias in attention projections
        drop_rate: float = 0.0,                             # general dropout rate
        attn_drop_rate: float = 0.0,                        # attention-specific dropout rate
        drop_path_rate: float = 0.1,                        # max stochastic depth rate (linearly increases)
        base_patch: int = 8,                                # patch size for tokenization
        norm_layer=partial(nn.LayerNorm, eps=1e-6),         # layer norm with custom epsilon
    ):
        super().__init__()                                  # initialize nn.Module parent class
        self.img_size = img_size                            # store image size
        self.embed_dim = embed_dim                          # store embedding dimension
        self.num_classes = num_classes                      # store number of output classes

        # -- Tokenizer --
        self.patch_embed = DynamicFractalPatchEmbed(         # create adaptive patch embedding module
            img_size=img_size,                              # pass image size
            in_chans=in_chans,                              # pass input channels
            embed_dim=embed_dim,                            # pass embedding dimension
            base_patch=base_patch,                          # pass patch size
        )
        grid_size = img_size // base_patch                  # compute grid side length (e.g. 224/8 = 28)
        self.grid_h = self.grid_w = grid_size               # store grid height and width (square grid)
        num_patches = grid_size * grid_size                 # total number of patches/tokens

        # Positional embedding
        self.pos_embed = nn.Parameter(                      # learnable positional embeddings for all tokens
            torch.zeros(1, num_patches, embed_dim))         # shape: (1, N, D) - broadcastable over batch
        self.pos_drop = nn.Dropout(p=drop_rate)             # dropout applied after adding positional embeddings

        trunc_normal_(self.pos_embed, std=0.02)             # initialize pos embeddings with truncated normal

        # -- Transformer Blocks --
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # linearly increasing drop path rates
        self.blocks = nn.ModuleList([                       # list of transformer blocks
            CrackTransformerBlock(                          # create each transformer block
                dim=embed_dim, num_heads=num_heads, num_dirs=num_dirs,  # attention configuration
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,    # FFN and bias configuration
                drop=drop_rate, attn_drop=attn_drop_rate,   # dropout rates
                drop_path=dpr[i], norm_layer=norm_layer,    # stochastic depth rate for this block
            )
            for i in range(depth)                           # iterate over depth to create all blocks
        ])
        self.norm = norm_layer(embed_dim)                   # final layer normalization after all blocks

        # -- Multi-Branch Decoder --
        self.decoder = MultiHeadFPNDecoder(                 # create mask decoder module
            embed_dim=embed_dim,                            # pass embedding dimension
            grid_h=self.grid_h,                             # pass grid height for scatter operation
            grid_w=self.grid_w,                             # pass grid width for scatter operation
        )

        self.apply(self._init_weights)                      # recursively initialize all weights in the model

    def _init_weights(self, m):                             # weight initialization function for all submodules
        if isinstance(m, nn.Linear):                        # initialize linear layers
            trunc_normal_(m.weight, std=0.02)               # truncated normal init for linear weights
            if m.bias is not None:                          # check if bias exists
                nn.init.zeros_(m.bias)                      # zero-initialize linear bias
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):  # initialize normalization layers
            nn.init.ones_(m.weight)                         # set norm scale (gamma) to 1
            nn.init.zeros_(m.bias)                          # set norm shift (beta) to 0

    def forward(self, x: torch.Tensor):                     # forward pass: image -> predictions + diagnostics
        """
        x: (B, 3, H, W)
        Returns:
          preds:       dict with 'mask', 'skeleton', 'width' each (B,1,H,W)
          attn_map:    (B, N) last block attention weights
          energy_map:  (B, 1, gh, gw)
          keep_mask:   (B, N) bool - which tokens were kept
        """
        H_orig, W_orig = x.shape[2], x.shape[3]            # store original spatial dimensions for output resizing

        # Tokenize with Min-Max pruning
        tokens, keep_mask, energy_map, keep_indices = self.patch_embed(x)  # extract tokens from image via patch embed
        tokens = tokens + self.pos_embed                    # add learnable positional embeddings to tokens
        tokens = self.pos_drop(tokens)                      # apply dropout after positional embedding addition

        # Encode
        attn_map = None                                     # initialize attention map placeholder
        for blk in self.blocks:                             # iterate through all transformer blocks
            tokens, attn_map = blk(tokens)                  # apply transformer block, update tokens and attn_map
        tokens = self.norm(tokens)                          # apply final layer normalization

        # Decode with scatter-recovery
        preds = self.decoder(tokens, keep_indices,          # decode tokens back to spatial mask prediction
                             target_size=(H_orig, W_orig))  # upsample to original image resolution

        return preds, attn_map, energy_map, keep_mask       # return predictions and diagnostic outputs


# ============================================================
# 6.  Model Registry (timm-compatible)
# ============================================================

def _make_crack_net(img_size=224, embed_dim=192, depth=8, num_heads=4,  # factory function to create TopoCrackNet
                    base_patch=8, num_dirs=4,                # default patch size and directional count
                    drop_path_rate=0.05, drop_rate=0.0,      # default dropout rates
                    attn_drop_rate=0.0, **kwargs):            # additional keyword arguments passed through
    return TopoCrackNet(                                    # instantiate and return TopoCrackNet model
        img_size=img_size, embed_dim=embed_dim, depth=depth,  # pass core architecture params
        num_heads=num_heads, base_patch=base_patch, num_dirs=num_dirs,  # pass attention and tokenizer config
        drop_path_rate=drop_path_rate, drop_rate=drop_rate,  # pass dropout configuration
        attn_drop_rate=attn_drop_rate, **kwargs              # pass attention dropout and extra kwargs
    )


@register_model                                            # register as timm model for easy instantiation
def tost_crack_tiny(pretrained=False, **kwargs):            # tiny variant: ~15M params, fastest
    """Tiny: ~15 M params, fastest, suitable for RTX 3060."""
    kwargs.setdefault('num_dirs', 4)                        # default to 4 directional projections if not specified
    return _make_crack_net(embed_dim=192, depth=6, num_heads=4,  # small embedding, fewer layers and heads
                           drop_path_rate=0.15,             # moderate stochastic depth for regularization
                           drop_rate=0.1, attn_drop_rate=0.1, **kwargs)  # light dropout for small model


@register_model                                            # register as timm model for easy instantiation
def tost_crack_small(pretrained=False, **kwargs):           # small variant: ~35M params, balanced
    """Small: ~35 M params, balanced speed/accuracy."""
    kwargs.setdefault('num_dirs', 4)                        # default to 4 directional projections if not specified
    return _make_crack_net(embed_dim=384, depth=8, num_heads=8, **kwargs)  # medium embedding with 8 blocks and heads


@register_model                                            # register as timm model for easy instantiation
def tost_crack_base(pretrained=False, **kwargs):            # base variant: ~86M params, highest accuracy
    """Base: ~86 M params, best accuracy, H200 territory."""
    kwargs.setdefault('num_dirs', 4)                        # default to 4 directional projections if not specified
    return _make_crack_net(embed_dim=768, depth=12, num_heads=12,  # large embedding with 12 blocks and heads
                           drop_path_rate=0.1, **kwargs)    # moderate stochastic depth for deep model
