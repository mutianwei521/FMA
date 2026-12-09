"""  # opening docstring for module
swinunet_wrapper.py - Swin-UNet baseline (self-contained implementation).

Swin-UNet: Unet-like Pure Transformer for Medical Image Segmentation
(Cao et al., ECCV 2022 Workshop)

Paper reference:
  - Table 1, row "Swin-UNet": pure transformer U-shaped architecture
  - Fig. 6: Multi-panel comparison
  - Tables S14-S17: Per-dataset Swin-UNet results

Architecture:
  - Swin Transformer encoder with 4 stages
  - Symmetric Swin Transformer decoder with skip connections
  - Patch expand layers for upsampling

Wraps to match FMA-ViT's interface:
  Input:  (B, 3, H, W)
  Output: (preds_dict, None, None, None)
"""  # closing docstring for module

import math  # standard math utilities
import torch  # PyTorch core library
import torch.nn as nn  # neural network modules
import torch.nn.functional as F  # functional API (padding, interpolation, etc.)
from timm.layers import DropPath  # stochastic depth regularization from timm


# ──────────────────────────────────────────────────────────────
# Window Attention
# ──────────────────────────────────────────────────────────────

def window_partition(x, window_size):  # partition feature map into non-overlapping windows
    B, H, W, C = x.shape  # unpack batch, height, width, channels
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)  # reshape into window grid
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)  # merge batch and window dims
    return windows  # return tensor of shape (num_windows*B, ws, ws, C)


def window_reverse(windows, window_size, H, W):  # reverse window_partition back to feature map
    B = int(windows.shape[0] / (H * W / window_size / window_size))  # recover original batch size
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)  # reshape to grid layout
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)  # merge windows back into spatial dims
    return x  # return reconstructed feature map (B, H, W, C)


class WindowAttention(nn.Module):  # window-based multi-head self-attention module
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0.):  # constructor with attention hyperparams
        super().__init__()  # initialize parent nn.Module
        self.dim = dim  # store input feature dimension
        self.window_size = window_size  # store window size for partitioning
        self.num_heads = num_heads  # store number of attention heads
        head_dim = dim // num_heads  # compute per-head dimension
        self.scale = head_dim ** -0.5  # scaling factor for dot-product attention

        # Relative position bias
        self.relative_position_bias_table = nn.Parameter(  # learnable relative position bias table
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads))  # size: (2*ws-1)^2 x num_heads
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)  # initialize bias table with truncated normal

        coords_h = torch.arange(self.window_size)  # generate height coordinate indices [0, ..., ws-1]
        coords_w = torch.arange(self.window_size)  # generate width coordinate indices [0, ..., ws-1]
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))  # create 2D coordinate grid (2, ws, ws)
        coords_flatten = torch.flatten(coords, 1)  # flatten spatial dims to (2, ws*ws)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # compute pairwise relative coordinates
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # transpose to (ws*ws, ws*ws, 2)
        relative_coords[:, :, 0] += self.window_size - 1  # shift height coords to non-negative range
        relative_coords[:, :, 1] += self.window_size - 1  # shift width coords to non-negative range
        relative_coords[:, :, 0] *= 2 * self.window_size - 1  # scale height index for flattened lookup
        relative_position_index = relative_coords.sum(-1)  # combine h and w into single index
        self.register_buffer("relative_position_index", relative_position_index)  # register as non-trainable buffer

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)  # linear projection for query, key, value
        self.attn_drop = nn.Dropout(attn_drop)  # dropout on attention weights
        self.proj = nn.Linear(dim, dim)  # output projection layer
        self.proj_drop = nn.Dropout(proj_drop)  # dropout on output projection

    def forward(self, x, mask=None):  # forward pass with optional attention mask
        B_, N, C = x.shape  # unpack batch*num_windows, sequence length, channels
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)  # compute and reshape q, k, v
        q, k, v = qkv[0], qkv[1], qkv[2]  # split into query, key, value tensors

        q = q * self.scale  # scale query by 1/sqrt(head_dim)
        attn = (q @ k.transpose(-2, -1))  # compute raw attention scores via dot product

        relative_position_bias = self.relative_position_bias_table[  # look up relative position bias
            self.relative_position_index.view(-1)].view(  # flatten index for table lookup
            self.window_size * self.window_size, self.window_size * self.window_size, -1)  # reshape to (ws*ws, ws*ws, num_heads)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # transpose to (num_heads, ws*ws, ws*ws)
        attn = attn + relative_position_bias.unsqueeze(0)  # add position bias to attention scores

        if mask is not None:  # apply shifted-window attention mask if provided
            nW = mask.shape[0]  # number of windows
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)  # add mask to prevent cross-region attention
            attn = attn.view(-1, self.num_heads, N, N)  # reshape back to flat window batch
        attn = attn.softmax(dim=-1)  # normalize attention weights with softmax
        attn = self.attn_drop(attn)  # apply dropout to attention weights

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)  # weighted sum of values, then reshape
        x = self.proj(x)  # apply output linear projection
        x = self.proj_drop(x)  # apply dropout to projected output
        return x  # return attention output


# ──────────────────────────────────────────────────────────────
# Swin Transformer Block
# ──────────────────────────────────────────────────────────────

class SwinTransformerBlock(nn.Module):  # single Swin Transformer block with window/shifted-window attention
    def __init__(self, dim, num_heads, window_size=8, shift_size=0,  # constructor with block configuration
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.,  # MLP expansion ratio and dropout rates
                 drop_path=0., norm_layer=nn.LayerNorm):  # stochastic depth rate and normalization layer
        super().__init__()  # initialize parent nn.Module
        self.dim = dim  # store feature dimension
        self.num_heads = num_heads  # store number of attention heads
        self.window_size = window_size  # store window size
        self.shift_size = shift_size  # store cyclic shift amount (0 = no shift)
        self.mlp_ratio = mlp_ratio  # store MLP hidden-layer expansion ratio

        self.norm1 = norm_layer(dim)  # layer norm before attention
        self.attn = WindowAttention(dim, window_size, num_heads, qkv_bias, attn_drop, drop)  # window-based multi-head attention
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()  # stochastic depth or identity
        self.norm2 = norm_layer(dim)  # layer norm before MLP
        mlp_hidden = int(dim * mlp_ratio)  # compute MLP hidden dimension
        self.mlp = nn.Sequential(  # two-layer MLP with GELU activation
            nn.Linear(dim, mlp_hidden), nn.GELU(), nn.Dropout(drop),  # expand, activate, dropout
            nn.Linear(mlp_hidden, dim), nn.Dropout(drop),  # project back, dropout
        )  # end of MLP sequential block

    def forward(self, x, H, W):  # forward pass with spatial dimensions
        B, L, C = x.shape  # unpack batch, sequence length, channels
        shortcut = x  # save input for residual connection
        x = self.norm1(x)  # apply layer normalization
        x = x.view(B, H, W, C)  # reshape from sequence to 2D spatial layout

        # Pad if needed
        pad_r = (self.window_size - W % self.window_size) % self.window_size  # compute right padding for window alignment
        pad_b = (self.window_size - H % self.window_size) % self.window_size  # compute bottom padding for window alignment
        if pad_r > 0 or pad_b > 0:  # apply padding only if necessary
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))  # pad width and height (channels unchanged)
        _, Hp, Wp, _ = x.shape  # get padded spatial dimensions

        # Cyclic shift
        if self.shift_size > 0:  # apply shifted window mechanism
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))  # cyclic shift feature map
            # Create attention mask
            img_mask = torch.zeros((1, Hp, Wp, 1), device=x.device)  # initialize mask with zeros
            h_slices = (slice(0, -self.window_size),  # height slice: main region
                        slice(-self.window_size, -self.shift_size),  # height slice: boundary region
                        slice(-self.shift_size, None))  # height slice: shifted region
            w_slices = (slice(0, -self.window_size),  # width slice: main region
                        slice(-self.window_size, -self.shift_size),  # width slice: boundary region
                        slice(-self.shift_size, None))  # width slice: shifted region
            cnt = 0  # counter for labeling mask regions
            for h in h_slices:  # iterate over height slices
                for w in w_slices:  # iterate over width slices
                    img_mask[:, h, w, :] = cnt  # assign region label to mask
                    cnt += 1  # increment region counter
            mask_windows = window_partition(img_mask, self.window_size)  # partition mask into windows
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)  # flatten each window
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)  # compute pairwise mask differences
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))  # set -100 for different regions, 0 for same
        else:  # no shift: use regular window attention
            shifted_x = x  # no cyclic shift needed
            attn_mask = None  # no attention mask needed

        # Window attention
        x_windows = window_partition(shifted_x, self.window_size)  # partition into windows (num_win*B, ws, ws, C)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # flatten each window to sequence
        attn_windows = self.attn(x_windows, mask=attn_mask)  # apply window attention with optional mask
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)  # reshape back to spatial windows

        # Reverse cyclic shift
        shifted_x = window_reverse(attn_windows, self.window_size, Hp, Wp)  # merge windows back to feature map
        if self.shift_size > 0:  # reverse the cyclic shift if it was applied
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))  # roll back to original positions
        else:  # no shift was applied
            x = shifted_x  # use as-is

        # Remove padding
        if pad_r > 0 or pad_b > 0:  # remove padding if it was added
            x = x[:, :H, :W, :].contiguous()  # crop to original spatial size

        x = x.view(B, H * W, C)  # flatten spatial dims back to sequence
        x = shortcut + self.drop_path(x)  # residual connection with stochastic depth
        x = x + self.drop_path(self.mlp(self.norm2(x)))  # MLP with residual connection and stochastic depth
        return x  # return block output


# ──────────────────────────────────────────────────────────────
# Patch Merging (downsampling) and Patch Expanding (upsampling)
# ──────────────────────────────────────────────────────────────

class PatchMerging(nn.Module):  # downsample by merging 2x2 patches into one, halving spatial resolution
    def __init__(self, dim, norm_layer=nn.LayerNorm):  # constructor with feature dim and norm layer
        super().__init__()  # initialize parent nn.Module
        self.dim = dim  # store input feature dimension
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)  # linear layer to reduce concatenated 4*dim to 2*dim
        self.norm = norm_layer(4 * dim)  # layer norm applied before reduction

    def forward(self, x, H, W):  # forward pass with spatial dims
        B, L, C = x.shape  # unpack batch, sequence length, channels
        x = x.view(B, H, W, C)  # reshape to spatial layout
        x0 = x[:, 0::2, 0::2, :]  # sample top-left pixel from each 2x2 block
        x1 = x[:, 1::2, 0::2, :]  # sample bottom-left pixel from each 2x2 block
        x2 = x[:, 0::2, 1::2, :]  # sample top-right pixel from each 2x2 block
        x3 = x[:, 1::2, 1::2, :]  # sample bottom-right pixel from each 2x2 block
        x = torch.cat([x0, x1, x2, x3], -1)  # concatenate along channel dim -> 4*C channels
        x = x.view(B, -1, 4 * C)  # flatten spatial dims to sequence
        x = self.norm(x)  # apply layer normalization
        x = self.reduction(x)  # reduce from 4*C to 2*C channels
        return x, H // 2, W // 2  # return downsampled features and halved spatial dims


class PatchExpand(nn.Module):  # upsample by expanding patches, doubling spatial resolution
    def __init__(self, dim, norm_layer=nn.LayerNorm):  # constructor with feature dim and norm layer
        super().__init__()  # initialize parent nn.Module
        self.expand = nn.Linear(dim, 2 * dim, bias=False)  # linear layer to expand channels for pixel-shuffle
        self.norm = norm_layer(dim // 2)  # layer norm applied after rearrangement

    def forward(self, x, H, W):  # forward pass with spatial dims
        x = self.expand(x)  # expand channels: dim -> 2*dim
        B, L, C = x.shape  # unpack batch, sequence length, expanded channels
        x = x.view(B, H, W, C)  # reshape to spatial layout
        x = x.view(B, H, W, 2, 2, C // 4)  # reshape channels for 2x2 pixel shuffle
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H * 2, W * 2, C // 4)  # interleave to double spatial size
        x = x.view(B, -1, C // 4)  # flatten spatial dims back to sequence
        x = self.norm(x)  # apply layer normalization
        return x, H * 2, W * 2  # return upsampled features and doubled spatial dims


# ──────────────────────────────────────────────────────────────
# Swin-UNet
# ──────────────────────────────────────────────────────────────

class SwinUNet(nn.Module):  # Swin-UNet: symmetric encoder-decoder segmentation network
    """  # opening docstring
    Swin-UNet: Symmetric encoder-decoder with Swin Transformer blocks.
    Adapted for 512x512 input with window_size=8.
    """  # closing docstring
    def __init__(self, img_size=512, in_chans=3, num_classes=1,  # constructor with image size, input channels, output classes
                 embed_dim=96, depths=[2, 2, 2, 2], num_heads=[3, 6, 12, 24],  # embedding dim, stage depths, attention heads
                 window_size=8, mlp_ratio=4., drop_rate=0., attn_drop_rate=0.,  # window size, MLP ratio, dropout rates
                 drop_path_rate=0.1, norm_layer=nn.LayerNorm, **kwargs):  # stochastic depth rate and norm layer
        super().__init__()  # initialize parent nn.Module
        self.num_classes = num_classes  # store number of output segmentation classes
        self.embed_dim = embed_dim  # store base embedding dimension
        self.num_stages = len(depths)  # number of encoder/decoder stages (4)

        # Patch embedding: 4x4 patches
        patch_size = 4  # each patch covers 4x4 pixels
        self.patch_embed = nn.Sequential(  # patch embedding via convolution
            nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size),  # non-overlapping 4x4 conv
        )  # end of patch embedding sequential
        self.patch_norm = norm_layer(embed_dim)  # normalize patch embeddings
        num_patches = (img_size // patch_size) ** 2  # total number of patches
        self.pos_drop = nn.Dropout(drop_rate)  # dropout after positional encoding

        # Build encoder stages
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # linearly increasing drop path rates
        self.encoder_layers = nn.ModuleList()  # list to hold encoder stage blocks
        self.downsample_layers = nn.ModuleList()  # list to hold patch merging layers

        for i in range(self.num_stages):  # iterate over each encoder stage
            dim = embed_dim * (2 ** i)  # feature dimension doubles at each stage
            layer = nn.ModuleList([  # create transformer blocks for this stage
                SwinTransformerBlock(  # Swin Transformer block with window/shifted-window attention
                    dim=dim, num_heads=num_heads[i],  # dimension and heads for this stage
                    window_size=window_size,  # window size for local attention
                    shift_size=0 if (j % 2 == 0) else window_size // 2,  # alternate between regular and shifted windows
                    mlp_ratio=mlp_ratio, drop=drop_rate, attn_drop=attn_drop_rate,  # MLP ratio and dropout rates
                    drop_path=dpr[sum(depths[:i]) + j])  # stochastic depth rate for this block
                for j in range(depths[i])  # create depth[i] blocks per stage
            ])  # end of block list for this stage
            self.encoder_layers.append(layer)  # add stage blocks to encoder
            if i < self.num_stages - 1:  # add downsampling between stages (except last)
                self.downsample_layers.append(PatchMerging(dim))  # patch merging halves spatial dims

        # Bottleneck norm
        bottleneck_dim = embed_dim * (2 ** (self.num_stages - 1))  # dimension at the deepest stage
        self.bottleneck_norm = norm_layer(bottleneck_dim)  # normalization at bottleneck

        # Build decoder stages (symmetric)
        self.decoder_layers = nn.ModuleList()  # list to hold decoder stage blocks
        self.upsample_layers = nn.ModuleList()  # list to hold patch expand layers
        self.concat_linear = nn.ModuleList()  # list to hold linear layers for skip connection fusion

        for i in range(self.num_stages - 1):  # iterate over decoder stages (one fewer than encoder)
            idx = self.num_stages - 2 - i  # compute corresponding encoder stage index
            dim_up = embed_dim * (2 ** (idx + 1))  # input dimension before upsampling
            dim_out = embed_dim * (2 ** idx)  # output dimension after upsampling
            self.upsample_layers.append(PatchExpand(dim_up))  # patch expand doubles spatial dims
            self.concat_linear.append(nn.Linear(dim_out * 2, dim_out))  # fuse skip connection (2*dim -> dim)
            layer = nn.ModuleList([  # create transformer blocks for this decoder stage
                SwinTransformerBlock(  # Swin Transformer block for decoder
                    dim=dim_out, num_heads=num_heads[idx],  # dimension and heads matching encoder stage
                    window_size=window_size,  # same window size as encoder
                    shift_size=0 if (j % 2 == 0) else window_size // 2,  # alternate regular/shifted windows
                    mlp_ratio=mlp_ratio, drop=drop_rate, attn_drop=attn_drop_rate,  # MLP ratio and dropout rates
                    drop_path=dpr[sum(depths[:idx]) + j])  # stochastic depth rate
                for j in range(depths[idx])  # same depth as corresponding encoder stage
            ])  # end of block list for this decoder stage
            self.decoder_layers.append(layer)  # add stage blocks to decoder

        # Final upsampling + head
        self.final_up = nn.Linear(embed_dim, embed_dim * 16, bias=False)  # expand channels for 4x4 pixel shuffle
        self.final_norm = norm_layer(embed_dim)  # normalize after final rearrangement
        self.head = nn.Conv2d(embed_dim, num_classes, 1)  # 1x1 conv to produce class logits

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

    def forward(self, x):  # forward pass through the full Swin-UNet
        B, C, H_orig, W_orig = x.shape  # save original input dimensions

        # Patch embedding
        x = self.patch_embed(x)  # (B, embed_dim, H/4, W/4)
        _, _, H, W = x.shape  # get spatial dims after patch embedding
        x = x.flatten(2).transpose(1, 2)  # (B, N, embed_dim) - flatten and transpose
        x = self.patch_norm(x)  # normalize patch embeddings
        x = self.pos_drop(x)  # apply positional dropout

        # Encoder: collect skip connections
        skips = []  # list to store skip connections for decoder
        cur_H, cur_W = H, W  # track current spatial dimensions
        for i in range(self.num_stages):  # iterate through encoder stages
            for blk in self.encoder_layers[i]:  # apply each transformer block in stage
                x = blk(x, cur_H, cur_W)  # process through Swin block
            if i < self.num_stages - 1:  # save skip connection (except at bottleneck)
                skips.append((x, cur_H, cur_W))  # store features and spatial dims
                x, cur_H, cur_W = self.downsample_layers[i](x, cur_H, cur_W)  # downsample via patch merging

        x = self.bottleneck_norm(x)  # normalize bottleneck features

        # Decoder: use skip connections
        for i in range(self.num_stages - 1):  # iterate through decoder stages
            x, cur_H, cur_W = self.upsample_layers[i](x, cur_H, cur_W)  # upsample via patch expand
            skip_x, skip_H, skip_W = skips[self.num_stages - 2 - i]  # retrieve matching skip connection
            x = torch.cat([x, skip_x], dim=-1)  # concatenate upsampled and skip features along channels
            x = self.concat_linear[i](x)  # fuse concatenated features with linear projection
            for blk in self.decoder_layers[i]:  # apply each transformer block in decoder stage
                x = blk(x, cur_H, cur_W)  # process through Swin block

        # Final 4x upsample to original resolution
        x = self.final_up(x)  # expand channels for pixel shuffle (embed_dim -> embed_dim*16)
        B, L, C = x.shape  # unpack batch, sequence length, expanded channels
        x = x.view(B, cur_H, cur_W, 4, 4, self.embed_dim)  # reshape for 4x4 pixel shuffle
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, cur_H * 4, cur_W * 4, self.embed_dim)  # interleave to 4x spatial size
        x = self.final_norm(x)  # apply final layer normalization
        x = x.permute(0, 3, 1, 2)  # (B, embed_dim, H, W) - channels first for conv
        x = self.head(x)  # (B, num_classes, H, W) - produce segmentation logits

        if x.shape[2:] != (H_orig, W_orig):  # check if output matches original input size
            x = F.interpolate(x, size=(H_orig, W_orig), mode='bilinear', align_corners=False)  # resize to original resolution

        return x  # return segmentation logits


class SwinUNetBaseline(nn.Module):  # wrapper class matching FMA-ViT interface
    """Swin-UNet wrapper matching FMA-ViT interface."""  # docstring

    def __init__(self, img_size=512, num_classes=1, **kwargs):  # constructor with image size and class count
        super().__init__()  # initialize parent nn.Module
        self.model = SwinUNet(  # instantiate the core Swin-UNet model
            img_size=img_size,  # input image size (512x512)
            in_chans=3,  # 3 input channels (RGB)
            num_classes=num_classes,  # number of segmentation classes
            embed_dim=96,  # base embedding dimension
            depths=[2, 2, 2, 2],  # number of transformer blocks per stage
            num_heads=[3, 6, 12, 24],  # attention heads per stage
            window_size=8,  # window size for local attention
            mlp_ratio=4.,  # MLP hidden dim = 4x input dim
            drop_rate=0.0,  # no standard dropout
            attn_drop_rate=0.0,  # no attention dropout
            drop_path_rate=0.1,  # stochastic depth rate
        )  # end of SwinUNet instantiation

    def forward(self, x):  # forward pass matching FMA-ViT output format
        logits = self.model(x)  # run input through Swin-UNet to get segmentation logits
        preds = {'mask': logits}  # wrap logits in prediction dictionary
        return preds, None, None, None  # return (preds_dict, None, None, None) to match interface
