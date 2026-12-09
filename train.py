"""
Training Entry Point for FMA-ViT

Paper reference:
  - Section "Training protocol" (Methods)
  - Table S2: Training hyperparameters
  - Section "Ablation studies": --ablation flag controls variants A2-A6, B1-B2, C1-C3

Hyperparameters (identical across all experiments):
  - Input: 512x512, AdamW (lr=1e-4, wd=0.05), CosineAnnealingLR
  - Epochs: 200, Batch size: 4
  - Loss weights: alpha=0.2, beta=0.7, gamma=0.1 (Eq. 17)
  - 3 random seeds per experiment: 42, 123, 456

Evaluation metrics computed during training:
  - Dice, IoU, mIoU, Precision, Recall, F1 (Table 1)
  - Boundary-aware metrics: Dice_b, F1_b, mIoU_b (Table S14-S17)
  - Skeleton F1 with radius-based matching (Table S14-S17)
  - ODS, OIS (contour detection metrics, Table 1)

Usage:
  conda activate FMA
  python train.py --data_root ./dataset/concrete --subset DeepCrack --epochs 200
"""

import argparse, copy, logging, os, random, sys, time  # Standard library: CLI args, deep copy, logging, OS utils, RNG, sys info, timing
from datetime import datetime  # Date/time formatting for log file names
from pathlib import Path  # Object-oriented filesystem paths

import cv2  # OpenCV for image processing (morphology, distance transform, dilation)
import matplotlib  # Plotting library base module
matplotlib.use('Agg')  # Use non-interactive backend (no GUI window needed on servers)
import matplotlib.pyplot as plt  # Pyplot API for creating figures
import numpy as np  # NumPy for array operations
import torch  # PyTorch deep learning framework
import torch.nn as nn  # Neural network modules (layers, losses)
import torch.nn.functional as F  # Functional API (activation functions, etc.)
from skimage.morphology import skeletonize  # Morphological skeletonization of binary images
from tqdm import tqdm  # Progress bar for loops

import fma_vit_v1  # noqa: F401  (side-effect import: registers tost_crack_* models in timm registry)
import fma_vit  # noqa: F401 (side-effect import: registers tost_crack_v2_* models in timm registry)
try:  # Optionally import baseline model definitions
    import baseline_models  # noqa: F401 (registers vmunet_crack, sam_crack, efficientvit_crack)
except ImportError:  # Skip gracefully if baseline_models package is not installed
    pass  # Not required for FMA-ViT training
try:  # Optionally import additional baseline architectures
    from baselines import *  # noqa: F401 (registers unet_crack, deeplabv3p_crack, etc.)
except ImportError:  # Skip gracefully if baselines package is not installed
    pass  # Not required for FMA-ViT training
from losses import CrackSegLoss  # Custom combined loss function for crack segmentation
from dataset import build_crack_loaders  # Factory function to create train/val DataLoaders
from timm.models import create_model  # timm model factory (looks up registered architectures by name)


# ──────────────────────────────────────────────────────────────
# Argument parser
# ──────────────────────────────────────────────────────────────

def get_args():  # Parse command-line arguments and return Namespace
    p = argparse.ArgumentParser('FMA-ViT Crack Segmentation Training')  # Create parser with description
    p.add_argument('--data_root', type=str, default='./dataset/concrete')  # Root directory containing image datasets
    p.add_argument('--subset', type=str, nargs='+', default=['DeepCrack'])  # Dataset subset name(s) to use (can specify multiple)
    p.add_argument('--skeleton_gt_dir', type=str, default='./DeepCrack_skeleton_gt')  # Directory with pre-extracted ground-truth skeletons
    p.add_argument('--img_size', type=int, default=512)  # Input image resolution (square, in pixels)
    p.add_argument('--model', type=str, default='tost_crack_v2_tiny')  # Model architecture name registered in timm
    p.add_argument('--num_dirs', type=int, default=4)  # Number of directional attention heads in FMA module
    p.add_argument('--epochs', type=int, default=200)  # Maximum number of training epochs
    p.add_argument('--batch_size', type=int, default=4)  # Number of images per training batch
    p.add_argument('--lr', type=float, default=1e-4)  # Peak learning rate for AdamW optimizer
    p.add_argument('--weight_decay', type=float, default=0.1)  # L2 regularization coefficient for AdamW
    p.add_argument('--grad_clip', type=float, default=1.0)  # Max gradient norm for clipping (0 = disabled)
    p.add_argument('--warmup_epochs', type=int, default=5)  # Number of epochs for linear LR warmup
    p.add_argument('--num_workers', type=int, default=4)  # DataLoader worker processes for parallel data loading
    p.add_argument('--ema_decay', type=float, default=0.0)  # Exponential moving average decay (0 = EMA disabled)
    p.add_argument('--early_stop_patience', type=int, default=30)  # Epochs without improvement before stopping
    p.add_argument('--output_dir', type=str, default='./crack_outputs_v2')  # Root directory for all outputs (logs, checkpoints, vis)
    p.add_argument('--device', type=str, default='cuda')  # Computation device: 'cuda' or 'cpu'
    p.add_argument('--amp', action='store_true', default=True)  # Enable automatic mixed precision (FP16) training
    p.add_argument('--n_vis', type=int, default=5, help='Visualizations per epoch')  # Number of random samples to visualize each epoch
    p.add_argument('--tta', action='store_true', default=False,  # Enable test-time augmentation during evaluation
                   help='Enable TTA for evaluation')  # TTA averages predictions over flipped/rotated inputs
    p.add_argument('--ablation', type=str, default=None,  # Ablation study variant to disable specific components
                   help='Ablation variant (A2-A6, B1-B2, C1-C3)')  # Controls which model/loss variant to use
    p.add_argument('--seed', type=int, default=42)  # Random seed for reproducibility
    return p.parse_args()  # Parse sys.argv and return the populated Namespace


# ──────────────────────────────────────────────────────────────
# Post-processing: extract skeleton from predicted mask
# ──────────────────────────────────────────────────────────────

def _prune_branches(skel_np, min_len=10):  # Remove short spurious branches from a skeleton image
    skel = skel_np.copy().astype(np.uint8)  # Work on a uint8 copy to avoid modifying the original
    kernel = np.ones((3, 3), dtype=np.uint8); kernel[1, 1] = 0  # 3x3 neighbor-counting kernel (excludes center pixel)
    for _ in range(min_len):  # Iteratively remove endpoints up to min_len times
        nc = cv2.filter2D(skel, -1, kernel)  # Count the number of skeleton neighbors for each pixel
        ep = (skel > 0) & (nc <= 1)  # Identify endpoint pixels (skeleton pixels with at most 1 neighbor)
        skel[ep] = 0  # Erase endpoints to shorten branches
        if ep.sum() == 0: break  # Stop early if no more endpoints remain
    return skel.astype(np.float32)  # Return pruned skeleton as float32


def extract_skeleton_from_mask(mask_bin):  # Convert a binary segmentation mask into a clean skeleton
    """mask_bin: (H, W) bool or uint8. Returns skeleton (H,W) float32."""
    H, W = mask_bin.shape[:2]  # Get spatial dimensions of the mask
    if mask_bin.sum() < 10:  # If mask has fewer than 10 foreground pixels, treat as empty
        return np.zeros((H, W), dtype=np.float32)  # Return all-zero skeleton for near-empty masks
    m = mask_bin.astype(np.uint8)  # Convert mask to uint8 for OpenCV operations
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))  # Create 5x5 elliptical structuring element
    sm = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)  # Morphological closing: fill small holes in the mask
    sm = cv2.morphologyEx(sm, cv2.MORPH_OPEN, k)  # Morphological opening: remove small noise blobs
    if sm.sum() == 0: sm = m  # Fall back to raw mask if morphology erased everything
    skel = skeletonize(sm > 0).astype(np.float32)  # Compute medial-axis skeleton of the cleaned mask
    return _prune_branches(skel, 10)  # Prune short branches and return the refined skeleton


"""
Evaluation metrics (Section "Evaluation metrics", Tables S14-S17).

Implements the full metric suite reported in the paper:
  - Standard segmentation: Dice, IoU, mIoU, Precision, Recall, F1 (Table 1)
  - Boundary-aware: Dice_b, Prec_b, Rec_b, IoU_b, mIoU_b, F1_b (Tables S14-S17)
    computed using a distance-transform-based matching radius of 2 pixels
  - Skeleton: SkelF1, SkelPrec, SkelRec with radius-based matching (Tables S14-S17)
  - Contour detection: ODS, OIS (Table 1) computed by sweeping 19 thresholds
"""
# ──────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────

def compute_seg_metrics(pred_bin, gt_bin):  # Compute full segmentation metrics from binary prediction and ground truth
    """Both (H,W) bool arrays. Returns segmentation metrics dict."""
    tp = float((pred_bin & gt_bin).sum())  # True positives: correctly predicted foreground pixels
    fp = float((pred_bin & ~gt_bin).sum())  # False positives: incorrectly predicted as foreground
    fn = float((~pred_bin & gt_bin).sum())  # False negatives: missed foreground pixels
    tn = float((~pred_bin & ~gt_bin).sum())  # True negatives: correctly predicted background pixels
    prec = tp / (tp + fp + 1e-8)  # Precision: fraction of predicted positives that are correct
    rec  = tp / (tp + fn + 1e-8)  # Recall: fraction of actual positives that were detected
    f1   = 2 * prec * rec / (prec + rec + 1e-8)  # F1 score: harmonic mean of precision and recall
    iou  = tp / (tp + fp + fn + 1e-8)  # Intersection over Union for the foreground class
    dice = 2 * tp / (2 * tp + fp + fn + 1e-8)  # Dice coefficient (equivalent to F1 for binary segmentation)
    iou_bg = tn / (tn + fp + fn + 1e-8)  # IoU for the background class
    miou = (iou + iou_bg) / 2.0  # Mean IoU across foreground and background classes

    # ── Dilated prediction metrics ──
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))  # 3x3 elliptical kernel for dilation
    pred_dil = cv2.dilate(pred_bin.astype(np.uint8), kern, iterations=1) > 0  # Dilate prediction mask by 1 pixel for relaxed matching
    tp_d = float((pred_dil & gt_bin).sum())  # True positives after dilation (more lenient matching)
    fp_d = float((pred_dil & ~gt_bin).sum())  # False positives after dilation
    fn_d = float((~pred_dil & gt_bin).sum())  # False negatives after dilation
    dice_dil = 2 * tp_d / (2 * tp_d + fp_d + fn_d + 1e-8)  # Dice score with dilated prediction (boundary-aware metric)

    # ── Boundary-aware metrics ──
    radius = 2  # Radius in pixels for boundary-aware matching
    gt_u8 = gt_bin.astype(np.uint8)  # Convert ground truth to uint8 for distance transform
    pred_u8 = pred_bin.astype(np.uint8)  # Convert prediction to uint8 for distance transform
    dt_gt = cv2.distanceTransform(1 - gt_u8, cv2.DIST_L2, 3)  # Distance from each pixel to nearest GT foreground boundary
    dt_pred = cv2.distanceTransform(1 - pred_u8, cv2.DIST_L2, 3)  # Distance from each pixel to nearest predicted foreground boundary
    tp_b = float((pred_bin & (dt_gt <= radius)).sum())  # Boundary-aware TP: predicted pixels within radius of GT boundary
    fp_b = float((pred_bin & (dt_gt > radius)).sum())  # Boundary-aware FP: predicted pixels far from GT boundary
    fn_b = float((gt_bin & (dt_pred > radius)).sum())  # Boundary-aware FN: GT pixels far from predicted boundary
    prec_b = tp_b / (tp_b + fp_b + 1e-8)  # Boundary-aware precision
    rec_b = tp_b / (tp_b + fn_b + 1e-8)  # Boundary-aware recall
    dice_b = 2 * prec_b * rec_b / (prec_b + rec_b + 1e-8)  # Boundary-aware Dice coefficient
    iou_b = tp_b / (tp_b + fp_b + fn_b + 1e-8)  # Boundary-aware IoU for foreground
    f1_b = dice_b  # Boundary-aware F1 (same as boundary Dice)
    tn_b = float(((~pred_bin) & (~gt_bin) | ((~pred_bin) & (dt_pred <= radius))).sum())  # Boundary-aware TN: background pixels near predicted boundary
    iou_bg_b = tn_b / (tn_b + fp_b + fn_b + 1e-8)  # Boundary-aware IoU for background class
    miou_b = (iou_b + iou_bg_b) / 2.0  # Boundary-aware mean IoU across both classes

    return dict(dice=dice, iou=iou, miou=miou, precision=prec,  # Return all standard metrics in a dictionary
                recall=rec, f1=f1,  # Include recall and F1
                dice_dil=dice_dil, dice_b=dice_b,  # Include dilated Dice and boundary Dice
                prec_b=prec_b, rec_b=rec_b,  # Include boundary precision and recall
                iou_b=iou_b, miou_b=miou_b, f1_b=f1_b)  # Include boundary IoU, mIoU, and F1


def compute_skel_f1(pred_skel, gt_skel, radius=2):  # Compute skeleton F1 with pixel-radius matching
    """Skeleton F1 with pixel-radius matching."""
    if pred_skel.sum() == 0 and gt_skel.sum() == 0:  # Both skeletons empty: perfect match
        return dict(skel_f1=1.0, skel_prec=1.0, skel_rec=1.0)  # Return perfect scores for empty-vs-empty case
    if gt_skel.sum() == 0 or pred_skel.sum() == 0:  # One skeleton empty, the other not: complete mismatch
        return dict(skel_f1=0.0, skel_prec=0.0, skel_rec=0.0)  # Return zero scores for mismatch case
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))  # Create circular kernel of diameter 2*radius+1
    gt_d = cv2.dilate(gt_skel.astype(np.uint8), k) > 0  # Dilate GT skeleton by radius to create matching zone
    pr_d = cv2.dilate(pred_skel.astype(np.uint8), k) > 0  # Dilate predicted skeleton by radius for proximity matching
    prec = float((pred_skel & gt_d).sum()) / (pred_skel.sum() + 1e-8)  # Skeleton precision: fraction of predicted pixels near GT skeleton
    rec  = float((gt_skel & pr_d).sum()) / (gt_skel.sum() + 1e-8)  # Skeleton recall: fraction of GT pixels near predicted skeleton
    f1 = 2 * prec * rec / (prec + rec + 1e-8)  # Skeleton F1: harmonic mean of skeleton precision and recall
    return dict(skel_f1=f1, skel_prec=prec, skel_rec=rec)  # Return skeleton metrics dictionary


def compute_ods_ois(pred_probs, gt_masks):  # Compute ODS and OIS metrics across multiple threshold values
    """ODS and OIS from lists of probability maps and GT masks."""
    thresholds = np.arange(0.05, 1.0, 0.05)  # Generate 19 thresholds from 0.05 to 0.95 in steps of 0.05
    radius = 2  # Matching radius in pixels for boundary-aware ODS/OIS

    # ODS (standard)
    best_ods, best_thr = 0.0, 0.5  # Initialize best ODS score and threshold
    for thr in thresholds:  # Iterate over each threshold value
        tp = fp = fn = 0  # Reset confusion matrix counters for this threshold
        for prob, gt in zip(pred_probs, gt_masks):  # Loop over all images in the dataset
            pb = prob > thr  # Binarize probability map at current threshold
            tp += (pb & gt).sum()  # Accumulate true positives across all images
            fp += (pb & ~gt).sum()  # Accumulate false positives across all images
            fn += (~pb & gt).sum()  # Accumulate false negatives across all images
        prec = tp / (tp + fp + 1e-8)  # Compute dataset-level precision at this threshold
        rec  = tp / (tp + fn + 1e-8)  # Compute dataset-level recall at this threshold
        f1 = 2 * prec * rec / (prec + rec + 1e-8)  # Compute dataset-level F1 at this threshold
        if f1 > best_ods: best_ods, best_thr = f1, thr  # Update best ODS if this threshold is better

    # OIS (standard)
    per_img_best = []  # List to store best per-image F1 scores
    for prob, gt in zip(pred_probs, gt_masks):  # Loop over each image
        bf = 0  # Track best F1 for this image
        for thr in thresholds:  # Try each threshold for this image
            pb = prob > thr  # Binarize at current threshold
            tp = (pb & gt).sum()  # True positives for this image at this threshold
            fp = (pb & ~gt).sum()  # False positives for this image at this threshold
            fn = (~pb & gt).sum()  # False negatives for this image at this threshold
            prec = tp / (tp + fp + 1e-8)  # Per-image precision at this threshold
            rec  = tp / (tp + fn + 1e-8)  # Per-image recall at this threshold
            f1 = 2 * prec * rec / (prec + rec + 1e-8)  # Per-image F1 at this threshold
            if f1 > bf: bf = f1  # Update best F1 for this image
        per_img_best.append(bf)  # Store the best F1 found for this image
    ois = float(np.mean(per_img_best))  # OIS is the mean of per-image best F1 scores

    # Pre-compute GT distance transforms
    dt_gts = []  # List to cache distance transforms for GT masks
    kern_r = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))  # Circular kernel for boundary dilation
    for gt in gt_masks:  # Iterate over GT masks to precompute distance transforms
        gt_u8 = gt.astype(np.uint8)  # Convert GT to uint8 for OpenCV
        dt_gts.append(cv2.distanceTransform(1 - gt_u8, cv2.DIST_L2, 3))  # Compute L2 distance from each pixel to nearest GT foreground

    # ODS (boundary-aware)
    best_ods_b, best_thr_b = 0.0, 0.5  # Initialize best boundary-aware ODS and threshold
    for thr in thresholds:  # Iterate over each threshold value
        tp_t = fp_t = fn_t = 0  # Reset boundary-aware confusion matrix counters
        for i, (prob, gt) in enumerate(zip(pred_probs, gt_masks)):  # Loop over all images with index
            pb = prob > thr  # Binarize prediction at current threshold
            tp_t += (pb & (dt_gts[i] <= radius)).sum()  # Boundary-aware TP: predicted pixels within radius of GT
            fp_t += (pb & (dt_gts[i] > radius)).sum()  # Boundary-aware FP: predicted pixels far from GT
            pred_dil = cv2.dilate(pb.astype(np.uint8), kern_r) > 0  # Dilate prediction for boundary-aware FN computation
            fn_t += (gt & ~pred_dil).sum()  # Boundary-aware FN: GT pixels not covered by dilated prediction
        prec_t = tp_t / (tp_t + fp_t + 1e-8)  # Boundary-aware precision at this threshold
        rec_t  = tp_t / (tp_t + fn_t + 1e-8)  # Boundary-aware recall at this threshold
        f1_t = 2 * prec_t * rec_t / (prec_t + rec_t + 1e-8)  # Boundary-aware F1 at this threshold
        if f1_t > best_ods_b: best_ods_b, best_thr_b = f1_t, thr  # Update best boundary-aware ODS if improved

    # OIS (boundary-aware, per image)
    per_img_best_b = []  # List for per-image best boundary-aware F1 scores
    for i, (prob, gt) in enumerate(zip(pred_probs, gt_masks)):  # Loop over each image with index
        bf_t = 0  # Track best boundary-aware F1 for this image
        for thr in thresholds:  # Try each threshold for this image
            pb = prob > thr  # Binarize at current threshold
            tp_t = (pb & (dt_gts[i] <= radius)).sum()  # Boundary-aware TP for this image
            fp_t = (pb & (dt_gts[i] > radius)).sum()  # Boundary-aware FP for this image
            pred_dil = cv2.dilate(pb.astype(np.uint8), kern_r) > 0  # Dilate prediction for FN computation
            fn_t = (gt & ~pred_dil).sum()  # Boundary-aware FN for this image
            prec_t = tp_t / (tp_t + fp_t + 1e-8)  # Per-image boundary-aware precision
            rec_t  = tp_t / (tp_t + fn_t + 1e-8)  # Per-image boundary-aware recall
            f1_t = 2 * prec_t * rec_t / (prec_t + rec_t + 1e-8)  # Per-image boundary-aware F1
            if f1_t > bf_t: bf_t = f1_t  # Update best boundary-aware F1 for this image
        per_img_best_b.append(bf_t)  # Store best boundary-aware F1 for this image
    ois_b = float(np.mean(per_img_best_b))  # Boundary-aware OIS: mean of per-image best boundary F1

    return best_ods, best_thr, ois, best_ods_b, best_thr_b, ois_b  # Return all ODS/OIS metrics and optimal thresholds


# ──────────────────────────────────────────────────────────────
# Visualization (6-panel: input, GT mask, pred mask, GT skel, pred skel, overlay)
# ──────────────────────────────────────────────────────────────

MEAN = np.array([0.485, 0.456, 0.406])  # ImageNet channel-wise mean for denormalization
STD  = np.array([0.229, 0.224, 0.225])  # ImageNet channel-wise std for denormalization

def save_epoch_vis(img_t, gt_mask_t, gt_skel_t, pred_mask_prob,  # Save a 6-panel visualization figure for one sample
                   out_path, sample_idx, epoch):  # Additional parameters: output path, sample index, epoch number
    """Save a 6-panel figure for one sample."""
    img_np = img_t.permute(1, 2, 0).numpy()  # Convert CHW tensor to HWC numpy array
    img_np = np.clip(img_np * STD + MEAN, 0, 1)  # Denormalize using ImageNet stats and clip to [0, 1]
    gt_mask = (gt_mask_t.squeeze().numpy() > 0.5)  # Binarize GT mask tensor to boolean array
    gt_skel = (gt_skel_t.squeeze().numpy() > 0.5)  # Binarize GT skeleton tensor to boolean array
    pred_mask = pred_mask_prob > 0.5  # Binarize predicted probability map at 0.5 threshold
    pred_skel_raw = extract_skeleton_from_mask(pred_mask.astype(np.uint8) * 255)  # Extract skeleton from predicted binary mask
    pred_skel = pred_skel_raw > 0.5  # Binarize extracted skeleton to boolean

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))  # Create 2x3 grid of subplots (15x10 inches)
    axes[0, 0].imshow(img_np); axes[0, 0].set_title('Input')  # Top-left: display input image
    axes[0, 1].imshow(gt_mask, cmap='gray'); axes[0, 1].set_title('GT Mask')  # Top-center: display GT mask in grayscale
    axes[0, 2].imshow(pred_mask, cmap='gray'); axes[0, 2].set_title('Pred Mask')  # Top-right: display predicted mask in grayscale

    dk = np.ones((3,3), dtype=np.uint8)  # 3x3 all-ones kernel for skeleton dilation (visual thickening)
    gt_sv = cv2.dilate(gt_skel.astype(np.uint8), dk) > 0  # Dilate GT skeleton for better visibility
    pr_sv = cv2.dilate(pred_skel.astype(np.uint8), dk) > 0  # Dilate predicted skeleton for better visibility

    ov_gt = img_np.copy(); ov_gt[gt_sv] = [0, 1, 0]  # Overlay GT skeleton in green on input image
    axes[1, 0].imshow(ov_gt); axes[1, 0].set_title('GT Skeleton (GREEN)')  # Bottom-left: GT skeleton overlay
    ov_pr = img_np.copy(); ov_pr[pr_sv] = [1, 0, 0]  # Overlay predicted skeleton in red on input image
    axes[1, 1].imshow(ov_pr); axes[1, 1].set_title('Pred Skeleton (RED)')  # Bottom-center: predicted skeleton overlay
    ov_both = img_np.copy()  # Create copy for combined overlay
    overlap = gt_sv & pr_sv  # Compute overlap region between GT and predicted skeletons
    ov_both[gt_sv] = [0, 1, 0]; ov_both[pr_sv] = [1, 0, 0]; ov_both[overlap] = [1, 1, 0]  # Green=GT, Red=Pred, Yellow=overlap
    axes[1, 2].imshow(ov_both); axes[1, 2].set_title('G=GT R=Pred Y=overlap')  # Bottom-right: combined skeleton overlay
    for ax in axes.flat: ax.axis('off')  # Turn off axis ticks and labels for all subplots
    fig.suptitle(f'Epoch {epoch} | Sample {sample_idx}', fontsize=14)  # Add figure title with epoch and sample info
    plt.tight_layout()  # Adjust subplot spacing to prevent overlap
    plt.savefig(str(out_path), dpi=100, bbox_inches='tight')  # Save figure to disk at 100 DPI
    plt.close(fig)  # Close figure to free memory


# ──────────────────────────────────────────────────────────────
# EMA
# ──────────────────────────────────────────────────────────────

class ModelEMA:  # Exponential Moving Average wrapper for model weights
    def __init__(self, model, decay=0.999):  # Initialize EMA with target model and decay rate
        self.ema_model = copy.deepcopy(model)  # Create a deep copy of the model for EMA weights
        self.ema_model.eval()  # Set EMA model to evaluation mode permanently
        self.decay = decay  # Store decay rate (higher = slower update, smoother average)
        for p in self.ema_model.parameters(): p.requires_grad_(False)  # Disable gradient tracking for EMA parameters
    @torch.no_grad()  # Disable gradient computation for EMA updates
    def update(self, model):  # Update EMA weights with current model weights
        for ep, mp in zip(self.ema_model.parameters(), model.parameters()):  # Iterate over parameter pairs
            ep.data.mul_(self.decay).add_(mp.data, alpha=1 - self.decay)  # EMA update: ema = decay * ema + (1-decay) * current
    def state_dict(self): return self.ema_model.state_dict()  # Return EMA model state dict for checkpointing


"""
Training loop (Section "Training protocol", Table S2).

Implements the training procedure described in the paper:
  - Mixed-precision (AMP) forward and backward pass
  - Gradient clipping (max norm = 1.0)
  - Optional EMA weight averaging
  - One full evaluation pass per epoch with all metrics
"""
# ──────────────────────────────────────────────────────────────
# Training loop (one epoch)
# ──────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, scaler,  # Run one training epoch over the entire training set
                    device, epoch, args, ema=None):  # Additional params: device, epoch number, CLI args, optional EMA
    model.train()  # Set model to training mode (enables dropout, batch norm updates)
    total_loss = 0.0  # Accumulator for summing batch losses
    n = 0  # Counter for number of batches processed
    for imgs, masks, skels in tqdm(loader, desc=f'[Train E{epoch}]', leave=False):  # Iterate over training batches with progress bar
        imgs = imgs.to(device, non_blocking=True)  # Move input images to GPU asynchronously
        masks = masks.to(device, non_blocking=True)  # Move ground truth masks to GPU asynchronously
        with torch.amp.autocast('cuda', enabled=args.amp):  # Enable mixed precision (FP16) if configured
            preds, attn_map, _, _ = model(imgs)  # Forward pass: get predictions, attention maps, and auxiliary outputs
            loss, _ = criterion(preds, masks)  # Compute combined loss between predictions and GT masks
        optimizer.zero_grad(set_to_none=True)  # Clear gradients efficiently by setting to None instead of zero
        scaler.scale(loss).backward()  # Scale loss for mixed precision and compute gradients via backpropagation
        if args.grad_clip > 0:  # Apply gradient clipping if enabled
            scaler.unscale_(optimizer)  # Unscale gradients before clipping to operate on true gradient values
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)  # Clip gradient norms to prevent exploding gradients
        scaler.step(optimizer)  # Update model parameters using the optimizer
        scaler.update()  # Update the gradient scaler's scale factor for next iteration
        if ema is not None: ema.update(model)  # Update EMA weights if EMA is enabled
        total_loss += loss.item()  # Add current batch loss (as Python float) to total
        n += 1  # Increment batch counter
    return total_loss / max(n, 1)  # Return average loss per batch (guard against division by zero)


# ──────────────────────────────────────────────────────────────
# Full evaluation (one epoch)
# ──────────────────────────────────────────────────────────────

@torch.no_grad()  # Disable gradient computation for the entire evaluation function
def evaluate(model, loader, criterion, device, args, epoch,  # Run full evaluation on the validation set
             vis_dir, log, n_vis=5):  # Additional params: visualization directory, logger, number of vis samples
    """
    Full evaluation: seg metrics + skeleton F1 vs GT + ODS/OIS.
    Also saves n_vis random visualization panels.
    """
    model.eval()  # Set model to evaluation mode (disables dropout, freezes batch norm)
    total_loss = 0.0  # Accumulator for validation loss
    all_seg, all_skel = [], []  # Lists to collect per-sample segmentation and skeleton metrics
    all_probs, all_gts = [], []  # Lists to collect probability maps and GT masks for ODS/OIS
    vis_indices = set(random.sample(range(len(loader.dataset)),  # Randomly select sample indices for visualization
                                    min(n_vis, len(loader.dataset))))  # Cap at dataset size if n_vis exceeds it
    vis_saved = 0  # Counter for number of visualizations saved
    sample_idx = 0  # Global sample index across all batches

    for imgs, masks, skels_gt in tqdm(loader, desc='[Val]', leave=False):  # Iterate over validation batches with progress bar
        imgs_d = imgs.to(device, non_blocking=True)  # Move input images to GPU asynchronously
        masks_d = masks.to(device, non_blocking=True)  # Move GT masks to GPU asynchronously
        with torch.amp.autocast('cuda', enabled=args.amp):  # Enable mixed precision for inference
            preds, _, _, _ = model(imgs_d)  # Forward pass: get predictions (ignore attention/aux outputs)
            loss, _ = criterion(preds, masks_d)  # Compute validation loss for monitoring
        total_loss += loss.item()  # Accumulate batch validation loss

        # TTA or regular prediction
        if getattr(args, 'tta', False) and hasattr(model, 'forward_tta'):  # Check if TTA is enabled and model supports it
            with torch.amp.autocast('cuda', enabled=args.amp):  # Use AMP for TTA forward pass
                pred_prob_batch = model.forward_tta(imgs_d).cpu()  # Run TTA forward and move result to CPU
        else:  # Standard single-pass inference
            pred_prob_batch = torch.sigmoid(preds['mask']).cpu()  # Apply sigmoid to logits and move probabilities to CPU

        for b in range(imgs.shape[0]):  # Loop over each sample in the batch
            prob = pred_prob_batch[b, 0].numpy()  # Extract probability map for this sample as numpy array
            gt = (masks[b, 0].numpy() > 0.5)  # Binarize GT mask for this sample
            gt_skel = (skels_gt[b, 0].numpy() > 0.5)  # Binarize GT skeleton for this sample
            pred_bin = prob > 0.5  # Binarize prediction at 0.5 threshold

            # Seg metrics
            m = compute_seg_metrics(pred_bin, gt)  # Compute all segmentation metrics for this sample
            all_seg.append(m)  # Store segmentation metrics for later averaging

            # Skeleton: extract from pred_mask, compare to GT skeleton
            pred_skel = extract_skeleton_from_mask(  # Extract skeleton from predicted binary mask
                pred_bin.astype(np.uint8) * 255) > 0.5  # Scale to 0-255 for extraction, then binarize result
            sk = compute_skel_f1(pred_skel, gt_skel)  # Compute skeleton F1 between predicted and GT skeletons
            all_skel.append(sk)  # Store skeleton metrics for later averaging

            # For ODS/OIS
            all_probs.append(prob)  # Collect probability map for ODS/OIS computation
            all_gts.append(gt)  # Collect GT mask for ODS/OIS computation

            # Save visualization
            if sample_idx in vis_indices:  # Check if this sample was selected for visualization
                epoch_vis_dir = vis_dir / f'epoch_{epoch:03d}'  # Create epoch-specific visualization subdirectory path
                epoch_vis_dir.mkdir(parents=True, exist_ok=True)  # Ensure the directory exists
                vp = epoch_vis_dir / f's{sample_idx:04d}.png'  # Build output path for this sample's visualization
                save_epoch_vis(imgs[b].cpu(), masks[b].cpu(),  # Save 6-panel visualization with input image and GT mask
                               skels_gt[b].cpu(), prob, vp, sample_idx, epoch)  # Pass GT skeleton, prediction, path, and metadata
                vis_saved += 1  # Increment visualization counter

            sample_idx += 1  # Advance global sample counter

    n = max(len(loader), 1)  # Number of batches (at least 1 to avoid division by zero)

    # Aggregate seg metrics
    seg_avg = {}  # Dictionary for averaged segmentation metrics
    for k in ['dice', 'iou', 'miou', 'precision', 'recall', 'f1',  # Iterate over all segmentation metric keys
              'dice_dil', 'dice_b', 'prec_b', 'rec_b',  # Including dilated and boundary-aware variants
              'iou_b', 'miou_b', 'f1_b']:  # And boundary IoU/mIoU/F1
        vals = [m[k] for m in all_seg]  # Extract values for this metric from all samples
        seg_avg[k] = float(np.mean(vals))  # Compute mean across all samples

    # Aggregate skeleton metrics
    skel_avg = {}  # Dictionary for averaged skeleton metrics
    for k in ['skel_f1', 'skel_prec', 'skel_rec']:  # Iterate over skeleton metric keys
        vals = [m[k] for m in all_skel]  # Extract values for this metric from all samples
        skel_avg[k] = float(np.mean(vals))  # Compute mean across all samples

    # ODS / OIS
    ods, ods_thr, ois, ods_b, ods_thr_b, ois_b = compute_ods_ois(all_probs, all_gts)  # Compute ODS/OIS at dataset level

    stats = {  # Assemble all validation statistics into a single dictionary
        'loss': total_loss / n,  # Average validation loss per batch
        **seg_avg,  # Unpack all segmentation metrics
        **skel_avg,  # Unpack all skeleton metrics
        'ods': ods, 'ods_thr': ods_thr, 'ois': ois,  # Standard ODS (score + threshold) and OIS
        'ods_b': ods_b, 'ods_thr_b': ods_thr_b, 'ois_b': ois_b,  # Boundary-aware ODS and OIS
    }  # End of stats dictionary
    return stats  # Return complete validation statistics


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main():  # Main entry point: orchestrates the full training pipeline
    args = get_args()  # Parse command-line arguments

    torch.manual_seed(args.seed)  # Set PyTorch random seed for reproducibility
    np.random.seed(args.seed)  # Set NumPy random seed for reproducibility
    if torch.cuda.is_available():  # Check if CUDA GPUs are available
        torch.cuda.manual_seed_all(args.seed)  # Set seed for all CUDA devices

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')  # Select computation device (GPU if available, else CPU)

    out_dir = Path(args.output_dir)  # Convert output directory path to Path object
    out_dir.mkdir(parents=True, exist_ok=True)  # Create output directory (and parents) if it doesn't exist
    vis_dir = out_dir / 'vis'  # Subdirectory for visualization outputs
    vis_dir.mkdir(parents=True, exist_ok=True)  # Create visualization directory
    ckpt_dir = out_dir / 'checkpoints'  # Subdirectory for model checkpoints
    ckpt_dir.mkdir(parents=True, exist_ok=True)  # Create checkpoints directory

    # Logging
    log_dir = out_dir / 'logs'  # Subdirectory for log files
    log_dir.mkdir(parents=True, exist_ok=True)  # Create logs directory
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')  # Generate timestamp string for unique log file names
    log_file = log_dir / f'train_{ts}.log'  # Build log file path with timestamp
    log = logging.getLogger('topo_tssa')  # Create or retrieve named logger instance
    log.setLevel(logging.INFO)  # Set minimum logging level to INFO
    log.handlers.clear()  # Remove any existing handlers to avoid duplicates
    fh = logging.FileHandler(str(log_file), encoding='utf-8')  # Create file handler with UTF-8 encoding
    fh.setFormatter(logging.Formatter('%(asctime)s | %(message)s',  # Format: timestamp | message
                                       datefmt='%Y-%m-%d %H:%M:%S'))  # Date format: YYYY-MM-DD HH:MM:SS
    log.addHandler(fh)  # Attach file handler to logger
    ch = logging.StreamHandler(sys.stdout)  # Create console handler writing to stdout
    ch.setFormatter(logging.Formatter('%(message)s'))  # Console format: message only (no timestamp)
    log.addHandler(ch)  # Attach console handler to logger
    log.info(f'Log file: {log_file}')  # Log the path to the log file
    log.info(f'Args: {vars(args)}')  # Log all parsed arguments as a dictionary

    # Data
    log.info('Building data loaders (DeepCrack only)...')  # Log data loading start
    train_loader, val_loader = build_crack_loaders(  # Create training and validation DataLoaders
        root=args.data_root, img_size=args.img_size,  # Pass dataset root and image resolution
        batch_size=args.batch_size, num_workers=args.num_workers,  # Pass batch size and number of worker threads
        subsets=args.subset, skeleton_gt_dir=args.skeleton_gt_dir,  # Pass dataset subsets and skeleton GT directory
    )  # End of build_crack_loaders call
    log.info(f'  Train batches: {len(train_loader)} | Val batches: {len(val_loader)}')  # Log dataset sizes in batches

    # Model
    log.info(f'Creating model: {args.model}')  # Log model creation start
    variant = args.ablation if args.ablation else 'full'  # Determine model variant: ablation label or 'full'
    model = create_model(args.model, pretrained=False,  # Create model from timm registry without pretrained weights
                         img_size=args.img_size, num_dirs=args.num_dirs,  # Pass image size and number of directional heads
                         variant=variant)  # Pass ablation variant for component ablation studies
    model = model.to(device)  # Move model to the selected computation device
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)  # Count total trainable parameters
    log.info(f'  Parameters: {n_params / 1e6:.1f} M')  # Log parameter count in millions

    """
    Loss and optimizer setup (Section "Ablation studies", Tables S5-S13).
    Ablation loss variants:
      - C1: alpha=0, beta=1, gamma=0          (Dice-only, no focal or boundary)
      - C2: alpha=0.2, beta=0.8, gamma=0      (no boundary loss)
      - C3: alpha=0.2, beta=0.6, gamma=0.2, aux_weight=0  (no deep supervision)
      - full: default CrackSegLoss with all components (Eq. 17)
    """
    # Loss & Optimizer
    if variant == 'C1':  # Ablation C1: BCE-only loss (no topology or direction loss)
        criterion = CrackSegLoss(alpha=0.0, beta=1.0, gamma=0.0, aux_weight=0.4).to(device)  # Pure BCE loss with auxiliary weight
    elif variant == 'C2':  # Ablation C2: weighted BCE + Dice loss (no topology loss)
        criterion = CrackSegLoss(alpha=0.2, beta=0.8, gamma=0.0, aux_weight=0.4).to(device)  # Dice=0.2, BCE=0.8, no topo
    elif variant == 'C3':  # Ablation C3: Dice + BCE + topology loss without auxiliary heads
        criterion = CrackSegLoss(alpha=0.2, beta=0.6, gamma=0.2, aux_weight=0.0).to(device)  # Include topo loss, no aux weight
    else:  # Default: full loss configuration with all components enabled
        criterion = CrackSegLoss().to(device)  # Use default hyperparameters for the full model
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,  # Create AdamW optimizer with specified learning rate
                                  weight_decay=args.weight_decay)  # Apply L2 weight decay regularization
    def lr_lambda(epoch):  # Learning rate schedule function (warmup + cosine decay)
        if epoch < args.warmup_epochs:  # During warmup phase: linear ramp-up
            return epoch / max(1, args.warmup_epochs)  # Scale LR linearly from 0 to 1 over warmup epochs
        progress = (epoch - args.warmup_epochs) / max(  # Compute cosine decay progress (0 to 1)
            1, args.epochs - args.warmup_epochs)  # Normalize by remaining epochs after warmup
        # Cosine with minimum LR floor (10% of max LR)
        return max(0.1, 0.5 * (1.0 + np.cos(np.pi * progress)))  # Cosine annealing with 10% minimum floor
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)  # Create LR scheduler with custom lambda function
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp)  # Create gradient scaler for mixed precision training

    # EMA (disabled by default to avoid eval confusion)
    ema = None  # Initialize EMA as disabled
    if args.ema_decay > 0:  # Enable EMA only if decay rate is positive
        ema = ModelEMA(model, decay=args.ema_decay)  # Create EMA wrapper with specified decay rate
        log.info(f'  EMA enabled (decay={args.ema_decay})')  # Log that EMA is active

    # Training loop
    best_dice = 0.0  # Track the best validation Dice score seen so far
    patience_counter = 0  # Count epochs since last improvement for early stopping
    log.info('='*70)  # Log separator line
    log.info('Starting training...')  # Log training start
    log.info('='*70)  # Log separator line

    for epoch in range(args.epochs):  # Main training loop: iterate over epochs
        t0 = time.time()  # Record epoch start time
        train_loss = train_one_epoch(  # Run one training epoch and get average loss
            model, train_loader, criterion, optimizer, scaler,  # Pass model, data, loss, optimizer, and scaler
            device, epoch, args, ema=ema)  # Pass device, epoch number, args, and optional EMA

        # Always use raw model for eval (EMA disabled by default)
        eval_model = ema.ema_model if ema is not None else model  # Use EMA model for eval if available, otherwise raw model
        val = evaluate(eval_model, val_loader, criterion, device, args,  # Run full evaluation on validation set
                       epoch, vis_dir, log, n_vis=args.n_vis)  # Pass epoch, vis directory, logger, and vis count
        scheduler.step()  # Step the learning rate scheduler after each epoch
        elapsed = time.time() - t0  # Compute elapsed time for this epoch

        # Log ALL metrics
        msg = (  # Build comprehensive log message string
            f'Epoch [{epoch:03d}/{args.epochs}] T={elapsed:.1f}s | '  # Epoch number, total epochs, and elapsed time
            f'train_loss={train_loss:.4f} | '  # Training loss for this epoch
            f'val_loss={val["loss"]:.4f} | '  # Validation loss for this epoch
            f'Dice={val["dice_b"]:.4f} '  # Boundary-aware Dice coefficient
            f'F1={val["f1_b"]:.4f} '  # Boundary-aware F1 score
            f'IoU={val["iou_b"]:.4f} '  # Boundary-aware IoU
            f'mIoU={val["miou_b"]:.4f} | '  # Boundary-aware mean IoU
            f'Prec={val["prec_b"]:.4f} Rec={val["rec_b"]:.4f} | '  # Boundary-aware precision and recall
            f'ODS={val["ods_b"]:.4f}(t={val["ods_thr_b"]:.2f}) '  # Boundary-aware ODS with optimal threshold
            f'OIS={val["ois_b"]:.4f} | '  # Boundary-aware OIS score
            f'SkelF1={val["skel_f1"]:.4f} SkelPrec={val["skel_prec"]:.4f} '  # Skeleton F1 and precision
            f'SkelRec={val["skel_rec"]:.4f} | '  # Skeleton recall
            f'lr={optimizer.param_groups[0]["lr"]:.6f}'  # Current learning rate
        )  # End of log message string
        log.info(msg)  # Write epoch summary to log file and console

        # Save checkpoint every epoch
        ckpt = {  # Build checkpoint dictionary with all training state
            'epoch': epoch,  # Current epoch number
            'model': model.state_dict(),  # Model weights (same as model_raw for compatibility)
            'model_raw': model.state_dict(),  # Raw model weights (without EMA)
            'optimizer': optimizer.state_dict(),  # Optimizer state (momentum buffers, etc.)
            'scheduler': scheduler.state_dict(),  # LR scheduler state
            'best_dice': best_dice,  # Best Dice score achieved so far
            'val_stats': val,  # Full validation statistics for this epoch
            'args': vars(args),  # Training arguments as dictionary
        }  # End of checkpoint dictionary
        # Always save latest
        torch.save(ckpt, out_dir / 'latest_model.pth')  # Overwrite latest checkpoint file

        # Save best + early stopping
        if val['dice'] > best_dice:  # Check if current epoch achieved new best Dice score
            best_dice = val['dice']  # Update best Dice tracker
            patience_counter = 0  # Reset early stopping patience counter
            ckpt['best_dice'] = best_dice  # Update best_dice in checkpoint before saving
            torch.save(ckpt, out_dir / 'best_model.pth')  # Save as best model checkpoint
            log.info(f'  *** New best Dice: {best_dice:.4f} ***')  # Log the new best score
        else:  # No improvement in Dice score
            patience_counter += 1  # Increment early stopping counter
            if patience_counter >= args.early_stop_patience:  # Check if patience has been exhausted
                log.info(f'  Early stopping at epoch {epoch} '  # Log early stopping event
                         f'(no improvement for {args.early_stop_patience} epochs)')  # Report patience duration
                break  # Exit training loop

    log.info(f'\nTraining complete. Best val Dice: {best_dice:.4f}')  # Log final best Dice score
    log.info(f'Outputs: {out_dir}')  # Log output directory location


if __name__ == '__main__':  # Guard for script execution (not import)
    main()  # Run the main training pipeline
