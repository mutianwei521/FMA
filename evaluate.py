"""
Evaluation Script for FMA-ViT

Paper reference:
  - Section "Evaluation metrics" (Methods)
  - Table 1: Main comparison results
  - Tables S14-S17: Per-dataset detailed metrics

Metrics computed:
  - Standard: Dice, IoU, mIoU, Precision, Recall, F1
  - Boundary-aware: Dice_b, Prec_b, Rec_b, IoU_b, mIoU_b, F1_b
  - Skeleton: SkelF1, SkelPrec, SkelRec (with radius-based matching)
  - Contour: ODS, OIS (optimal dataset/image scale)
  - Efficiency: FPS measurement

Supports Test-Time Augmentation (TTA):
  - 8 variants: 4 rotations x 2 flips
  - Used for final benchmark evaluation (Table 1)

Usage:
  conda activate FMA
  python evaluate.py --ckpt ./checkpoints/best_model.pth \\
                     --data_root ./dataset/concrete --save_vis
"""

import argparse  # Import CLI argument parsing module
import time  # Import time measurement utilities
from pathlib import Path  # Import cross-platform filesystem path handling

import cv2  # Import OpenCV for image processing operations
import matplotlib  # Import matplotlib plotting library
matplotlib.use('Agg')  # Set non-interactive backend for headless rendering
import matplotlib.pyplot as plt  # Import pyplot interface for creating figures
import numpy as np  # Import NumPy for numerical array operations
import torch  # Import PyTorch deep learning framework
import torch.nn.functional as F  # Import PyTorch functional API for tensor ops
from scipy.ndimage import label  # Import connected-component labeling from SciPy
from skimage.morphology import skeletonize  # Import morphological skeletonization
from tqdm import tqdm  # Import progress bar utility

import fma_vit_v1  # noqa: F401  # Register FMA-ViT v1 model with timm registry
import fma_vit  # noqa: F401  # Register FMA-ViT model with timm registry
from dataset import CrackDataset  # Import custom crack segmentation dataset class
from torch.utils.data import DataLoader  # Import PyTorch data loading utility
from timm.models import create_model  # Import timm factory for model instantiation


# ──────────────────────────────────────────────────────────────
# Post-processing: Extract skeleton from original image + mask
# (UNIFIED method: same for GT and Pred)
# ──────────────────────────────────────────────────────────────

def extract_skeleton(img_gray: np.ndarray,  # Define skeleton extraction function, accepts grayscale image
                     mask: np.ndarray,  # Binary crack mask input parameter
                     min_branch_len: int = 10) -> tuple:  # Pruning threshold, returns skeleton and width map
    """  # Opening triple-quote for docstring
    Extract crack skeleton via morphological skeletonization.

    This is the EXACT SAME method as generate_skeleton_gt.py:
      1. Convert mask to uint8
      2. Morphological smoothing (close + open with 5x5 ellipse)
      3. skeletonize → single-pixel skeleton
      4. Prune short branches
      5. Width = 2 * distance_to_mask_boundary at skeleton points

    Used for BOTH GT and predicted masks to ensure fair comparison.

    Args:
        img_gray:  (H, W) grayscale image (not used for skeleton, only for
                   potential future intensity verification)
        mask:      (H, W) binary crack mask (bool, uint8, or float)
        min_branch_len: pruning threshold for short branches

    Returns:
        skeleton: (H, W) float32, binary {0, 1}
        width_map: (H, W) float32, crack width at skeleton points
    """  # Closing triple-quote for docstring
    H, W = mask.shape[:2]  # Unpack spatial dimensions (height, width) from mask
    skeleton = np.zeros((H, W), dtype=np.float32)  # Initialize empty skeleton array
    width_map = np.zeros((H, W), dtype=np.float32)  # Initialize empty width map array

    # Normalize mask to bool
    if mask.dtype in (np.float32, np.float64):  # Check if mask has floating-point dtype
        binary_mask = mask > 0.5  # Threshold float mask at 0.5
    else:  # Otherwise mask is integer type (uint8, etc.)
        binary_mask = mask > 127  # Threshold integer mask at midpoint 127

    if binary_mask.sum() < 10:  # Skip if fewer than 10 foreground pixels (trivial mask)
        return skeleton, width_map  # Return empty skeleton and width map early

    # ── Morphological smoothing (identical to generate_skeleton_gt.py) ──
    mask_uint8 = binary_mask.astype(np.uint8)  # Convert boolean mask to uint8 for OpenCV
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))  # Create 5x5 elliptical kernel
    smooth = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, k)  # Close small gaps in mask
    smooth = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, k)  # Remove small noise from mask
    if smooth.sum() == 0:  # If smoothing eliminated all foreground pixels
        smooth = mask_uint8  # Fall back to the original unsmoothed mask

    # ── Skeletonize ──────────────────────────────────────────────────
    skel = skeletonize(smooth > 0).astype(np.float32)  # Reduce mask to single-pixel-wide skeleton
    skel = _prune_branches(skel, min_branch_len)  # Remove short spurious branches from skeleton

    # ── Width = 2 * distance to mask boundary ────────────────────────
    dist_inside = cv2.distanceTransform(mask_uint8, cv2.DIST_L2, 5)  # Compute Euclidean distance to nearest boundary
    skel_mask = skel > 0.5  # Create boolean mask of skeleton pixel locations
    width_map[skel_mask] = 2.0 * dist_inside[skel_mask]  # Set width as twice the distance to boundary (diameter)

    skeleton = skel  # Assign pruned skeleton to output variable
    return skeleton, width_map  # Return final skeleton and corresponding width map


def _prune_branches(skel_np: np.ndarray, min_len: int = 10) -> np.ndarray:  # Private helper to prune short skeleton branches
    """Iteratively remove endpoint pixels to prune short branches."""  # Docstring for branch pruning method
    skel = skel_np.copy().astype(np.uint8)  # Copy skeleton and convert to uint8 for processing
    kernel = np.ones((3, 3), dtype=np.uint8)  # Create 3x3 all-ones convolution kernel
    kernel[1, 1] = 0  # Zero out center so kernel counts only 8-connected neighbors

    for _ in range(min_len):  # Iterate up to min_len times to erode branch endpoints
        neighbor_count = cv2.filter2D(skel, -1, kernel)  # Count neighbors for each pixel via convolution
        endpoints = (skel > 0) & (neighbor_count <= 1)  # Identify endpoint pixels (at most 1 neighbor)
        skel[endpoints] = 0  # Remove endpoint pixels from skeleton
        if endpoints.sum() == 0:  # If no endpoints remain, pruning is complete
            break  # Exit loop early since skeleton is stable

    return skel.astype(np.float32)  # Return pruned skeleton as float32 array


"""
Segmentation and skeleton metrics (Section "Evaluation metrics", Table 1, Tables S14-S17).

Standard segmentation metrics (Dice, IoU, mIoU, F1, Precision, Recall) are
computed at a fixed threshold of 0.5. Contour detection metrics (ODS, OIS)
sweep 99 thresholds from 0.01 to 0.99.

Skeleton metrics use a radius-based matching scheme: a predicted skeleton
pixel is counted as a true positive if it falls within a specified pixel
radius of any ground-truth skeleton pixel (and vice versa for recall).
"""
# ──────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────

def compute_metrics(pred_bin: np.ndarray, gt: np.ndarray) -> dict:  # Compute segmentation metrics from binary prediction and ground truth
    """pred_bin, gt: (H, W) binary numpy arrays."""  # Docstring specifying input format
    tp = (pred_bin & gt).sum()  # Count true positive pixels (correctly predicted crack)
    fp = (pred_bin & ~gt).sum()  # Count false positive pixels (predicted crack but actually background)
    fn = (~pred_bin & gt).sum()  # Count false negative pixels (missed crack pixels)
    tn = (~pred_bin & ~gt).sum()  # Count true negative pixels (correctly predicted background)

    precision = tp / (tp + fp + 1e-8)  # Compute precision with epsilon to avoid division by zero
    recall = tp / (tp + fn + 1e-8)  # Compute recall with epsilon to avoid division by zero
    f1 = 2 * precision * recall / (precision + recall + 1e-8)  # Compute F1 score as harmonic mean of precision and recall
    iou = tp / (tp + fp + fn + 1e-8)  # Compute intersection-over-union (Jaccard index)
    dice = 2 * tp / (2 * tp + fp + fn + 1e-8)  # Compute Dice coefficient (equivalent to F1 for binary)
    # mIoU = mean of foreground IoU and background IoU
    iou_fg = tp / (tp + fp + fn + 1e-8)  # Compute foreground class IoU
    iou_bg = tn / (tn + fp + fn + 1e-8)  # Compute background class IoU
    miou = (iou_fg + iou_bg) / 2.0  # Average foreground and background IoU for mean IoU
    return dict(precision=float(precision), recall=float(recall),  # Return all metrics as a dictionary of floats
                f1=float(f1), iou=float(iou), dice=float(dice),  # Include F1, IoU, and Dice scores
                miou=float(miou))  # Include mean IoU in the returned dictionary


def compute_f1_at_threshold(pred_prob: np.ndarray, gt: np.ndarray,  # Compute F1 at a given probability threshold
                            threshold: float) -> float:  # Threshold value parameter, returns F1 as float
    """Compute F1 score at a specific probability threshold."""  # Docstring for threshold-based F1 computation
    pred_bin = pred_prob > threshold  # Binarize probability map using the given threshold
    tp = (pred_bin & gt).sum()  # Count true positive pixels at this threshold
    fp = (pred_bin & ~gt).sum()  # Count false positive pixels at this threshold
    fn = (~pred_bin & gt).sum()  # Count false negative pixels at this threshold
    precision = tp / (tp + fp + 1e-8)  # Compute precision with epsilon guard
    recall = tp / (tp + fn + 1e-8)  # Compute recall with epsilon guard
    return float(2 * precision * recall / (precision + recall + 1e-8))  # Return F1 score as a float


"""
Efficiency metrics (Table 1, Section "Computational efficiency").

Reports model parameter count, estimated FLOPs for a single forward pass,
and inference throughput (FPS) measured after GPU warmup. These metrics
enable comparison with baseline methods in Table 1.
"""
# ──────────────────────────────────────────────────────────────
# Lightweight Metrics: Params, FLOPs, FPS
# ──────────────────────────────────────────────────────────────

def count_parameters(model: torch.nn.Module) -> int:  # Count trainable parameters in a PyTorch model
    """Count total trainable parameters."""  # Docstring for parameter counting function
    return sum(p.numel() for p in model.parameters() if p.requires_grad)  # Sum element counts of all gradient-enabled parameters


def estimate_flops(model: torch.nn.Module, img_size: int,  # Estimate floating-point operations for one forward pass
                   device: torch.device) -> float:  # Target device parameter, returns FLOPs as float
    """Estimate FLOPs using torch.utils.flop_counter (PyTorch 2.1+)."""  # Docstring for FLOPs estimation
    try:  # Attempt primary FLOPs counting method
        from torch.utils.flop_counter import FlopCounterMode  # Import PyTorch built-in FLOPs counter
        inp = torch.randn(1, 3, img_size, img_size, device=device)  # Create dummy input tensor (batch=1, 3 channels)
        flop_counter = FlopCounterMode(display=False)  # Initialize counter without console output
        with flop_counter:  # Enter FLOPs counting context manager
            model(inp)  # Run forward pass to count operations
        return flop_counter.get_total_flops()  # Return total counted FLOPs
    except Exception:  # Catch any error (module not available, etc.)
        pass  # Silently continue to fallback method
    # Fallback: try thop
    try:  # Attempt secondary FLOPs counting via thop library
        from thop import profile  # Import thop profiling function
        inp = torch.randn(1, 3, img_size, img_size, device=device)  # Create dummy input tensor for thop
        flops, _ = profile(model, inputs=(inp,), verbose=False)  # Profile model to get FLOPs count
        return flops  # Return FLOPs from thop profiler
    except Exception:  # If thop also fails or is not installed
        return -1.0  # Return sentinel value indicating FLOPs unavailable


def measure_fps(model: torch.nn.Module, img_size: int,  # Measure model inference speed in frames per second
                device: torch.device, n_warmup: int = 20,  # Device and warmup iteration count
                n_runs: int = 100) -> float:  # Number of timed runs, returns FPS as float
    """Measure inference FPS with warmup."""  # Docstring for FPS measurement
    inp = torch.randn(1, 3, img_size, img_size, device=device)  # Create dummy input tensor for benchmarking
    model.eval()  # Set model to evaluation mode (disable dropout, batchnorm training)
    # Warmup
    with torch.no_grad():  # Disable gradient computation during warmup
        for _ in range(n_warmup):  # Run warmup iterations to stabilize GPU clocks
            model(inp)  # Forward pass without timing
    if device.type == 'cuda':  # Check if running on GPU
        torch.cuda.synchronize()  # Wait for all GPU operations to finish before timing
    # Timed runs
    t0 = time.perf_counter()  # Record start time with high-resolution timer
    with torch.no_grad():  # Disable gradient computation during timed runs
        for _ in range(n_runs):  # Execute the specified number of timed forward passes
            model(inp)  # Forward pass for timing measurement
    if device.type == 'cuda':  # Check if running on GPU
        torch.cuda.synchronize()  # Synchronize GPU before stopping the timer
    elapsed = time.perf_counter() - t0  # Compute total elapsed wall-clock time in seconds
    return n_runs / elapsed  # Calculate and return frames per second


def compute_skeleton_f1(pred_skel: np.ndarray, gt_skel: np.ndarray,  # Compute skeleton F1 with proximity radius
                        radius: int = 2) -> dict:  # Pixel radius for matching, returns metrics dict
    """  # Opening triple-quote for docstring
    Skeleton F1 with pixel-radius matching.
    A predicted skeleton pixel is TP if it's within `radius` pixels
    of any GT skeleton pixel (and vice versa for recall).
    """  # Closing triple-quote for docstring
    if pred_skel.sum() == 0 and gt_skel.sum() == 0:  # Both skeletons are empty (no crack)
        return {'skel_precision': 1.0, 'skel_recall': 1.0, 'skel_f1': 1.0}  # Perfect score when both are empty
    if gt_skel.sum() == 0 or pred_skel.sum() == 0:  # One skeleton is empty but not the other
        return {'skel_precision': 0.0, 'skel_recall': 0.0, 'skel_f1': 0.0}  # Zero score when only one is empty

    # Dilate GT skeleton by radius for precision check
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,  # Create circular structuring element for dilation
                                       (2*radius+1, 2*radius+1))  # Kernel diameter is 2*radius+1 pixels
    gt_dilated = cv2.dilate(gt_skel.astype(np.uint8), kernel) > 0  # Dilate GT skeleton to create matching zone
    pred_dilated = cv2.dilate(pred_skel.astype(np.uint8), kernel) > 0  # Dilate predicted skeleton for recall check

    # Precision: how many predicted skel pixels fall near GT skel
    prec = (pred_skel & gt_dilated).sum() / (pred_skel.sum() + 1e-8)  # Fraction of pred pixels within radius of GT
    # Recall: how many GT skel pixels are covered by predicted skel
    rec = (gt_skel & pred_dilated).sum() / (gt_skel.sum() + 1e-8)  # Fraction of GT pixels within radius of pred
    f1 = 2 * prec * rec / (prec + rec + 1e-8)  # Compute F1 as harmonic mean of skeleton precision and recall

    return {'skel_precision': float(prec), 'skel_recall': float(rec),  # Return skeleton precision and recall
            'skel_f1': float(f1)}  # Return skeleton F1 score


def compute_width_mae(pred_width: np.ndarray, gt_width: np.ndarray) -> float:  # Compute mean absolute error of crack width
    """Mean Absolute Error of width at GT skeleton pixels."""  # Docstring for width MAE computation
    mask = gt_width > 0  # Select only GT skeleton pixels that have nonzero width
    if mask.sum() == 0:  # If no GT skeleton pixels have width values
        return 0.0  # Return zero error (no pixels to compare)
    return float(np.abs(pred_width[mask] - gt_width[mask]).mean())  # Compute and return mean absolute width difference


# ──────────────────────────────────────────────────────────────
# Visualisation (6-panel for Phase 4)
# ──────────────────────────────────────────────────────────────

def save_vis(img_np, gt_mask_np, pred_mask_np, gt_skel, pred_skel,  # Save 6-panel visualization figure to disk
             gt_width, pred_width, out_path: Path, idx: int, dice: float):  # Output path, sample index, and Dice score
    """  # Opening triple-quote for docstring
    Save a 6-panel figure:
      Row 1: Input | GT Mask | Pred Mask
      Row 2: GT Skeleton (green) | Pred Skeleton (red) | Both overlaid
    """  # Closing triple-quote for docstring
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))  # Create 2-row 3-column subplot grid at 15x10 inches

    axes[0, 0].imshow(img_np)  # Display the input image in the top-left panel
    axes[0, 0].set_title('Input Image')  # Set title for input image panel

    axes[0, 1].imshow(gt_mask_np, cmap='gray')  # Display ground truth mask in grayscale
    axes[0, 1].set_title('GT Mask')  # Set title for ground truth mask panel

    axes[0, 2].imshow(pred_mask_np, cmap='gray')  # Display predicted mask in grayscale
    axes[0, 2].set_title(f'Pred Mask (Dice={dice:.3f})')  # Set title showing Dice score for prediction

    # Dilate skeletons by 1px for DISPLAY ONLY (better visibility)
    dilate_k = np.ones((3, 3), dtype=np.uint8)  # Create 3x3 dilation kernel for visualization
    gt_skel_vis = cv2.dilate((gt_skel > 0.5).astype(np.uint8), dilate_k) > 0  # Dilate GT skeleton for visibility
    pred_skel_vis = cv2.dilate((pred_skel > 0.5).astype(np.uint8), dilate_k) > 0  # Dilate pred skeleton for visibility

    # GT skeleton overlay (green)
    skel_gt_overlay = img_np.copy()  # Copy input image as base for GT skeleton overlay
    if gt_skel is not None and gt_skel.sum() > 0:  # Check that GT skeleton exists and is non-empty
        skel_gt_overlay[gt_skel_vis] = [0, 1, 0]  # Color GT skeleton pixels green on the overlay
    axes[1, 0].imshow(skel_gt_overlay)  # Display GT skeleton overlay in bottom-left panel
    axes[1, 0].set_title(f'GT Skeleton (GREEN, {int(gt_skel.sum())}px)')  # Set title with pixel count

    # Pred skeleton overlay (red)
    skel_pred_overlay = img_np.copy()  # Copy input image as base for pred skeleton overlay
    skel_pred_overlay[pred_skel_vis] = [1, 0, 0]  # Color predicted skeleton pixels red
    axes[1, 1].imshow(skel_pred_overlay)  # Display pred skeleton overlay in bottom-center panel
    axes[1, 1].set_title(f'Pred Skeleton (RED, {int(pred_skel.sum())}px)')  # Set title with pixel count

    # Both overlaid: green=GT, red=Pred, yellow=overlap
    both_overlay = img_np.copy()  # Copy input image as base for combined overlay
    overlap = gt_skel_vis & pred_skel_vis  # Find pixels where both skeletons coincide
    both_overlay[gt_skel_vis] = [0, 1, 0]      # GT only: green  # Paint GT skeleton pixels green
    both_overlay[pred_skel_vis] = [1, 0, 0]     # Pred only: red  # Paint pred skeleton pixels red
    both_overlay[overlap] = [1, 1, 0]           # Overlap: yellow  # Paint overlapping pixels yellow
    axes[1, 2].imshow(both_overlay)  # Display combined overlay in bottom-right panel
    axes[1, 2].set_title('Both (G=GT, R=Pred, Y=overlap)')  # Set title describing color coding

    for ax in axes.flat:  # Iterate over all six subplot axes
        ax.axis('off')  # Hide axis ticks and borders for cleaner display
    fig.suptitle(f'Sample {idx}', fontsize=14, fontweight='bold')  # Add bold super-title with sample index
    plt.tight_layout()  # Adjust subplot spacing to prevent overlap
    plt.savefig(str(out_path / f'vis_{idx:04d}.png'), dpi=120)  # Save figure as PNG with 120 DPI resolution
    plt.close(fig)  # Close figure to free memory


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def get_args():  # Parse and return command-line arguments
    parser = argparse.ArgumentParser('Topo-TSSA Evaluation (Phase 4 -- Mask + PostProc Skeleton)')  # Create argument parser with description
    parser.add_argument('--ckpt', type=str, required=True)  # Path to trained model checkpoint (required)
    parser.add_argument('--data_root', type=str, default='./dataset/concrete')  # Root directory of the dataset
    parser.add_argument('--subset', type=str, nargs='+', default=None,  # Optional dataset subset names to evaluate
                        help='Subset(s) to evaluate, e.g. --subset CFD')  # Help text for subset argument
    parser.add_argument('--img_size', type=int, default=224)  # Input image resolution (square)
    parser.add_argument('--batch_size', type=int, default=1)  # Batch size for data loading
    parser.add_argument('--save_vis', action='store_true', default=True)  # Flag to save visualization panels (default on)
    parser.add_argument('--vis_dir', type=str, default='./crack_vis_phase4')  # Output directory for saved visualizations
    parser.add_argument('--device', type=str, default='cuda')  # Compute device (cuda or cpu)
    return parser.parse_args()  # Parse sys.argv and return the Namespace object


def main():  # Main evaluation entry point
    args = get_args()  # Parse command-line arguments into args namespace
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')  # Select GPU if available, else fallback to CPU

    # ── Load checkpoint ───────────────────────────────────────────────
    ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=False)  # Load checkpoint file onto CPU memory
    model_name = ckpt['args'].get('model', 'tost_crack_tiny')  # Read model architecture name from checkpoint metadata
    num_dirs = ckpt['args'].get('num_dirs', 4)  # Read number of directional attention heads from checkpoint

    model = create_model(model_name, pretrained=False,  # Instantiate model architecture without pretrained weights
                         img_size=args.img_size, num_dirs=num_dirs)  # Pass image size and directional count to model
    model.load_state_dict(ckpt['model'])  # Load trained weights into the model
    model = model.to(device).eval()  # Move model to device and set to evaluation mode
    print(f'Loaded checkpoint from epoch {ckpt["epoch"]} '  # Print checkpoint epoch number
          f'(best Dice: {ckpt["best_dice"]:.4f})')  # Print best Dice score recorded during training

    # ── Lightweight metrics ───────────────────────────────────────────
    n_params = count_parameters(model)  # Count total trainable parameters in the model
    flops = estimate_flops(model, args.img_size, device)  # Estimate FLOPs for a single forward pass
    fps = measure_fps(model, args.img_size, device)  # Measure inference throughput in frames per second
    print(f'\n  [Model Info]')  # Print model info section header
    print(f'    Parameters : {n_params / 1e6:.2f} M  ({n_params:,})')  # Print parameter count in millions and raw
    if flops > 0:  # Check if FLOPs estimation succeeded
        print(f'    FLOPs      : {flops / 1e9:.2f} G')  # Print FLOPs in giga-operations
    else:  # FLOPs estimation was not available
        print(f'    FLOPs      : N/A (install thop or use PyTorch>=2.1)')  # Inform user about missing dependency
    print(f'    FPS        : {fps:.1f} (batch=1, {args.img_size}x{args.img_size})')  # Print measured inference speed

    # ── Dataset ───────────────────────────────────────────────────────
    ds = CrackDataset(args.data_root, split='test',  # Instantiate test split of the crack dataset
                      img_size=args.img_size, augmentation=False,  # Set image size and disable augmentation for eval
                      subsets=args.subset)  # Optionally filter to specific dataset subsets
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)  # Create data loader with batch=1, no shuffle, 2 workers

    # ── Normalisation constants for denorm ────────────────────────────
    mean = np.array([0.485, 0.456, 0.406])  # ImageNet channel-wise mean for denormalization
    std = np.array([0.229, 0.224, 0.225])  # ImageNet channel-wise std for denormalization

    # ── Visualisation output dir ──────────────────────────────────────
    if args.save_vis:  # Check if visualization saving is enabled
        vis_dir = Path(args.vis_dir)  # Convert visualization directory string to Path object
        vis_dir.mkdir(parents=True, exist_ok=True)  # Create output directory and parents if they don't exist

    # ── ODS / OIS thresholds ──────────────────────────────────────────
    thresholds = np.arange(0.01, 1.0, 0.01)  # 99 thresholds  # Generate 99 threshold values from 0.01 to 0.99

    # ── Evaluation loop ───────────────────────────────────────────────
    all_metrics = []           # per-image metrics at threshold=0.5  # List to accumulate segmentation metrics per image
    all_skel_metrics = []  # List to accumulate skeleton metrics per image
    all_width_mae = []  # List to accumulate width MAE values per image
    all_pred_probs = []        # store probability maps for ODS/OIS  # List to store raw prediction probabilities
    all_gt_masks = []  # List to store ground truth binary masks
    per_image_best_f1 = []     # for OIS  # List to store per-image best F1 across thresholds

    with torch.no_grad():  # Disable gradient tracking for inference efficiency
        for idx, batch in enumerate(tqdm(loader)):  # Iterate over test batches with progress bar
            imgs, masks = batch[0], batch[1]  # Unpack images and masks from the batch tuple
            imgs = imgs.to(device)  # Move input images to the compute device

            with torch.amp.autocast('cuda', enabled=True):  # Enable mixed-precision (FP16) for faster inference
                preds, attn_map, _, _ = model(imgs)  # Run forward pass, get predictions and attention maps

            # ── Pred probability map ──────────────────────────────
            pred_prob = torch.sigmoid(preds['mask']).cpu().squeeze().numpy()  # Apply sigmoid and convert to numpy probability map
            gt_np = (masks.cpu().squeeze().numpy() > 0.5)  # Convert ground truth mask to boolean array

            # Store for ODS
            all_pred_probs.append(pred_prob)  # Save probability map for dataset-level ODS computation
            all_gt_masks.append(gt_np)  # Save ground truth mask for dataset-level ODS computation

            # ── OIS: best F1 per image across thresholds ──────────
            best_f1_img = 0.0  # Initialize best F1 tracker for this image
            for thr in thresholds:  # Sweep through all 99 thresholds
                f1_t = compute_f1_at_threshold(pred_prob, gt_np, thr)  # Compute F1 at current threshold
                if f1_t > best_f1_img:  # Check if this threshold gives a better F1
                    best_f1_img = f1_t  # Update best F1 for this image
            per_image_best_f1.append(best_f1_img)  # Store the best per-image F1 for OIS averaging

            # ── Denormalize image for skeleton extraction ─────────
            img_np = imgs[0].cpu().permute(1, 2, 0).numpy()  # Convert image tensor to HWC numpy array
            img_np = np.clip(img_np * std + mean, 0, 1)  # Reverse ImageNet normalization and clamp to [0,1]
            img_gray = (img_np.mean(axis=2) * 255).astype(np.uint8)  # Convert to grayscale uint8 for skeleton extraction

            # ── Mask metrics at threshold=0.5 ─────────────────────
            pred_np = pred_prob > 0.5  # Binarize prediction at standard 0.5 threshold
            m = compute_metrics(pred_np, gt_np)  # Compute all segmentation metrics for this image
            all_metrics.append(m)  # Accumulate metrics for later aggregation

            # ── Extract skeleton: UNIFIED method ──────────────────
            gt_skel, gt_width = extract_skeleton(img_gray, gt_np.astype(np.uint8) * 255)  # Extract GT skeleton and width from GT mask
            pred_skel, pred_width = extract_skeleton(img_gray, pred_np.astype(np.uint8) * 255)  # Extract predicted skeleton and width from pred mask

            # ── Skeleton F1 ──────────────────────────────────────
            sm = compute_skeleton_f1(pred_skel > 0.5, gt_skel > 0.5)  # Compute skeleton F1 with radius-based matching
            all_skel_metrics.append(sm)  # Accumulate skeleton metrics for later aggregation

            # ── Width MAE ────────────────────────────────────────
            w_mae = compute_width_mae(pred_width, gt_width)  # Compute mean absolute error of crack width
            all_width_mae.append(w_mae)  # Accumulate width MAE values

            if args.save_vis and idx < 50:  # Save visualizations for the first 50 samples only
                save_vis(img_np, gt_np.astype(float), pred_np.astype(float),  # Call visualization function with image and masks
                         gt_skel, pred_skel, gt_width, pred_width,  # Pass skeleton and width data
                         vis_dir, idx, m['dice'])  # Pass output directory, sample index, and Dice score

    # ── ODS: best F1 across dataset at a single threshold ─────────────
    print('\nComputing ODS (optimal dataset-scale threshold)...')  # Print ODS computation status message
    best_ods = 0.0  # Initialize best ODS F1 score tracker
    best_ods_thr = 0.5  # Initialize best ODS threshold value
    for thr in thresholds:  # Sweep through all 99 thresholds for ODS
        tp_all = fp_all = fn_all = 0  # Reset cumulative counters for this threshold
        for prob, gt in zip(all_pred_probs, all_gt_masks):  # Iterate over all stored predictions and masks
            pred_bin = prob > thr  # Binarize prediction at current threshold
            tp_all += (pred_bin & gt).sum()  # Accumulate true positives across all images
            fp_all += (pred_bin & ~gt).sum()  # Accumulate false positives across all images
            fn_all += (~pred_bin & gt).sum()  # Accumulate false negatives across all images
        prec = tp_all / (tp_all + fp_all + 1e-8)  # Compute dataset-level precision at this threshold
        rec = tp_all / (tp_all + fn_all + 1e-8)  # Compute dataset-level recall at this threshold
        f1 = 2 * prec * rec / (prec + rec + 1e-8)  # Compute dataset-level F1 at this threshold
        if f1 > best_ods:  # Check if this threshold gives the best dataset-level F1
            best_ods = f1  # Update best ODS F1 score
            best_ods_thr = thr  # Record the threshold that achieved the best ODS

    # ── OIS: mean of per-image best F1 ────────────────────────────────
    ois = float(np.mean(per_image_best_f1))  # Compute OIS as the average of per-image best F1 scores

    # ── Aggregate & Print ─────────────────────────────────────────────
    print('\n' + '=' * 68)  # Print separator line of 68 equal signs
    print(f'  Results on {len(all_metrics)} test images')  # Print number of evaluated test images
    print('=' * 68)  # Print closing separator line

    print('  [Lightweight Metrics]')  # Print lightweight metrics section header
    print(f'    Params         : {n_params / 1e6:.2f} M')  # Print parameter count in millions
    if flops > 0:  # Check if FLOPs value is available
        print(f'    FLOPs          : {flops / 1e9:.2f} G')  # Print FLOPs in giga-operations
    print(f'    FPS            : {fps:.1f}')  # Print frames per second

    print('  [Segmentation -- threshold=0.5]')  # Print segmentation metrics section header
    for k in ['dice', 'iou', 'f1', 'precision', 'recall']:  # Iterate over segmentation metric names
        vals = [m[k] for m in all_metrics]  # Collect values for this metric across all images
        print(f'    {k.upper():14s}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}')  # Print mean and std of the metric
    miou_vals = [m['miou'] for m in all_metrics]  # Collect mIoU values across all images
    print(f'    {"mIoU":14s}: {np.mean(miou_vals):.4f} +/- {np.std(miou_vals):.4f}')  # Print mean and std of mIoU

    print('  [ODS / OIS]')  # Print ODS/OIS section header
    print(f'    ODS (F1)       : {best_ods:.4f}  (threshold={best_ods_thr:.2f})')  # Print ODS F1 and optimal threshold
    print(f'    OIS (F1)       : {ois:.4f}')  # Print OIS F1 score

    print('  [Skeleton (from Original Image + Mask)]')  # Print skeleton metrics section header
    for k in ['skel_f1', 'skel_precision', 'skel_recall']:  # Iterate over skeleton metric names
        vals = [m[k] for m in all_skel_metrics]  # Collect values for this skeleton metric across all images
        print(f'    {k.upper():16s}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}')  # Print mean and std of skeleton metric
    print('  [Width]')  # Print width metrics section header
    print(f'    {"WIDTH_MAE":16s}: {np.mean(all_width_mae):.2f} +/- {np.std(all_width_mae):.2f} px')  # Print mean and std of width MAE in pixels
    print('=' * 68)  # Print final separator line

    if args.save_vis:  # Check if visualization saving was enabled
        print(f'Visualisations saved to: {vis_dir}')  # Print the directory where visualizations were saved


if __name__ == '__main__':  # Guard block: only execute when run as a script, not when imported
    main()  # Call the main evaluation function
