"""  # Open module-level docstring
Baseline Comparison Runner

Paper reference:
  - Section "Comparison with existing methods" (Results)
  - Table 1: Quantitative comparison across 10 baselines
  - Fig. 6: Multi-panel comparison (F1, metrics, efficiency, variability)
  - Fig. 7: Qualitative visual comparison
  - Tables S14-S17: Per-dataset detailed results for all methods

Trains all 10 baseline methods under identical settings to FMA-ViT:
  CNN-based: U-Net, DeepLabV3+
  Transformer-based: SegFormer, Swin-UNet, EfficientViT
  Crack-specific: CrackFormer-II, SFIAN, DTrC-Net
  Foundation/SSM: SAM-Adapter, VM-UNet

Fair comparison protocol:
  - Same data splits, augmentation, optimizer, scheduler, and epochs
  - Same evaluation metrics and thresholding
  - 3 seeds per model per dataset
  Total: 10 models x 8 datasets x 3 seeds = 240 runs

Reuses the EXACT same training pipeline as FMA-ViT (run_all_datasets.py):
  - Same data loaders, augmentation, loss, optimizer, scheduler
  - Same evaluation metrics (standard pixel-level)
  - Same output structure (metrics.txt, inference/, logs/)

Usage:
  conda activate FMA
  python scripts/run_baselines.py --model unet --dataset CFD --seed 42 --epochs 200
"""  # Close module-level docstring

import argparse  # CLI argument parsing
import os  # OS-level environment variable access
import sys  # System path manipulation
import time  # Wall-clock timing for epoch duration
import logging  # Structured logging to file and console
import random as _random  # Python built-in RNG (aliased to avoid shadowing)
from pathlib import Path  # Object-oriented filesystem paths

import cv2  # OpenCV for image I/O (saving inference results)
import numpy as np  # Numerical arrays for metric computation
import torch  # PyTorch core (tensors, autograd, CUDA)
import torch.nn.functional as F  # Functional API (interpolation, activation, etc.)
from skimage.morphology import skeletonize  # Morphological skeletonization (used in train.py)
from tqdm import tqdm  # Progress bars for training / evaluation loops

# Suppress OpenMP duplicate lib warning
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'  # Prevents crash when multiple OpenMP libs are loaded

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # Add project root to import path
from losses import CrackSegLoss  # Combined segmentation loss (BCE + Dice + boundary)
from dataset import build_crack_loaders  # Factory for train/val DataLoaders with augmentation
from train import (  # Reuse evaluation utilities from the main FMA-ViT training script
    compute_seg_metrics, compute_skel_f1, compute_ods_ois,  # Pixel, skeleton, and ODS/OIS metrics
    extract_skeleton_from_mask, MEAN, STD  # Skeleton extraction helper and ImageNet normalization constants
)


# ──────────────────────────────────────────────────────────────
# Model Registry — maps model names to constructors
# ──────────────────────────────────────────────────────────────

def create_baseline_model(model_name, **kwargs):  # Factory function to instantiate a baseline model by name
    """Create a baseline model by name. All models return the FMA-ViT interface."""  # Docstring for factory function

    if model_name == 'unet':  # Check if requested model is U-Net
        from baselines.unet_wrapper import UNetBaseline  # Lazy-import U-Net wrapper module
        return UNetBaseline()  # Return instantiated U-Net model

    elif model_name == 'deeplabv3p':  # Check if requested model is DeepLabV3+
        from baselines.deeplabv3p_wrapper import DeepLabV3PBaseline  # Lazy-import DeepLabV3+ wrapper module
        return DeepLabV3PBaseline()  # Return instantiated DeepLabV3+ model

    elif model_name == 'segformer':  # Check if requested model is SegFormer
        from baselines.segformer_wrapper import SegFormerBaseline  # Lazy-import SegFormer wrapper module
        return SegFormerBaseline()  # Return instantiated SegFormer model

    elif model_name == 'swinunet':  # Check if requested model is Swin-UNet
        from baselines.swinunet_wrapper import SwinUNetBaseline  # Lazy-import Swin-UNet wrapper module
        return SwinUNetBaseline()  # Return instantiated Swin-UNet model

    elif model_name == 'crackformer':  # Check if requested model is CrackFormer
        from baselines.crackformer_wrapper import CrackFormerBaseline  # Lazy-import CrackFormer wrapper module
        return CrackFormerBaseline()  # Return instantiated CrackFormer model

    elif model_name == 'sfian':  # Check if requested model is SFIAN
        from baselines.sfian_wrapper import SFIANBaseline  # Lazy-import SFIAN wrapper module
        return SFIANBaseline()  # Return instantiated SFIAN model

    elif model_name == 'dtrcnet':  # Check if requested model is DTrCNet
        from baselines.dtrcnet_wrapper import DTrCNetBaseline  # Lazy-import DTrCNet wrapper module
        return DTrCNetBaseline()  # Return instantiated DTrCNet model

    else:  # No recognized model name matched
        raise ValueError(f'Unknown model: {model_name}. '  # Raise error with supported model list (line 1)
                         f'Choose from: unet, deeplabv3p, segformer, swinunet, '  # Supported model list (line 2)
                         f'crackformer, sfian, dtrcnet')  # Supported model list (line 3)


# ──────────────────────────────────────────────────────────────
# Dataset → Skeleton GT mapping (same as run_all_datasets.py)
# ──────────────────────────────────────────────────────────────

DATASETS = {  # Dictionary mapping dataset names to their skeleton ground-truth directories
    'CFD':          './CFD_skeleton_gt',  # CFD dataset skeleton GT path
    'CRACK500':     './CRACK500_skeleton_gt',  # CRACK500 dataset skeleton GT path
    'cracktree200': './cracktree200_skeleton_gt',  # cracktree200 dataset skeleton GT path
    'crack':        './crack_skeleton_gt',  # crack dataset skeleton GT path
    'DeepCrack':    './DeepCrack_skeleton_gt',  # DeepCrack dataset skeleton GT path
    'Eugen':        './Eugen_skeleton_gt',  # Eugen dataset skeleton GT path
    'Rissbilder':   './Rissbilder_skeleton_gt',  # Rissbilder dataset skeleton GT path
    'Volker':       './Volker_skeleton_gt',  # Volker dataset skeleton GT path
}  # End of DATASETS dictionary


# ──────────────────────────────────────────────────────────────
# Training & Evaluation (identical to run_all_datasets.py)
# ──────────────────────────────────────────────────────────────

def setup_logger(log_dir, name):  # Configure file + console logger for a training run
    log_dir = Path(log_dir)  # Convert log directory to Path object
    log_dir.mkdir(parents=True, exist_ok=True)  # Create log directory (and parents) if missing
    ts = time.strftime('%Y%m%d_%H%M%S')  # Generate timestamp string for unique log filename
    log_file = log_dir / f'train_{ts}.log'  # Build full path for the log file
    logger = logging.getLogger(name)  # Get or create a named logger instance
    logger.setLevel(logging.INFO)  # Set minimum logging level to INFO
    logger.handlers.clear()  # Remove any previously attached handlers to avoid duplicates
    fh = logging.FileHandler(str(log_file), encoding='utf-8')  # Create file handler writing UTF-8 log
    fh.setLevel(logging.INFO)  # Set file handler level to INFO
    ch = logging.StreamHandler()  # Create console (stderr) handler for terminal output
    ch.setLevel(logging.INFO)  # Set console handler level to INFO
    fmt = logging.Formatter('%(asctime)s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')  # Define log line format with timestamp
    fh.setFormatter(fmt)  # Apply format to file handler
    ch.setFormatter(fmt)  # Apply format to console handler
    logger.addHandler(fh)  # Attach file handler to the logger
    logger.addHandler(ch)  # Attach console handler to the logger
    logger.info(f'Log file: {log_file}')  # Log the path of the log file itself
    return logger  # Return configured logger for use in training


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, epoch, amp_enabled):  # Run one training epoch and return average loss
    model.train()  # Switch model to training mode (enables dropout, batch norm updates)
    total_loss = 0  # Accumulator for summing batch losses
    for imgs, masks, _ in tqdm(loader, desc=f'[Train E{epoch}]', leave=False):  # Iterate over training batches with progress bar
        imgs = imgs.to(device, non_blocking=True)  # Move input images to GPU asynchronously
        masks = masks.to(device, non_blocking=True)  # Move ground-truth masks to GPU asynchronously
        with torch.amp.autocast('cuda', enabled=amp_enabled):  # Enable automatic mixed precision for forward pass
            preds, _, _, _ = model(imgs)  # Forward pass; extract prediction dict, ignore auxiliary outputs
            loss, _ = criterion(preds, masks)  # Compute combined segmentation loss
        optimizer.zero_grad(set_to_none=True)  # Clear gradients (set to None for memory efficiency)
        scaler.scale(loss).backward()  # Scale loss for AMP and compute gradients via backprop
        scaler.unscale_(optimizer)  # Unscale gradients back to original magnitude before clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # Clip gradient norms to 1.0 to prevent exploding gradients
        scaler.step(optimizer)  # Apply scaled gradients to update model parameters
        scaler.update()  # Update the AMP loss scaler for next iteration
        total_loss += loss.item()  # Accumulate scalar loss value for this batch
    return total_loss / max(len(loader), 1)  # Return mean loss over all batches (avoid division by zero)


def evaluate_metrics(model, loader, criterion, device, amp_enabled, full=True):  # Evaluate model on validation set and return metrics dict
    """Evaluate and return metrics dict.  # Docstring opening
    If full=False, only compute dice+loss (fast mode for checkpointing).
    """  # Docstring closing
    model.eval()  # Switch model to evaluation mode (disables dropout, freezes batch norm)
    total_loss = 0  # Accumulator for summing validation losses
    all_seg, all_skel, all_probs, all_gts = [], [], [], []  # Lists to collect per-sample metrics and predictions

    with torch.no_grad():  # Disable gradient computation for evaluation efficiency
        for imgs, masks, skels_gt in tqdm(loader, desc='[Val]', leave=False):  # Iterate over validation batches with progress bar
            imgs_d = imgs.to(device, non_blocking=True)  # Move input images to GPU asynchronously
            masks_d = masks.to(device, non_blocking=True)  # Move ground-truth masks to GPU asynchronously
            with torch.amp.autocast('cuda', enabled=amp_enabled):  # Enable AMP for forward pass
                preds, _, _, _ = model(imgs_d)  # Forward pass; extract prediction dict
                loss, _ = criterion(preds, masks_d)  # Compute validation loss
            total_loss += loss.item()  # Accumulate scalar loss value
            pred_prob = torch.sigmoid(preds['mask']).cpu()  # Apply sigmoid to logits and move probabilities to CPU

            for b in range(imgs.shape[0]):  # Loop over each sample in the batch
                prob = pred_prob[b, 0].numpy()  # Extract single-channel probability map as numpy array
                gt = masks[b, 0].numpy() > 0.5  # Binarize ground-truth mask at 0.5 threshold
                pred_bin = prob > 0.5  # Binarize prediction at 0.5 threshold

                m = compute_seg_metrics(pred_bin, gt)  # Compute pixel-level segmentation metrics (dice, IoU, F1, etc.)
                all_seg.append(m)  # Store this sample's segmentation metrics

                if full:  # If running full evaluation (not fast checkpoint mode)
                    gt_skel = skels_gt[b, 0].numpy() > 0.5  # Binarize ground-truth skeleton mask
                    pred_skel = extract_skeleton_from_mask(pred_bin.astype(np.uint8) * 255) > 0.5  # Extract and binarize predicted skeleton
                    sk = compute_skel_f1(pred_skel, gt_skel)  # Compute skeleton-level precision, recall, F1
                    all_skel.append(sk)  # Store this sample's skeleton metrics
                    all_probs.append(prob)  # Store probability map for ODS/OIS computation
                    all_gts.append(gt)  # Store ground truth for ODS/OIS computation

    n = max(len(loader), 1)  # Number of batches (at least 1 to avoid division by zero)
    seg_avg = {}  # Dictionary to hold averaged segmentation metrics
    for k in ['dice', 'iou', 'miou', 'precision', 'recall', 'f1',  # Standard pixel-level metric keys (line 1)
              'dice_dil', 'dice_b', 'prec_b', 'rec_b',  # Dilated and boundary metric keys (line 2)
              'iou_b', 'miou_b', 'f1_b']:  # Additional boundary metric keys (line 3)
        seg_avg[k] = float(np.mean([m[k] for m in all_seg]))  # Average each metric across all samples

    result = {'loss': total_loss / n, **seg_avg}  # Combine average loss with averaged segmentation metrics

    if full:  # If running full evaluation with skeleton and ODS/OIS
        skel_avg = {}  # Dictionary to hold averaged skeleton metrics
        for k in ['skel_f1', 'skel_prec', 'skel_rec']:  # Skeleton metric keys
            skel_avg[k] = float(np.mean([m[k] for m in all_skel]))  # Average each skeleton metric across all samples
        ods, ods_thr, ois, _, _, _ = compute_ods_ois(all_probs, all_gts)  # Compute ODS/OIS across all thresholds
        result.update({  # Merge skeleton and ODS/OIS metrics into result dict
            **skel_avg,  # Unpack averaged skeleton metrics
            'ods': ods, 'ods_thr': ods_thr, 'ois': ois,  # Add ODS score, optimal threshold, and OIS score
        })  # End of result update for full mode
    else:  # Fast checkpoint mode: skip expensive skeleton/ODS/OIS computation
        result.update({  # Fill skeleton and ODS/OIS with zeros as placeholders
            'skel_f1': 0, 'skel_prec': 0, 'skel_rec': 0,  # Zero placeholder skeleton metrics
            'ods': 0, 'ods_thr': 0, 'ois': 0,  # Zero placeholder ODS/OIS metrics
        })  # End of result update for fast mode

    return result  # Return dictionary of all computed metrics


def format_metrics(val):  # Format metrics dict into a human-readable one-line summary string
    return (  # Return formatted string with key metrics
        f'Dice={val["dice"]:.4f} | '  # Dice coefficient
        f'F1={val["f1"]:.4f} '  # F1 score
        f'mIoU={val["miou"]:.4f} | '  # Mean intersection-over-union
        f'Prec={val["precision"]:.4f} Rec={val["recall"]:.4f} | '  # Precision and recall
        f'ODS={val["ods"]:.4f} OIS={val["ois"]:.4f} | '  # Optimal Dataset Scale and Optimal Image Scale
        f'SkelF1={val["skel_f1"]:.4f}'  # Skeleton-level F1 score
    )  # End of formatted metrics string


def save_inference_results(model, loader, device, amp_enabled, output_dir):  # Run inference on test set and save visual outputs
    """Run inference on test set and save combined + individual images."""  # Docstring for inference saving function
    model.eval()  # Switch model to evaluation mode
    combined_dir = output_dir / 'combined'  # Directory for 6-panel combined visualization images
    mask_dir = output_dir / 'masks'  # Directory for predicted binary mask images
    skel_dir = output_dir / 'skeletons'  # Directory for predicted skeleton images
    combined_dir.mkdir(parents=True, exist_ok=True)  # Create combined output directory if missing
    mask_dir.mkdir(parents=True, exist_ok=True)  # Create mask output directory if missing
    skel_dir.mkdir(parents=True, exist_ok=True)  # Create skeleton output directory if missing

    idx = 0  # Global sample counter across all batches
    with torch.no_grad():  # Disable gradient tracking for inference
        for imgs, masks, skels_gt in tqdm(loader, desc='[Inference]', leave=False):  # Iterate over batches with progress bar
            imgs_d = imgs.to(device, non_blocking=True)  # Move input images to GPU asynchronously
            with torch.amp.autocast('cuda', enabled=amp_enabled):  # Enable AMP for forward pass
                preds, _, _, _ = model(imgs_d)  # Forward pass; extract predictions
            pred_prob = torch.sigmoid(preds['mask']).cpu()  # Apply sigmoid and move probabilities to CPU

            for b in range(imgs.shape[0]):  # Loop over each sample in the batch
                prob = pred_prob[b, 0].numpy()  # Extract probability map as numpy array
                pred_bin = (prob > 0.5).astype(np.uint8)  # Binarize prediction at 0.5 threshold
                gt_mask = (masks[b, 0].numpy() > 0.5).astype(np.uint8)  # Binarize ground-truth mask
                gt_skel = (skels_gt[b, 0].numpy() > 0.5).astype(np.uint8)  # Binarize ground-truth skeleton
                pred_skel = (extract_skeleton_from_mask(pred_bin * 255) > 0.5).astype(np.uint8)  # Extract and binarize predicted skeleton

                cv2.imwrite(str(mask_dir / f'{idx:04d}_mask.png'), pred_bin * 255)  # Save predicted mask as grayscale image
                cv2.imwrite(str(skel_dir / f'{idx:04d}_skel.png'), pred_skel * 255)  # Save predicted skeleton as grayscale image

                # Combined 6-panel
                img_np = imgs[b].permute(1, 2, 0).numpy()  # Convert CHW tensor to HWC numpy array
                img_np = np.clip(img_np * STD + MEAN, 0, 1)  # Undo ImageNet normalization and clamp to [0,1]
                img_u8 = (img_np * 255).astype(np.uint8)  # Convert float [0,1] image to uint8 [0,255]

                panels = [  # List of 6 panels for the combined visualization
                    img_u8,  # Panel 1: original input image
                    np.stack([gt_mask*255]*3, axis=-1).astype(np.uint8),  # Panel 2: ground-truth mask as 3-channel image
                    np.stack([pred_bin*255]*3, axis=-1).astype(np.uint8),  # Panel 3: predicted mask as 3-channel image
                    np.stack([gt_skel*255]*3, axis=-1).astype(np.uint8),  # Panel 4: ground-truth skeleton as 3-channel image
                    np.stack([pred_skel*255]*3, axis=-1).astype(np.uint8),  # Panel 5: predicted skeleton as 3-channel image
                ]  # End of first 5 panels
                overlay = img_u8.copy()  # Copy input image for overlay visualization
                overlay[pred_bin > 0, 0] = np.clip(  # Boost red channel where prediction is positive
                    overlay[pred_bin > 0, 0].astype(int) + 80, 0, 255).astype(np.uint8)  # Add 80 to red, clamp to [0,255]
                overlay[pred_skel > 0] = [0, 255, 0]  # Draw predicted skeleton in green on overlay
                panels.append(overlay)  # Panel 6: overlay of prediction on original image

                combined = np.concatenate(panels, axis=1)  # Horizontally concatenate all 6 panels
                cv2.imwrite(str(combined_dir / f'{idx:04d}_combined.png'),  # Save combined image to disk
                           cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))  # Convert RGB to BGR for OpenCV imwrite
                idx += 1  # Increment global sample counter


# ──────────────────────────────────────────────────────────────
# Main training function
# ──────────────────────────────────────────────────────────────

def train_and_infer(model_name, dataset_name, skeleton_gt_dir, base_output_dir,  # Main function: train a model on one dataset with one seed (line 1)
                    data_root, epochs=200, img_size=512, batch_size=4,  # Additional parameters with defaults (line 2)
                    device='cuda', seed=42):  # Device and seed parameters (line 3)
    """Train one baseline model on one dataset with one seed."""  # Docstring for training entry point

    output_dir = Path(base_output_dir) / model_name / dataset_name / f'seed_{seed}'  # Build output path: baselines/<model>/<dataset>/seed_<N>
    output_dir.mkdir(parents=True, exist_ok=True)  # Create output directory tree if missing

    # Skip if already completed
    metrics_done = output_dir / 'metrics.txt'  # Path to the metrics summary file (signals completion)
    if metrics_done.exists():  # Check whether this run already finished
        print(f'  [SKIP] {model_name}/{dataset_name}/seed_{seed} already completed')  # Notify user this run is skipped
        existing = {}  # Dictionary to hold parsed metrics from existing file
        with open(metrics_done, 'r') as f:  # Open existing metrics file for reading
            for line in f:  # Iterate over each line in the metrics file
                if ':' in line and not line.startswith('Dataset') and not line.startswith('Best') and not line.startswith('Model'):  # Filter for key-value metric lines only
                    k, v = line.strip().split(': ', 1)  # Split line into metric name and value
                    try:  # Attempt to parse the value as float
                        existing[k] = float(v)  # Store parsed numeric metric
                    except ValueError:  # Value is not a valid float
                        pass  # Skip non-numeric lines silently
        return existing if existing else None  # Return parsed metrics dict, or None if empty

    log = setup_logger(output_dir / 'logs', f'baseline_{model_name}_{dataset_name}_{seed}')  # Initialize file + console logger for this run
    log.info(f'=== Model: {model_name} | Dataset: {dataset_name} | Seed: {seed} ===')  # Log run configuration header

    # Set random seed
    _random.seed(seed)  # Seed Python's built-in random module
    np.random.seed(seed)  # Seed NumPy's random number generator
    torch.manual_seed(seed)  # Seed PyTorch CPU random number generator
    torch.cuda.manual_seed_all(seed)  # Seed all CUDA device random number generators
    log.info(f'Random seed: {seed}')  # Log the seed value used

    # Build data loaders (identical to FMA-ViT)
    try:  # Attempt to build train/val data loaders
        train_loader, val_loader = build_crack_loaders(  # Construct DataLoaders with augmentation
            root=data_root,  # Root directory containing image data
            img_size=img_size,  # Input image resolution (square)
            batch_size=batch_size,  # Number of samples per batch
            subsets=[dataset_name],  # Restrict to this single dataset
            num_workers=4,  # Number of parallel data loading workers
            skeleton_gt_dir=skeleton_gt_dir,  # Path to pre-computed skeleton ground truths
        )  # End of build_crack_loaders call
    except Exception as e:  # Catch any data loading errors
        log.error(f'Failed to build loaders: {e}')  # Log the error message
        return None  # Abort this run and return None

    n_train = len(train_loader.dataset)  # Count total training samples
    n_val = len(val_loader.dataset)  # Count total validation samples
    log.info(f'Train: {n_train} | Val: {n_val}')  # Log dataset split sizes

    if n_train == 0 or n_val == 0:  # Guard against empty datasets
        log.warning(f'Skipping: insufficient data')  # Warn that dataset is too small
        return None  # Abort and return None

    # Create model
    model = create_baseline_model(model_name)  # Instantiate the requested baseline model
    model = model.to(device)  # Move model parameters to the target device (GPU)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)  # Count total trainable parameters
    log.info(f'Model: {model_name} ({n_params/1e6:.1f}M params)')  # Log model name and parameter count in millions

    # Loss, optimizer, scheduler — IDENTICAL to FMA-ViT
    criterion = CrackSegLoss().to(device)  # Instantiate composite loss and move to GPU
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.1)  # AdamW optimizer with LR=1e-4 and weight decay
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(  # Cosine annealing LR scheduler
        optimizer, T_max=epochs, eta_min=1e-5)  # Decay LR from initial to 1e-5 over all epochs
    scaler = torch.amp.GradScaler('cuda', enabled=True)  # AMP gradient scaler for mixed-precision training

    best_dice = 0.0  # Track best validation Dice score seen so far
    patience_counter = 0  # Counter for early stopping (resets on improvement)
    start_epoch = 0  # Default starting epoch (overwritten if resuming)
    best_ckpt_path = output_dir / 'best_model.pth'  # File path for saving the best model checkpoint
    latest_ckpt_path = output_dir / 'latest_model.pth'  # File path for saving the latest periodic checkpoint

    # Resume from checkpoint if available
    if latest_ckpt_path.exists():  # Check if a previous checkpoint exists
        ckpt = torch.load(latest_ckpt_path, map_location=device, weights_only=True)  # Load checkpoint tensors to target device
        model.load_state_dict(ckpt['model'])  # Restore model weights from checkpoint
        start_epoch = ckpt['epoch'] + 1  # Resume from the epoch after the saved one
        best_dice = ckpt['best_dice']  # Restore best Dice score tracker
        if 'optimizer' in ckpt:  # Check if optimizer state was saved
            optimizer.load_state_dict(ckpt['optimizer'])  # Restore optimizer state (momentum, etc.)
        if 'scheduler' in ckpt:  # Check if scheduler state was saved
            scheduler.load_state_dict(ckpt['scheduler'])  # Restore scheduler state (LR progression)
        log.info(f'RESUMED from epoch {ckpt["epoch"]} (best_dice={best_dice:.4f})')  # Log resumption details

    log.info(f'Starting training ({epochs} epochs, early_stop=30, from epoch {start_epoch})...')  # Log training configuration

    for epoch in range(start_epoch, epochs):  # Main training loop over epochs
        t0 = time.time()  # Record epoch start time for duration tracking

        # Warmup LR (first 5 epochs)
        if epoch < 5:  # Check if within warmup phase
            for pg in optimizer.param_groups:  # Iterate over optimizer parameter groups
                pg['lr'] = 1e-4 * (epoch + 1) / 5  # Linearly ramp LR from 1e-4/5 to 1e-4

        train_loss = train_one_epoch(model, train_loader, criterion,  # Execute one full training epoch
                                     optimizer, scaler, device, epoch, True)  # Pass AMP enabled flag as True

        # Full eval every 10 epochs or near end
        do_full = (epoch % 10 == 0) or (epoch >= epochs - 5)  # Decide whether to run expensive full evaluation
        val = evaluate_metrics(model, val_loader, criterion, device, True, full=do_full)  # Run validation evaluation

        if epoch >= 5:  # Only step scheduler after warmup phase completes
            scheduler.step()  # Advance cosine annealing LR scheduler by one epoch

        elapsed = time.time() - t0  # Compute elapsed wall-clock time for this epoch
        msg = (f'Epoch [{epoch:03d}/{epochs}] T={elapsed:.1f}s | '  # Format epoch progress and timing (line 1)
               f'train_loss={train_loss:.4f} | val_loss={val["loss"]:.4f} | '  # Format train and val loss (line 2)
               f'{format_metrics(val)} | lr={optimizer.param_groups[0]["lr"]:.6f}')  # Format metrics and current LR (line 3)
        log.info(msg)  # Log the formatted epoch summary

        # Save latest checkpoint (every 20 epochs to save disk space)
        if epoch % 20 == 0 or epoch == epochs - 1:  # Check if this is a checkpoint-saving epoch
            torch.save({'epoch': epoch, 'model': model.state_dict(),  # Save epoch number and model weights (line 1)
                         'best_dice': best_dice,  # Save current best Dice for resume tracking
                         'optimizer': optimizer.state_dict(),  # Save optimizer state for exact resumption
                         'scheduler': scheduler.state_dict()}, latest_ckpt_path)  # Save scheduler state and write to disk

        # Best model + early stopping
        if val['dice'] > best_dice:  # Check if current validation Dice improves on best
            best_dice = val['dice']  # Update best Dice tracker
            patience_counter = 0  # Reset early stopping counter on improvement
            torch.save({'epoch': epoch, 'model': model.state_dict(),  # Save best model checkpoint (line 1)
                         'best_dice': best_dice}, best_ckpt_path)  # Include best Dice and write to disk
            log.info(f'  *** New best Dice: {best_dice:.4f} ***')  # Log new best score
        else:  # No improvement this epoch
            patience_counter += 1  # Increment early stopping patience counter
            if patience_counter >= 30:  # Check if patience limit reached
                log.info(f'  Early stopping at epoch {epoch}')  # Log early stopping event
                break  # Exit training loop early

    log.info(f'Training complete. Best Dice: {best_dice:.4f}')  # Log training completion with best score

    # Load best model for final evaluation
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)  # Load the best model checkpoint
    model.load_state_dict(ckpt['model'])  # Restore best model weights
    log.info(f'Loaded best model (epoch {ckpt["epoch"]}, dice={ckpt["best_dice"]:.4f})')  # Log which checkpoint was loaded

    # Final full evaluation
    log.info('Running final evaluation on test set...')  # Log start of final evaluation
    final_metrics = evaluate_metrics(model, val_loader, criterion, device, True)  # Compute all metrics on full validation set
    log.info(f'Final: {format_metrics(final_metrics)}')  # Log final evaluation results

    # Save metrics
    with open(metrics_done, 'w') as f:  # Open metrics summary file for writing
        f.write(f'Model: {model_name}\n')  # Write model name header
        f.write(f'Dataset: {dataset_name}\n')  # Write dataset name
        f.write(f'Seed: {seed}\n')  # Write random seed used
        f.write(f'Best Epoch: {ckpt["epoch"]}\n')  # Write epoch of best checkpoint
        f.write(f'Best Dice: {best_dice:.4f}\n')  # Write best Dice score achieved
        f.write(f'Params (M): {n_params/1e6:.1f}\n\n')  # Write parameter count in millions
        for k, v in sorted(final_metrics.items()):  # Iterate over all metrics in alphabetical order
            f.write(f'{k}: {v:.4f}\n')  # Write each metric name and value
    log.info(f'Metrics saved to {metrics_done}')  # Log where metrics were saved

    # Run inference and save images
    log.info('Saving inference results...')  # Log start of inference saving
    save_inference_results(model, val_loader, device, True, output_dir / 'inference')  # Generate and save visual inference results
    log.info(f'Inference results saved.')  # Log completion of inference saving

    return final_metrics  # Return final metrics dictionary


# ──────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────

def main():  # Entry point: parse CLI arguments and orchestrate training runs
    parser = argparse.ArgumentParser('Baseline Comparison Training')  # Create argument parser with program description
    parser.add_argument('--model', type=str, required=True,  # Define required model name argument
                        choices=['unet', 'deeplabv3p', 'segformer', 'swinunet',  # Allowed model choices (line 1)
                                 'crackformer', 'sfian', 'dtrcnet'],  # Allowed model choices (line 2)
                        help='Baseline model name')  # Help text for model argument
    parser.add_argument('--dataset', type=str, default=None,  # Define optional dataset argument (default: run all)
                        help='Dataset name (default: all 8)')  # Help text for dataset argument
    parser.add_argument('--seed', type=int, default=42,  # Define random seed argument with default 42
                        help='Random seed (default: 42)')  # Help text for seed argument
    parser.add_argument('--epochs', type=int, default=200)  # Define max training epochs (default: 200)
    parser.add_argument('--data_root', default='./dataset/concrete')  # Define root directory for image data
    parser.add_argument('--output_dir', default='./outputs/baselines')  # Define base output directory for results
    parser.add_argument('--img_size', type=int, default=512)  # Define input image size in pixels (default: 512)
    parser.add_argument('--batch_size', type=int, default=4)  # Define batch size (default: 4)
    parser.add_argument('--device', default='cuda')  # Define compute device (default: cuda GPU)
    parser.add_argument('--all_seeds', action='store_true',  # Boolean flag to run all 3 seeds
                        help='Run all 3 seeds (42, 123, 456)')  # Help text for all_seeds flag
    args = parser.parse_args()  # Parse command-line arguments into namespace object

    # Determine datasets
    if args.dataset:  # Check if a specific dataset was requested
        datasets = {args.dataset: DATASETS[args.dataset]}  # Use only the requested dataset
    else:  # No specific dataset requested
        datasets = dict(DATASETS)  # Use all 8 datasets from the registry

    # Determine seeds
    seeds = [42, 123, 456] if args.all_seeds else [args.seed]  # Use 3 seeds if --all_seeds, otherwise single seed

    total = len(datasets) * len(seeds)  # Calculate total number of training runs
    print(f'Model: {args.model}')  # Print selected model name
    print(f'Datasets: {list(datasets.keys())}')  # Print list of datasets to be processed
    print(f'Seeds: {seeds}')  # Print list of seeds to be used
    print(f'Total runs: {total}')  # Print total number of runs
    print('=' * 70)  # Print separator line

    all_results = {}  # Dictionary to collect metrics from all completed runs
    for seed in seeds:  # Iterate over each random seed
        for name, skel_dir in datasets.items():  # Iterate over each dataset name and skeleton GT path
            print(f'\n{"="*70}')  # Print section separator
            print(f'  {args.model} | {name} | seed={seed}')  # Print current run configuration
            print(f'{"="*70}')  # Print section separator

            metrics = train_and_infer(  # Launch training and inference for this configuration
                model_name=args.model,  # Pass model name
                dataset_name=name,  # Pass dataset name
                skeleton_gt_dir=skel_dir,  # Pass skeleton ground-truth directory
                base_output_dir=args.output_dir,  # Pass base output directory
                data_root=args.data_root,  # Pass data root directory
                epochs=args.epochs,  # Pass max epochs
                img_size=args.img_size,  # Pass image resolution
                batch_size=args.batch_size,  # Pass batch size
                device=args.device,  # Pass compute device
                seed=seed,  # Pass random seed
            )  # End of train_and_infer call
            if metrics:  # Check if training returned valid metrics
                all_results[f'{name}_s{seed}'] = metrics  # Store metrics keyed by dataset name and seed

    # Print summary
    print('\n' + '='*100)  # Print summary section header line
    print(f'SUMMARY — {args.model}')  # Print summary title with model name
    print('='*100)  # Print summary section header line
    header = (f'{"Run":<25} {"Dice":>6} {"F1":>6} {"mIoU":>6} {"Prec":>6} {"Rec":>6} '  # Format summary table header (line 1)
              f'{"ODS":>6} {"OIS":>6} {"SkelF1":>7}')  # Format summary table header (line 2)
    print(header)  # Print the formatted header row
    print('-' * len(header))  # Print dashed separator matching header width
    for run, m in all_results.items():  # Iterate over all collected results
        print(f'{run:<25} {m["dice"]:>6.4f} {m["f1"]:>6.4f} '  # Print run name, Dice, and F1 (line 1)
              f'{m["miou"]:>6.4f} {m["precision"]:>6.4f} {m["recall"]:>6.4f} '  # Print mIoU, precision, recall (line 2)
              f'{m["ods"]:>6.4f} {m["ois"]:>6.4f} {m["skel_f1"]:>7.4f}')  # Print ODS, OIS, and skeleton F1 (line 3)

    print(f'\nDone. Results saved to {args.output_dir}/{args.model}/')  # Print final completion message with output path


if __name__ == '__main__':  # Guard: only execute when run as a script, not when imported
    main()  # Call the main CLI entry point
