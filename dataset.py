"""
Dataset Loader for Crack Segmentation Benchmarks

Paper reference:
  - Section "Datasets" (Methods)
  - Table S3: Dataset statistics (8 concrete crack benchmarks)
  - Section "Data augmentation": Random flip, rotation, color jitter, elastic transform

Supported datasets (Table S3):
  - CFD (118 images), CRACK500 (3368), cracktree200 (206), crack (520)
  - DeepCrack (537), Eugen (95), Rissbilder (2506), Volker (430)

Cross-domain datasets (Table 2):
  - Metal: Magnetic Tile (57), KolektorSDD2 (712)
  - Asphalt: EdmCrack600 (600), GAPs384 (509)

Data format: flat folder with train/test splits, images + binary masks.
Optional skeleton ground truth for SkelF1 evaluation.
"""

import os  # OS-level path and file utilities
import random  # Random number generation for splits and augmentation
from pathlib import Path  # Object-oriented filesystem path handling
from typing import Optional  # Type hint for optional parameters

import cv2  # OpenCV for image processing (resize, blur, distance transform)
import numpy as np  # NumPy for array operations on images and masks
import torch  # PyTorch core tensor library
from PIL import Image  # Pillow for loading and manipulating images
from torch.utils.data import Dataset, DataLoader  # Base dataset class and batch data loader
from torchvision import transforms  # Image-to-tensor and normalisation transforms


# ──────────────────────────────────────────────────────────────
# Helper: compute normalised distance field from binary mask
# ──────────────────────────────────────────────────────────────

def mask_to_dist_field(mask_np: np.ndarray) -> np.ndarray:  # Compute normalised distance field from a binary mask
    """
    mask_np: (H, W) uint8, values 0 or 255.
    Returns: (H, W) float32 in [0, 1]
             High values = pixels far from cracks (background stress).
             We INVERT so that high values = near the crack skeleton
             (= virtual stress concentration zone).
    """
    binary = (mask_np > 127).astype(np.uint8)  # Threshold mask to binary (0 or 1)
    dist = cv2.distanceTransform(1 - binary, cv2.DIST_L2, 5)  # Euclidean distance from each bg pixel to nearest crack
    if dist.max() > 0:  # Guard against division by zero if no background exists
        dist = dist / dist.max()  # Normalise distance values to [0, 1]
    crack_field = 1.0 - dist  # Invert so crack center=1.0, far background=0.0
    return crack_field.astype(np.float32)  # Return as float32 array


def image_mask_to_crack_field(img_gray: np.ndarray,  # Build crack intensity field from grayscale image + mask
                              mask_np: np.ndarray) -> np.ndarray:
    """
    Construct the crack intensity field from original image + mask.

    Physical motivation: a crack is a 3D valley in concrete. The deepest
    point (center) reflects the LEAST light and appears DARKEST in the
    image. Therefore the TRUE crack skeleton is the locus of intensity
    MINIMA across the crack width, NOT the geometric center.

    Within crack region:
      - field = smoothed grayscale intensity, normalised to [0, 1]
      - Crack edge (shallow): brighter -> higher value
      - Crack center/skeleton (deep): darker -> LOWER value
    Outside crack region:
      - field = 1.0 (bright background level, irrelevant for loss)

    The skeleton is extracted as the LOCAL MINIMA of this field
    within the crack region.

    Args:
        img_gray: (H, W) uint8, grayscale image.
        mask_np:  (H, W) uint8, binary mask (0 or 255).
    Returns:
        field: (H, W) float32, normalised to [0, 1].
    """
    binary = (mask_np > 127).astype(np.uint8)  # Threshold mask to binary (0 or 1)

    if binary.sum() == 0:  # If no crack pixels exist in the mask
        return np.ones_like(mask_np, dtype=np.float32)  # Return all-ones field (uniform background)

    gray_smooth = cv2.GaussianBlur(img_gray.astype(np.float32),  # Apply 5x5 Gaussian blur to reduce noise
                                    (5, 5), sigmaX=1.0)

    field = gray_smooth / 255.0  # Scale pixel intensities from [0,255] to [0,1]

    field[binary == 0] = 1.0  # Force non-crack pixels to maximum (background level)

    return field.astype(np.float32)  # Return the intensity field as float32


# ──────────────────────────────────────────────────────────────
# Helper: scan a flat folder for (image, mask) pairs
# ──────────────────────────────────────────────────────────────

def _scan_flat_folder(folder: Path) -> list[dict]:  # Find all (image, mask) pairs in a flat directory
    """
    Scan a flat folder where images and masks are co-located.
    Mask files end with '_mask.png'. The corresponding image is
    the same stem without '_mask', with extension .jpg or .png.
    """
    samples = []  # Accumulator for discovered sample dicts
    mask_files = sorted(folder.glob('*_mask.png'))  # Find all mask files ending with _mask.png

    for mask_path in mask_files:  # Iterate over each mask file found
        mask_stem = mask_path.stem  # Get filename without extension, e.g. 'crack_002_mask'
        img_stem = mask_stem.rsplit('_mask', 1)[0]  # Strip trailing '_mask' to get image stem, e.g. 'crack_002'

        img_path = None  # Will hold the matched image path
        for ext in ('.png', '.jpg', '.jpeg', '.bmp'):  # Check each common image extension
            candidate = folder / f'{img_stem}{ext}'  # Build candidate image path
            if candidate.exists():  # If this image file exists on disk
                img_path = candidate  # Store the found image path
                break  # Stop searching further extensions

        if img_path is not None:  # Only add sample if a matching image was found
            samples.append({  # Append the image-mask pair as a dict
                'img':  str(img_path),  # Absolute path to the image file
                'mask': str(mask_path),  # Absolute path to the mask file
                'has_crack': True,  # All flat-folder samples are cracked
            })  # End of sample dict

    return samples  # Return the list of discovered sample dicts


def _scan_mvtec_folder(mvtec_root: Path) -> tuple[list[dict], list[dict]]:  # Scan MvTec-style folder for crack and good samples
    """
    Scan MvTec-style folder:
      test/thread/ + ground_truth/thread/ -> cracked samples
      train/good/                         -> defect-free samples
    Returns (crack_samples, good_samples).
    """
    crack_samples = []  # List to hold cracked sample dicts
    good_samples = []  # List to hold defect-free sample dicts

    crack_dir = mvtec_root / 'test' / 'thread'  # Path to cracked test images
    mask_dir = mvtec_root / 'ground_truth' / 'thread'  # Path to ground-truth masks for cracked images
    if crack_dir.exists():  # Only proceed if the crack test directory exists
        for img_path in sorted(crack_dir.glob('*')):  # Iterate over all files in the crack directory
            if img_path.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp'):  # Filter for image file extensions only
                stem = img_path.stem  # Get filename without extension
                mask_path = None  # Will hold the matched mask path
                for mask_name in [f'{stem}_mask.png', f'{stem}.png']:  # Try standard mask naming conventions
                    candidate = mask_dir / mask_name  # Build candidate mask path
                    if candidate.exists():  # If this mask file exists
                        mask_path = candidate  # Store the found mask path
                        break  # Stop searching further mask names
                if mask_path is not None:  # Only add sample if a mask was found
                    crack_samples.append({  # Append cracked sample as a dict
                        'img':  str(img_path),  # Absolute path to the cracked image
                        'mask': str(mask_path),  # Absolute path to the mask
                        'has_crack': True,  # Mark as cracked
                    })  # End of cracked sample dict

    good_dir = mvtec_root / 'train' / 'good'  # Path to defect-free training images
    if good_dir.exists():  # Only proceed if the good directory exists
        for img_path in sorted(good_dir.glob('*')):  # Iterate over all files in the good directory
            if img_path.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp'):  # Filter for image file extensions only
                good_samples.append({  # Append defect-free sample as a dict
                    'img':  str(img_path),  # Absolute path to the defect-free image
                    'mask': None,  # No mask for defect-free images
                    'has_crack': False,  # Mark as not cracked
                })  # End of good sample dict

    return crack_samples, good_samples  # Return both lists as a tuple


"""
CrackDataset class and loader factory (Section "Datasets", Table S3).

Handles loading, splitting (80/20 train/test), and augmentation for
all 8 concrete crack benchmarks. The train/test split uses a fixed
random seed (default 42) for reproducibility across experiments.

Data augmentation (Section "Data augmentation") includes:
  - Random horizontal and vertical flip
  - Random 90-degree rotation
  - Random scale crop (0.7x to 1.3x)
  - Brightness/contrast jitter (+-30%)
  - Gaussian noise and blur
  - Elastic deformation
"""
# ──────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────

FLAT_SUBSETS = ['crack', 'CRACK500', 'DeepCrack', 'CFD', 'cracktree200',  # List of sub-dataset names using flat layout
                'Eugen', 'Rissbilder', 'Volker']  # Remaining flat-layout sub-datasets


class CrackDataset(Dataset):  # Main dataset class inheriting from PyTorch Dataset
    """
    Supports two split modes:
      split='train' -> 80% of all crack samples + all good (MvTec) samples
      split='test'  -> 20% of all crack samples (held out)
      split='all'   -> everything

    Recommended for training: split='train' with augmentation=True.
    """

    def __init__(  # Constructor for CrackDataset
        self,
        root: str,  # Root directory containing all sub-dataset folders
        split: str = 'all',      # 'train' | 'test' | 'all'
        img_size: int = 224,  # Target image size (square) for resizing
        augmentation: bool = True,  # Whether to apply data augmentation
        test_ratio: float = 0.2,  # Fraction of crack samples held out for test
        seed: int = 42,  # Random seed for reproducible train/test split
        subsets: Optional[list[str]] = None,  # e.g. ['CFD'] or ['crack','DeepCrack']
        include_mvtec: bool = False,  # Whether to include MvTec anomaly-detection data
        skeleton_gt_dir: Optional[str] = None,  # e.g. './DeepCrack_skeleton_gt'
    ):
        super().__init__()  # Initialise the parent Dataset class
        self.root = Path(root)  # Convert root string to a Path object
        self.img_size = img_size  # Store the target image size
        self.augmentation = augmentation  # Store the augmentation flag
        self.skeleton_gt_dir = Path(skeleton_gt_dir) if skeleton_gt_dir else None  # Convert skeleton GT dir to Path or None

        use_subsets = subsets if subsets else FLAT_SUBSETS  # Use user-specified subsets or default to all flat subsets

        all_crack_samples: list[dict] = []  # Accumulator for all crack samples across subsets
        for subset_name in use_subsets:  # Iterate over each sub-dataset name
            subset_dir = self.root / subset_name  # Build the path to this sub-dataset directory
            if subset_dir.exists() and subset_dir.is_dir():  # Only scan if the directory exists
                found = _scan_flat_folder(subset_dir)  # Scan the flat folder for image-mask pairs
                all_crack_samples.extend(found)  # Append discovered pairs to the master list
                print(f"    loaded {len(found)} pairs from '{subset_name}'")  # Log how many pairs were found

        good_samples: list[dict] = []  # Accumulator for defect-free samples
        mvtec_dir = self.root / 'MvTec'  # Path to the MvTec anomaly sub-dataset
        if include_mvtec and mvtec_dir.exists():  # Only load MvTec if requested and directory exists
            mvtec_crack, mvtec_good = _scan_mvtec_folder(mvtec_dir)  # Scan MvTec for crack and good samples
            all_crack_samples.extend(mvtec_crack)  # Add MvTec crack samples to the master list
            good_samples.extend(mvtec_good)  # Add MvTec good samples to the good list
            print(f"    loaded {len(mvtec_crack)} crack + {len(mvtec_good)} good from 'MvTec'")  # Log MvTec counts

        rng = random.Random(seed)  # Create a seeded random generator for reproducibility
        indices = list(range(len(all_crack_samples)))  # List of indices [0, 1, ..., N-1] for all crack samples
        rng.shuffle(indices)  # Shuffle indices randomly using the seeded generator
        n_test = int(len(all_crack_samples) * test_ratio)  # Calculate number of test samples from the ratio
        test_indices = set(indices[:n_test])  # First n_test shuffled indices become the test set
        train_indices = set(indices[n_test:])  # Remaining shuffled indices become the train set

        self.samples: list[dict] = []  # Final sample list to be populated based on the split

        if split == 'train':  # Train split: 80% crack samples + all good samples
            self.samples = [all_crack_samples[i] for i in sorted(train_indices)]  # Gather train crack samples in order
            self.samples.extend(good_samples)  # Append all good (defect-free) samples to training set
        elif split == 'test':  # Test split: 20% held-out crack samples only
            self.samples = [all_crack_samples[i] for i in sorted(test_indices)]  # Gather test crack samples in order
        elif split == 'all':  # All split: every sample combined
            self.samples = list(all_crack_samples)  # Start with all crack samples
            self.samples.extend(good_samples)  # Append all good samples
        else:  # Unknown split value provided
            raise ValueError(f"Unknown split: '{split}'. Use 'train', 'test', or 'all'.")  # Raise error for invalid split

        if len(self.samples) == 0:  # Safety check: no samples found at all
            raise ValueError(f"No samples found in {root} for split='{split}'")  # Raise error if dataset is empty

        print(f"  [CrackDataset] split='{split}': "  # Log dataset summary showing split name
              f"{len(self.samples)} total samples "  # Log total sample count
              f"({sum(1 for s in self.samples if s['has_crack'])} cracked, "  # Log number of cracked samples
              f"{sum(1 for s in self.samples if not s['has_crack'])} good)")  # Log number of defect-free samples

        self.to_tensor = transforms.ToTensor()  # Transform to convert PIL image to PyTorch tensor
        self.normalise = transforms.Normalize(  # ImageNet normalisation transform
            mean=[0.485, 0.456, 0.406],  # ImageNet channel means (R, G, B)
            std=[0.229, 0.224, 0.225],  # ImageNet channel standard deviations (R, G, B)
        )  # End of normalisation transform definition

    def __len__(self) -> int: return len(self.samples)  # Return the total number of samples in the dataset

    def __getitem__(self, idx: int):  # Fetch one sample by index
        sample = self.samples[idx]  # Retrieve the sample dict at the given index

        img = Image.open(sample['img']).convert('RGB')  # Load the image file and convert to RGB mode
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)  # Resize image to target square dimensions

        if sample['mask'] is not None:  # If a mask file is available for this sample
            mask_pil = Image.open(sample['mask']).convert('L')  # Load mask as grayscale (single channel)
            mask_pil = mask_pil.resize((self.img_size, self.img_size),  # Resize mask to match image dimensions
                                       Image.NEAREST)  # Use nearest-neighbor to preserve binary edges
            mask_np = np.array(mask_pil)  # Convert mask PIL image to NumPy array
        else:  # No mask file (defect-free / good image)
            mask_np = np.zeros((self.img_size, self.img_size), dtype=np.uint8)  # Create all-zero mask (no cracks)

        skel_np = np.zeros((self.img_size, self.img_size), dtype=np.uint8)  # Initialise skeleton GT as all-zero
        if self.skeleton_gt_dir is not None:  # If a skeleton ground-truth directory was provided
            img_stem = Path(sample['img']).stem  # Extract image filename stem, e.g. 'DeepCrack_11111'
            skel_path = self.skeleton_gt_dir / f'{img_stem}_skeleton.png'  # Build expected skeleton file path
            if skel_path.exists():  # If the skeleton GT file exists on disk
                skel_pil = Image.open(str(skel_path)).convert('L')  # Load skeleton image as grayscale
                skel_pil = skel_pil.resize((self.img_size, self.img_size),  # Resize skeleton to match image dimensions
                                           Image.NEAREST)  # Use nearest-neighbor for binary skeleton
                skel_np = np.array(skel_pil)  # Convert skeleton PIL image to NumPy array

        if self.augmentation:  # If augmentation is enabled (typically for training)
            img, mask_np, skel_np = self._augment(img, mask_np, skel_np)  # Apply random augmentations to image, mask, and skeleton

        img_t = self.normalise(self.to_tensor(img))  # Convert image to tensor and apply ImageNet normalisation -> (3, H, W)
        mask_t = torch.from_numpy(  # Convert mask NumPy array to PyTorch tensor
            (mask_np > 127).astype(np.float32)).unsqueeze(0)  # Binarise mask and add channel dim -> (1, H, W)
        skel_t = torch.from_numpy(  # Convert skeleton NumPy array to PyTorch tensor
            (skel_np > 127).astype(np.float32)).unsqueeze(0)  # Binarise skeleton and add channel dim -> (1, H, W)

        return img_t, mask_t, skel_t  # Return the image tensor, mask tensor, and skeleton tensor

    # ──────────────────────────────────────────────────────────────────
    # Enhanced Augmentation (Phase 4: geometric + photometric)
    # ──────────────────────────────────────────────────────────────────

    def _augment(self, img: Image.Image, mask_np: np.ndarray,  # Apply random augmentations to image, mask, and skeleton
                 skel_np: np.ndarray = None):
        """
        Phase 5 augmentation (applies same transforms to skeleton GT):
          - Random horizontal/vertical flip
          - Random 90° rotation
          - Random scale crop (0.7~1.3)
          - Random brightness/contrast jitter (±30%)
          - Random Gaussian noise
          - Random Gaussian blur
          - Random elastic deformation
        """
        S = self.img_size  # Shorthand for the target image size

        if random.random() > 0.5:  # 50% chance to apply horizontal flip
            img = img.transpose(Image.FLIP_LEFT_RIGHT)  # Flip the PIL image horizontally
            mask_np = np.fliplr(mask_np).copy()  # Flip the mask array left-right and copy to own memory
            if skel_np is not None: skel_np = np.fliplr(skel_np).copy()  # Also flip skeleton if available

        if random.random() > 0.5:  # 50% chance to apply vertical flip
            img = img.transpose(Image.FLIP_TOP_BOTTOM)  # Flip the PIL image vertically
            mask_np = np.flipud(mask_np).copy()  # Flip the mask array top-bottom and copy
            if skel_np is not None: skel_np = np.flipud(skel_np).copy()  # Also flip skeleton if available

        k = random.randint(0, 3)  # Choose a random number of 90-degree rotations (0 to 3)
        if k > 0:  # Only rotate if k > 0 (skip identity rotation)
            img = img.rotate(90 * k)  # Rotate the PIL image by k * 90 degrees
            mask_np = np.rot90(mask_np, k).copy()  # Rotate the mask array by k * 90 degrees
            if skel_np is not None: skel_np = np.rot90(skel_np, k).copy()  # Also rotate skeleton if available

        if random.random() > 0.3:  # 70% chance to apply random scale crop
            scale = random.uniform(0.7, 1.3)  # Random scale factor between 0.7x and 1.3x
            new_size = int(S * scale)  # Compute the new scaled dimension
            img_r = img.resize((new_size, new_size), Image.BILINEAR)  # Resize image to scaled dimensions
            mask_r = cv2.resize(mask_np, (new_size, new_size),  # Resize mask to scaled dimensions
                                interpolation=cv2.INTER_NEAREST)  # Use nearest-neighbor for binary mask
            skel_r = cv2.resize(skel_np, (new_size, new_size),  # Resize skeleton to scaled dimensions
                                interpolation=cv2.INTER_NEAREST) if skel_np is not None else None  # Skip if no skeleton
            if new_size > S:  # If scaled up: need to random-crop back to original size
                y0 = random.randint(0, new_size - S)  # Random vertical crop offset
                x0 = random.randint(0, new_size - S)  # Random horizontal crop offset
                img_r = img_r.crop((x0, y0, x0 + S, y0 + S))  # Crop the PIL image to SxS region
                mask_r = mask_r[y0:y0 + S, x0:x0 + S]  # Crop the mask array to SxS region
                if skel_r is not None: skel_r = skel_r[y0:y0 + S, x0:x0 + S]  # Crop skeleton if available
            elif new_size < S:  # If scaled down: need to pad back to original size
                pad_img = Image.new('RGB', (S, S), (128, 128, 128))  # Create grey SxS canvas for padding
                y0 = (S - new_size) // 2  # Vertical padding offset to center the image
                x0 = (S - new_size) // 2  # Horizontal padding offset to center the image
                pad_img.paste(img_r, (x0, y0))  # Paste the scaled image onto the padded canvas
                img_r = pad_img  # Replace image with the padded version
                pad_mask = np.zeros((S, S), dtype=np.uint8)  # Create zero-filled SxS mask for padding
                pad_mask[y0:y0 + new_size, x0:x0 + new_size] = mask_r  # Place scaled mask into the padded array
                mask_r = pad_mask  # Replace mask with the padded version
                if skel_r is not None:  # If skeleton exists, pad it too
                    pad_skel = np.zeros((S, S), dtype=np.uint8)  # Create zero-filled SxS skeleton for padding
                    pad_skel[y0:y0 + new_size, x0:x0 + new_size] = skel_r  # Place scaled skeleton into padded array
                    skel_r = pad_skel  # Replace skeleton with the padded version
            img = img_r  # Update image reference to the scale-cropped result
            mask_np = mask_r  # Update mask reference to the scale-cropped result
            if skel_r is not None: skel_np = skel_r  # Update skeleton reference if available

        if random.random() > 0.3:  # 70% chance to apply brightness/contrast jitter
            brightness_factor = 1.0 + random.uniform(-0.3, 0.3)  # Random brightness multiplier in [0.7, 1.3]
            contrast_factor = 1.0 + random.uniform(-0.3, 0.3)  # Random contrast multiplier in [0.7, 1.3]
            img_np = np.array(img).astype(np.float32)  # Convert PIL image to float32 NumPy array
            mean = img_np.mean()  # Compute the global mean pixel intensity
            img_np = (img_np - mean) * contrast_factor + mean  # Apply contrast adjustment around the mean
            img_np = img_np * brightness_factor  # Apply brightness scaling
            img_np = np.clip(img_np, 0, 255).astype(np.uint8)  # Clamp values to [0, 255] and convert to uint8
            img = Image.fromarray(img_np)  # Convert back to PIL Image

        if random.random() > 0.5:  # 50% chance to add Gaussian noise
            img_np = np.array(img).astype(np.float32)  # Convert PIL image to float32 NumPy array
            sigma = random.uniform(0, 15)  # Random noise standard deviation up to 15
            noise = np.random.normal(0, sigma, img_np.shape).astype(np.float32)  # Generate Gaussian noise array
            img_np = np.clip(img_np + noise, 0, 255).astype(np.uint8)  # Add noise, clamp, and convert to uint8
            img = Image.fromarray(img_np)  # Convert back to PIL Image

        if random.random() > 0.6:  # 40% chance to apply Gaussian blur
            img_np = np.array(img)  # Convert PIL image to NumPy array
            ksize = random.choice([3, 5])  # Randomly choose kernel size of 3 or 5
            sigma = random.uniform(0.5, 2.0)  # Random blur sigma between 0.5 and 2.0
            img_np = cv2.GaussianBlur(img_np, (ksize, ksize), sigma)  # Apply Gaussian blur with chosen parameters
            img = Image.fromarray(img_np)  # Convert back to PIL Image

        if random.random() > 0.6:  # 40% chance to apply elastic deformation
            img_np = np.array(img)  # Convert PIL image to NumPy array for warping
            alpha = random.uniform(15, 30)  # Random deformation intensity (displacement magnitude)
            sigma_e = random.uniform(3, 5)  # Random smoothness sigma for displacement fields
            dx = cv2.GaussianBlur(  # Generate smoothed random horizontal displacement field
                (np.random.rand(S, S) * 2 - 1).astype(np.float32),  # Random values in [-1, 1] as float32
                (0, 0), sigma_e) * alpha  # Smooth with Gaussian and scale by alpha
            dy = cv2.GaussianBlur(  # Generate smoothed random vertical displacement field
                (np.random.rand(S, S) * 2 - 1).astype(np.float32),  # Random values in [-1, 1] as float32
                (0, 0), sigma_e) * alpha  # Smooth with Gaussian and scale by alpha
            x_grid, y_grid = np.meshgrid(np.arange(S), np.arange(S))  # Create coordinate grids for remapping
            map_x = (x_grid + dx).astype(np.float32)  # Add horizontal displacement to x coordinates
            map_y = (y_grid + dy).astype(np.float32)  # Add vertical displacement to y coordinates
            img_np = cv2.remap(img_np, map_x, map_y,  # Warp image using the displacement maps
                               cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)  # Bilinear interpolation with reflection
            mask_np = cv2.remap(mask_np, map_x, map_y,  # Warp mask using the same displacement maps
                                cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)  # Nearest-neighbor to keep binary
            if skel_np is not None:  # If skeleton exists, warp it too
                skel_np = cv2.remap(skel_np, map_x, map_y,  # Warp skeleton using the same displacement maps
                                    cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)  # Nearest-neighbor for binary skeleton
            img = Image.fromarray(img_np)  # Convert warped image back to PIL Image

        return img, mask_np, skel_np  # Return the augmented image, mask, and skeleton


# ──────────────────────────────────────────────────────────────
# Convenience factory
# ──────────────────────────────────────────────────────────────

def build_crack_loaders(  # Factory function to build train and validation DataLoaders
    root: str,  # Root directory containing all sub-dataset folders
    img_size: int = 224,  # Target image size for resizing
    batch_size: int = 8,  # Number of samples per training batch
    num_workers: int = 4,  # Number of parallel data-loading worker processes
    subsets: Optional[list[str]] = None,  # Optional list of sub-dataset names to use
    include_mvtec: bool = False,  # Whether to include MvTec anomaly data
    skeleton_gt_dir: Optional[str] = None,  # Optional path to skeleton ground-truth directory
):
    """
    Returns train_loader, val_loader.
    Uses 80/20 split across selected crack sub-datasets.
    """
    train_ds = CrackDataset(root, split='train', img_size=img_size,  # Create training dataset with augmentation
                            augmentation=True, subsets=subsets,  # Enable augmentation and pass selected subsets
                            include_mvtec=include_mvtec,  # Pass MvTec inclusion flag
                            skeleton_gt_dir=skeleton_gt_dir)  # Pass skeleton GT directory
    val_ds = CrackDataset(root, split='test', img_size=img_size,  # Create validation dataset without augmentation
                          augmentation=False, subsets=subsets,  # Disable augmentation for evaluation
                          include_mvtec=include_mvtec,  # Pass MvTec inclusion flag
                          skeleton_gt_dir=skeleton_gt_dir)  # Pass skeleton GT directory

    train_loader = DataLoader(train_ds, batch_size=batch_size,  # Create training DataLoader with specified batch size
                              shuffle=True, num_workers=num_workers,  # Shuffle training data and use parallel workers
                              pin_memory=True, drop_last=True)  # Pin memory for GPU transfer, drop incomplete last batch
    val_loader = DataLoader(val_ds, batch_size=batch_size,  # Create validation DataLoader with specified batch size
                            shuffle=False, num_workers=num_workers,  # No shuffle for reproducible validation order
                            pin_memory=True)  # Pin memory for faster GPU transfer
    return train_loader, val_loader  # Return both DataLoaders as a tuple
