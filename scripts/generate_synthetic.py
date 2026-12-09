"""  # open module docstring
Synthetic Crack Image Generator

Paper reference:
  - Section "Synthetic validation data" (Methods)
  - Eq. 11: Williams series stress field for crack-tip displacement
  - Section "Physics fidelity validation": uses these images for PFI evaluation

Generates synthetic crack images governed by the Williams stress field:
  1. Physics center-line: 1-pixel-wide exact crack path from Mode-I/II fracture mechanics
  2. Simulated annotation: dilated thick mask mimicking human labeling variability
  3. Degraded variants: noise, blur, and contrast reduction for robustness testing

The gap between physics center-line and annotation center-line defines the
ground truth for PFI evaluation (Eq. 18-19).

v6: Wide cracks (2-4px) + heavy degradation + thick dilation.

v4 showed FMA-ViT has #1 median PFI under extreme degradation,
but low detection rate (54%) due to sub-pixel cracks.
v6 keeps the degradation level but uses wider cracks for >80% detection.

Key params:
  - Width: 2-4px (wide, easily detectable)
  - Noise: sigma=25-40 (heavy)
  - Contrast: 0.35-0.55 (low)
  - Blur: k=5-7 (strong)
  - Dilation: 6-12x (very thick annotations)
  - No occlusion

Usage:
  python generate_synthetic_v6.py --output_dir ../data_v6
"""  # close module docstring

import argparse  # import CLI argument parsing
import json  # import JSON serialization/deserialization
import sys  # import system-specific parameters and functions
from pathlib import Path  # import object-oriented filesystem paths

import cv2  # import OpenCV for image I/O and morphology
import numpy as np  # import NumPy for array and random operations

SCRIPT_DIR = Path(__file__).resolve().parent  # absolute path to the directory containing this script
sys.path.insert(0, str(SCRIPT_DIR))  # add scripts directory to sys.path for local imports

from synthetic_utils import (  # import crack generation utility functions
    generate_concrete_background,  # function to create realistic concrete texture
    generate_crack_path_mode1,  # generate Mode-I (opening) crack path
    generate_crack_path_mixed,  # generate mixed-mode crack path
    generate_crack_path_branching,  # generate branching crack paths
    compute_williams_width,  # compute crack width profile via Williams expansion
    render_centerline_mask,  # render single-pixel centerline mask
    render_physics_mask,  # render width-varying physics mask
    render_crack_on_image,  # render crack appearance onto background image
)  # end of synthetic_utils imports


def simulate_annotation_v6(physics_mask, rng, dilation_factor_range=(6, 12)):  # simulate thick human annotation from physics mask
    """Very thick symmetric dilation."""  # docstring
    factor = rng.uniform(*dilation_factor_range)  # sample random dilation factor from range
    kernel_size = max(3, int(factor * 3)) | 1  # compute odd kernel size (at least 3) from dilation factor
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,  # create elliptical structuring element
                                       (kernel_size, kernel_size))  # with computed kernel dimensions
    thick = cv2.dilate(physics_mask, kernel, iterations=1)  # dilate physics mask to simulate over-annotation

    if rng.random() > 0.3:  # 70% chance to apply additional morphological noise
        noise_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))  # small elliptical kernel for noise
        if rng.random() > 0.5:  # 50% chance to further dilate
            thick = cv2.dilate(thick, noise_k, iterations=1)  # expand annotation boundary slightly
        else:  # otherwise erode then dilate for smoothing
            thick = cv2.erode(thick, noise_k, iterations=1)  # erode annotation boundary
            thick = cv2.dilate(thick, noise_k, iterations=1)  # re-dilate to close small gaps

    if rng.random() > 0.5:  # 50% chance to add boundary perturbation noise
        noise = rng.randint(0, 2, thick.shape, dtype=np.uint8) * 255  # random binary noise mask
        perturb_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))  # kernel for boundary extraction
        boundary = cv2.dilate(thick, perturb_k) - cv2.erode(thick, perturb_k)  # extract boundary band via dilation minus erosion
        thick = np.where(boundary > 0,  # within boundary band, apply noise
                         np.where(noise > 0, thick, 0),  # randomly remove some boundary pixels
                         thick)  # keep interior pixels unchanged
    return thick  # return simulated annotation mask


def degrade_image_v6(image, rng):  # apply heavy image degradation to test model robustness
    """Heavy degradation (similar to v4) but images remain detectable due to wider cracks."""  # docstring
    img = image.astype(np.float32)  # convert image to float for processing

    # Contrast reduction
    contrast = rng.uniform(0.35, 0.55)  # sample contrast factor from low range
    mean_val = img.mean()  # compute global mean intensity
    img = mean_val + contrast * (img - mean_val)  # reduce contrast around global mean

    # Heavy Gaussian noise
    sigma = rng.uniform(25, 40)  # sample noise standard deviation from heavy range
    noise = rng.normal(0, sigma, img.shape)  # generate Gaussian noise array
    img = img + noise  # add noise to image

    # Strong Gaussian blur
    k = rng.choice([5, 7])  # randomly choose blur kernel size 5 or 7
    img = cv2.GaussianBlur(img, (k, k), 0)  # apply Gaussian blur with auto-computed sigma

    return np.clip(img, 0, 255).astype(np.uint8)  # clip to valid range and return as uint8


def generate_one_v6(idx, H, W, rng, crack_type=None):  # generate one v6 synthetic sample
    if crack_type is None:  # if crack type not specified, choose randomly
        r = rng.random()  # sample uniform random number
        if r < 0.4:  # 40% probability for Mode-I cracks
            crack_type = 'mode1'  # assign Mode-I type
        elif r < 0.8:  # 40% probability for mixed-mode cracks
            crack_type = 'mixed'  # assign mixed-mode type
        else:  # 20% probability for branching cracks
            crack_type = 'branch'  # assign branching type

    bg = generate_concrete_background(H, W, rng)  # generate synthetic concrete background texture

    if crack_type == 'mode1':  # generate crack path based on selected type
        paths = [generate_crack_path_mode1(H, W, rng)]  # single Mode-I crack path
    elif crack_type == 'mixed':  # mixed-mode crack
        paths = [generate_crack_path_mixed(H, W, rng)]  # single mixed-mode crack path
    else:  # branching crack
        paths = generate_crack_path_branching(H, W, rng)  # list of branching crack paths

    paths = [p for p in paths if len(p) >= 15]  # filter out paths shorter than 15 points
    if not paths:  # if all paths were too short
        paths = [generate_crack_path_mode1(H, W, rng)]  # fallback to a single Mode-I path

    KI = rng.uniform(0.5, 2.0)  # sample stress intensity factor
    E_prime = rng.uniform(0.8, 1.5)  # sample effective elastic modulus
    max_width = rng.uniform(2.0, 4.0)  # WIDE cracks for detectability

    paths_with_widths = []  # list to hold (path, widths) tuples
    for p in paths:  # compute width profile for each crack path
        w = compute_williams_width(p, KI, E_prime, max_width)  # physics-based width via Williams expansion
        paths_with_widths.append((p, w))  # store path and its width array

    centerline_mask = render_centerline_mask(paths_with_widths, H, W)  # render single-pixel centerline binary mask
    physics_mask = render_physics_mask(paths_with_widths, H, W)  # render physics-based crack width mask
    image_clean = render_crack_on_image(bg, paths_with_widths, rng)  # render crack appearance onto background

    # Heavy degradation
    image = degrade_image_v6(image_clean, rng)  # apply noise, blur, and contrast reduction

    # Very thick annotation
    annotation = simulate_annotation_v6(physics_mask, rng)  # simulate thick human annotation

    meta = {  # build metadata dictionary for this sample
        'idx': idx,  # sample index
        'crack_type': crack_type,  # type of crack generated
        'n_paths': len(paths),  # number of crack paths
        'KI': float(KI),  # stress intensity factor used
        'E_prime': float(E_prime),  # effective elastic modulus used
        'max_width_px': float(max_width),  # maximum crack width in pixels
    }  # end of metadata dict
    return image, centerline_mask, physics_mask, annotation, meta  # return all generated outputs


def main():  # main entry point for batch generation
    parser = argparse.ArgumentParser("Generate Synthetic v6")  # create argument parser with program name
    parser.add_argument("--n_images", type=int, default=500)  # number of synthetic images to generate
    parser.add_argument("--img_size", type=int, default=512)  # output image resolution (square)
    parser.add_argument("--seed", type=int, default=88888)  # random seed for reproducibility
    parser.add_argument("--output_dir", type=str,  # output directory path
                        default=str(SCRIPT_DIR.parent / "data_v6"))  # default to data_v6 under project root
    args = parser.parse_args()  # parse command-line arguments

    H = W = args.img_size  # set image height and width to the specified size
    rng = np.random.RandomState(args.seed)  # create seeded random number generator
    out = Path(args.output_dir)  # convert output directory to Path object

    flat_dir = out / "synth_data_flat" / "SynthCrack"  # directory for synthetic images and masks
    cl_dir = out / "physics_centerlines"  # directory for physics centerline masks
    ann_dir = out / "annotations"  # directory for annotation masks
    for d in [flat_dir, cl_dir, ann_dir]:  # iterate over output subdirectories
        d.mkdir(parents=True, exist_ok=True)  # create each directory (including parents) if it does not exist

    all_meta = []  # list to accumulate metadata for all generated samples
    print(f"Generating {args.n_images} v6 synthetic images ({H}x{W})...")  # log generation start

    for i in range(args.n_images):  # iterate over each image index
        image, centerline, physics_mask, annotation, meta = \
            generate_one_v6(i, H, W, rng)  # generate one synthetic sample with all outputs

        name = f"synth_{i:04d}"  # construct zero-padded sample name
        cv2.imwrite(str(flat_dir / f"SynthCrack_{i:04d}.png"), image)  # save degraded crack image
        cv2.imwrite(str(flat_dir / f"SynthCrack_{i:04d}_mask.png"), annotation)  # save annotation mask alongside image
        cv2.imwrite(str(cl_dir / f"{name}_centerline.png"), centerline)  # save physics centerline mask
        cv2.imwrite(str(ann_dir / f"{name}_mask.png"), annotation)  # save annotation mask in separate directory

        all_meta.append(meta)  # append sample metadata to list
        if (i + 1) % 50 == 0:  # log progress every 50 images
            print(f"  [{i+1}/{args.n_images}] generated")  # print progress counter

    with open(out / "metadata.json", "w") as f:  # open metadata JSON file for writing
        json.dump(all_meta, f, indent=2)  # serialize all sample metadata to JSON

    types = [m['crack_type'] for m in all_meta]  # extract crack types from all metadata entries
    widths = [m['max_width_px'] for m in all_meta]  # extract max widths from all metadata entries
    print(f"\nDone! {args.n_images} v6 images in {out}")  # log completion message
    print(f"  Mode I: {types.count('mode1')}, Mixed: {types.count('mixed')}, Branch: {types.count('branch')}")  # print crack type distribution
    print(f"  Width: {min(widths):.2f} - {max(widths):.2f} px")  # print width range across all samples


if __name__ == "__main__":  # guard for direct script execution
    main()  # run the main generation function
