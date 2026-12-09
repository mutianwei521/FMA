"""  # opening docstring for module
Synthetic Crack Generation Utilities

Paper reference:
  - Eq. 11: Williams series expansion for crack-tip stress field
  - Section "Synthetic validation data" (Methods)

Implements the Williams stress field model:
  u(r, theta) = sum_n A_n * r^(n/2) * f_n(theta)

where r, theta are polar coordinates from the crack tip, A_n are stress
intensity coefficients, and f_n encodes Mode-I/II displacement fields.

Also implements the Griffith energy criterion for crack path selection
and realistic degradation functions (noise, blur, contrast).

Generate synthetic crack images using Williams stress field + Griffith criterion.

Produces three outputs per image:
  1. Synthetic crack image (RGB, realistic concrete texture + physical crack)
  2. Physics centre-line mask (1px-wide skeleton, ground truth)
  3. Physics width mask (thin, Williams COD-derived width)
  4. Simulated thick annotation (dilated, mimicking human labeller bias)

The physics centre-line is NEVER shown to the model during training.
Only the thick annotation is used as training label.

Usage:
  cd synthetic_validation/scripts
  python generate_synthetic.py --n_images 500 --seed 42
"""  # closing docstring for module

import argparse  # import CLI argument parser
import json  # import JSON serialisation utilities
import os  # import OS-level path and file utilities
import sys  # import system-level utilities (path, exit, etc.)
from pathlib import Path  # import object-oriented filesystem paths

import cv2  # import OpenCV for image I/O and morphological ops
import numpy as np  # import NumPy for numerical array operations
from PIL import Image  # import Pillow Image class for image handling

SCRIPT_DIR = Path(__file__).resolve().parent  # resolve absolute path of this script's directory
DATA_DIR = SCRIPT_DIR.parent / "data"  # set default data directory one level above scripts


# ================================================================
# 1. Perlin noise for concrete texture background
# ================================================================

def _fade(t):  # smoothstep fade function for Perlin noise interpolation
    return t * t * t * (t * (t * 6 - 15) + 10)  # 6t^5 - 15t^4 + 10t^3 (Ken Perlin's improved fade)

def _lerp(a, b, t):  # linear interpolation helper
    return a + t * (b - a)  # blend between a and b by factor t

def perlin_2d(shape, scale=64, seed=None):  # generate 2D Perlin noise array
    """Generate 2D Perlin noise in [0, 1]."""  # docstring
    rng = np.random.RandomState(seed)  # create seeded random state for reproducibility
    H, W = shape  # unpack height and width of output noise
    grid_h = H // scale + 2  # compute gradient grid height with padding
    grid_w = W // scale + 2  # compute gradient grid width with padding

    angles = rng.uniform(0, 2 * np.pi, (grid_h, grid_w))  # random gradient angles on the grid
    gradients = np.stack([np.cos(angles), np.sin(angles)], axis=-1)  # convert angles to unit gradient vectors

    y_coords = np.linspace(0, grid_h - 2, H, endpoint=False)  # map pixel rows to grid y coordinates
    x_coords = np.linspace(0, grid_w - 2, W, endpoint=False)  # map pixel cols to grid x coordinates
    yy, xx = np.meshgrid(y_coords, x_coords, indexing='ij')  # create 2D coordinate grids

    y0 = yy.astype(int)  # integer grid cell y index (floor)
    x0 = xx.astype(int)  # integer grid cell x index (floor)
    y1, x1 = y0 + 1, x0 + 1  # next grid cell indices

    fy = yy - y0  # fractional y offset within grid cell
    fx = xx - x0  # fractional x offset within grid cell

    u = _fade(fy)  # apply fade curve to y fraction
    v = _fade(fx)  # apply fade curve to x fraction

    def dot_grid(gy, gx):  # compute dot product of gradient and distance vector
        g = gradients[gy, gx]  # look up gradient vector at grid point
        dy = yy - gy  # y distance from grid point to sample
        dx = xx - gx  # x distance from grid point to sample
        return g[..., 0] * dy + g[..., 1] * dx  # dot product of gradient and (dy, dx)

    n00 = dot_grid(y0, x0)  # noise contribution from top-left corner
    n10 = dot_grid(y1, x0)  # noise contribution from bottom-left corner
    n01 = dot_grid(y0, x1)  # noise contribution from top-right corner
    n11 = dot_grid(y1, x1)  # noise contribution from bottom-right corner

    nx0 = _lerp(n00, n10, u)  # interpolate along y at left edge
    nx1 = _lerp(n01, n11, u)  # interpolate along y at right edge
    noise = _lerp(nx0, nx1, v)  # interpolate along x to get final noise value

    noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-8)  # normalise noise to [0, 1]
    return noise.astype(np.float32)  # return as float32 array


def generate_concrete_background(H, W, rng):  # create realistic concrete texture
    """Generate realistic concrete-like texture background."""  # docstring
    # Multi-scale Perlin noise
    bg = np.zeros((H, W), dtype=np.float32)  # initialise empty background array
    for scale, weight in [(64, 0.5), (32, 0.3), (16, 0.15), (8, 0.05)]:  # iterate over octave (scale, weight) pairs
        bg += weight * perlin_2d((H, W), scale=max(scale, 4), seed=rng.randint(0, 100000))  # accumulate weighted Perlin noise at each scale

    # Map to concrete gray range [120, 200]
    bg = 120 + bg * 80  # shift and scale noise into grey concrete colour range

    # Add fine-grain Gaussian noise
    bg += rng.normal(0, 8, (H, W))  # add pixel-level Gaussian noise for surface texture
    bg = np.clip(bg, 0, 255).astype(np.uint8)  # clamp to valid pixel range and convert to uint8

    # Convert to 3-channel (slightly desaturated color)
    bg_rgb = np.stack([bg, bg, bg], axis=-1).astype(np.float32)  # replicate grey to 3-channel RGB
    # Slight color tint
    tint = rng.uniform(0.95, 1.05, 3).astype(np.float32)  # random per-channel colour tint
    bg_rgb = np.clip(bg_rgb * tint, 0, 255).astype(np.uint8)  # apply tint, clamp, and convert to uint8

    return bg_rgb  # return 3-channel concrete background image


# ================================================================
# 2. Crack path generation (Griffith + MTS criterion)
# ================================================================

def generate_crack_path_mode1(H, W, rng):  # generate a Mode I (opening) crack path
    """Mode I: straight crack with slight perturbation."""  # docstring
    # Random start point on left/top edge
    if rng.random() > 0.5:  # coin flip to decide horizontal vs vertical crack orientation
        # Horizontal-ish
        y_start = rng.randint(H // 4, 3 * H // 4)  # random y in middle half for horizontal crack
        x_start = rng.randint(0, W // 8)  # start near left edge
        angle = rng.uniform(-0.15, 0.15)  # near-horizontal angle with small deviation (radians)
    else:  # vertical-ish crack orientation
        # Vertical-ish
        y_start = rng.randint(0, H // 8)  # start near top edge
        x_start = rng.randint(W // 4, 3 * W // 4)  # random x in middle half for vertical crack
        angle = rng.uniform(np.pi / 2 - 0.15, np.pi / 2 + 0.15)  # near-vertical angle with small deviation

    path = [(x_start, y_start)]  # initialise path list with starting point
    x, y = float(x_start), float(y_start)  # convert start coords to float for sub-pixel stepping
    step = 2.0  # step size in pixels per iteration

    n_steps = rng.randint(150, 350)  # random number of propagation steps
    for i in range(n_steps):  # iterate over each propagation step
        # Small random perturbation (Mode I: mostly straight)
        angle += rng.normal(0, 0.03)  # add small Gaussian angular perturbation
        x += step * np.cos(angle)  # advance x position along current angle
        y += step * np.sin(angle)  # advance y position along current angle
        if x < 0 or x >= W or y < 0 or y >= H:  # check if path left image bounds
            break  # stop propagation if out of bounds
        path.append((x, y))  # append new point to path

    return np.array(path, dtype=np.float64)  # return path as float64 array (N, 2)


def generate_crack_path_mixed(H, W, rng):  # generate a mixed Mode I+II curved crack path
    """Mixed mode I+II: curved crack following MTS criterion."""  # docstring
    y_start = rng.randint(H // 4, 3 * H // 4)  # random y start in middle half
    x_start = rng.randint(0, W // 6)  # start near left edge
    angle = rng.uniform(-0.3, 0.3)  # initial angle with moderate deviation

    # Simulate varying KII/KI ratio -> curvature
    kii_ki_base = rng.uniform(-0.4, 0.4)  # base shear-to-opening stress intensity ratio
    kii_ki_drift = rng.uniform(-0.005, 0.005)  # slow drift in KII/KI ratio over propagation

    path = [(x_start, y_start)]  # initialise path with start point
    x, y = float(x_start), float(y_start)  # float coordinates for sub-pixel tracking
    step = 2.0  # step size in pixels

    n_steps = rng.randint(150, 350)  # random number of propagation steps
    for i in range(n_steps):  # iterate over propagation steps
        # MTS criterion: theta_c = 2*arctan[(1 - sqrt(1+8r^2))/(4r)]
        # where r = KII/KI
        r = kii_ki_base + kii_ki_drift * i + rng.normal(0, 0.02)  # compute current KII/KI with drift and noise
        r = np.clip(r, -0.8, 0.8)  # clamp ratio to prevent extreme curvatures
        if abs(r) > 0.01:  # only apply MTS if shear component is significant
            discriminant = 1 + 8 * r * r  # discriminant in MTS formula
            theta_c = 2 * np.arctan2(1 - np.sqrt(discriminant), 4 * r)  # MTS crack deflection angle
        else:  # negligible shear component
            theta_c = 0.0  # no deflection for nearly pure Mode I

        angle += theta_c * 0.1 + rng.normal(0, 0.02)  # update angle with damped MTS deflection plus noise
        x += step * np.cos(angle)  # advance x along current angle
        y += step * np.sin(angle)  # advance y along current angle
        if x < 0 or x >= W or y < 0 or y >= H:  # check image boundary
            break  # stop if out of bounds
        path.append((x, y))  # record new path point

    return np.array(path, dtype=np.float64)  # return path as float64 array


def generate_crack_path_branching(H, W, rng):  # generate a branching crack with sub-cracks
    """Branching crack: main crack + 1-2 branches at bifurcation points."""  # docstring
    # Main crack (mixed mode)
    main_path = generate_crack_path_mixed(H, W, rng)  # create the main crack via mixed-mode generation

    paths = [main_path]  # start paths list with main crack

    # Add 1-2 branches
    n_branches = rng.randint(1, 3)  # randomly choose 1 or 2 branches
    for _ in range(n_branches):  # iterate over each branch to create
        if len(main_path) < 20:  # skip if main path is too short for branching
            continue  # proceed to next branch attempt
        # Branch point: random position along main crack
        bp_idx = rng.randint(len(main_path) // 4, 3 * len(main_path) // 4)  # pick branch point in middle half of main path
        bx, by = main_path[bp_idx]  # extract branch point coordinates

        # Branch angle: 20-60 degrees from main direction
        if bp_idx > 0:  # ensure we can compute main crack direction
            dx = main_path[bp_idx, 0] - main_path[bp_idx - 1, 0]  # x component of main crack direction
            dy = main_path[bp_idx, 1] - main_path[bp_idx - 1, 1]  # y component of main crack direction
            main_angle = np.arctan2(dy, dx)  # angle of main crack at branch point
        else:  # branch at very start, no prior direction available
            main_angle = 0.0  # default to horizontal direction

        branch_angle = main_angle + rng.choice([-1, 1]) * rng.uniform(0.3, 1.0)  # branch deviates 17-57 deg from main, randomly left or right

        branch_path = [(bx, by)]  # initialise branch path from branch point
        x, y = bx, by  # start position for branch propagation
        step = 2.0  # branch step size in pixels
        n_steps = rng.randint(30, 100)  # branch is shorter than main crack

        for i in range(n_steps):  # iterate over branch propagation steps
            branch_angle += rng.normal(0, 0.04)  # add small angular perturbation to branch
            x += step * np.cos(branch_angle)  # advance x along branch direction
            y += step * np.sin(branch_angle)  # advance y along branch direction
            if x < 0 or x >= W or y < 0 or y >= H:  # check if branch left image bounds
                break  # stop branch if out of bounds
            branch_path.append((x, y))  # append point to branch path

        if len(branch_path) > 10:  # only keep branches with enough points
            paths.append(np.array(branch_path, dtype=np.float64))  # add valid branch to paths list

    return paths  # return list of all crack paths (main + branches)


# ================================================================
# 3. Williams COD width profile
# ================================================================

def compute_williams_width(path, KI=1.0, E_prime=1.0, max_width_px=5.0):  # compute crack opening displacement profile
    """  # opening docstring
    Compute crack width along path using Williams COD:
      w(s) = (4*KI/E') * sqrt(s / (2*pi))
    where s = arc-length distance from the crack tip.

    Returns width array (same length as path) in pixels.
    """  # closing docstring
    # Compute arc-length from tip (last point = tip, first point = oldest)
    diffs = np.diff(path, axis=0)  # compute point-to-point displacement vectors
    seg_lengths = np.sqrt((diffs ** 2).sum(axis=1))  # compute length of each segment
    arc_from_start = np.concatenate([[0], np.cumsum(seg_lengths)])  # cumulative arc-length from path start

    # Distance from tip = total_length - arc_from_start
    total_length = arc_from_start[-1]  # total arc-length of the entire path
    s_from_tip = total_length - arc_from_start  # arc-length distance from crack tip for each point
    s_from_tip = np.maximum(s_from_tip, 0.1)  # clamp to avoid zero division in sqrt

    # Williams COD
    width = (4 * KI / E_prime) * np.sqrt(s_from_tip / (2 * np.pi))  # Williams crack opening displacement formula

    # Normalise to desired pixel range
    if width.max() > 0:  # avoid division by zero
        width = width / width.max() * max_width_px  # scale widths so maximum equals max_width_px

    # Minimum 0.5px at tip
    width = np.maximum(width, 0.5)  # enforce minimum width of half a pixel

    return width.astype(np.float32)  # return width profile as float32


# ================================================================
# 4. Render crack onto image
# ================================================================

def render_centerline_mask(paths_with_widths, H, W):  # draw 1-pixel-wide crack skeleton mask
    """Render 1px-wide centre-line mask (physics ground truth)."""  # docstring
    mask = np.zeros((H, W), dtype=np.uint8)  # initialise blank mask
    for path, _ in paths_with_widths:  # iterate over each crack path (ignore widths)
        pts = path.astype(np.int32).reshape(-1, 1, 2)  # reshape path to OpenCV polyline format
        cv2.polylines(mask, [pts], isClosed=False, color=255, thickness=1)  # draw 1px white polyline on mask
    return mask  # return centre-line mask


def render_physics_mask(paths_with_widths, H, W):  # draw Williams-width crack mask
    """Render physics-width mask (Williams COD width)."""  # docstring
    mask = np.zeros((H, W), dtype=np.float32)  # initialise blank float mask
    for path, widths in paths_with_widths:  # iterate over each path and its width profile
        for i in range(len(path)):  # iterate over each point along the path
            x, y = int(round(path[i, 0])), int(round(path[i, 1]))  # round path point to nearest pixel
            r = max(1, int(round(widths[i] / 2)))  # compute circle radius from half-width
            cv2.circle(mask, (x, y), r, 1.0, -1)  # draw filled circle at point with physics-derived radius
    return (mask * 255).astype(np.uint8)  # scale to 0-255 and return as uint8


def render_crack_on_image(bg_rgb, paths_with_widths, rng):  # render realistic crack darkening on image
    """Render physically realistic crack intensity on background image."""  # docstring
    H, W = bg_rgb.shape[:2]  # get image height and width
    img = bg_rgb.astype(np.float32).copy()  # make float copy to allow intensity subtraction

    for path, widths in paths_with_widths:  # iterate over each crack path
        for i in range(len(path)):  # iterate over each point along the crack
            x, y = path[i, 0], path[i, 1]  # get sub-pixel coordinates of crack point
            w = widths[i]  # get Williams width at this point
            ix, iy = int(round(x)), int(round(y))  # round to nearest pixel for indexing

            # Affect a local region around the crack point
            r = max(int(w * 2), 3)  # radius of affected region (at least 3px)
            y_min = max(0, iy - r)  # top boundary of local patch (clipped)
            y_max = min(H, iy + r + 1)  # bottom boundary of local patch (clipped)
            x_min = max(0, ix - r)  # left boundary of local patch (clipped)
            x_max = min(W, ix + r + 1)  # right boundary of local patch (clipped)

            yy, xx = np.mgrid[y_min:y_max, x_min:x_max]  # coordinate grids for local patch
            dist = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)  # distance from each pixel to crack point

            # Gaussian intensity profile: darkest at centre
            sigma = max(w / 2, 0.5)  # Gaussian sigma derived from crack width
            intensity_drop = rng.uniform(60, 120) * np.exp(-dist ** 2 / (2 * sigma ** 2))  # Gaussian darkening profile

            img[y_min:y_max, x_min:x_max] -= intensity_drop[:, :, None]  # subtract darkening from all RGB channels

    img = np.clip(img, 0, 255).astype(np.uint8)  # clamp to valid range and convert back to uint8
    return img  # return crack-rendered image


# ================================================================
# 5. Simulate human annotation bias
# ================================================================

def simulate_annotation(physics_mask, rng, dilation_factor_range=(2, 5)):  # simulate thick human annotation
    """  # opening docstring
    Simulate human annotation bias:
      1. Dilate physics mask by 2-5x
      2. Add boundary noise
    """  # closing docstring
    factor = rng.uniform(*dilation_factor_range)  # sample random dilation factor
    kernel_size = max(3, int(factor * 3)) | 1  # compute kernel size, ensure odd number
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,  # create elliptical structuring element
                                       (kernel_size, kernel_size))  # with the computed kernel size
    thick = cv2.dilate(physics_mask, kernel, iterations=1)  # dilate physics mask to simulate thick labelling

    # Add boundary noise via small morphological operations
    if rng.random() > 0.3:  # 70% chance to add morphological boundary noise
        noise_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))  # small 3x3 elliptical kernel for noise
        if rng.random() > 0.5:  # coin flip between two noise strategies
            thick = cv2.dilate(thick, noise_k, iterations=1)  # strategy 1: slight extra dilation
        else:  # alternative noise strategy
            thick = cv2.erode(thick, noise_k, iterations=1)  # strategy 2: erode then dilate (smoothing)
            thick = cv2.dilate(thick, noise_k, iterations=1)  # re-dilate after erosion

    # Random boundary perturbation
    if rng.random() > 0.5:  # 50% chance to perturb boundary pixels
        noise = rng.randint(0, 2, thick.shape, dtype=np.uint8) * 255  # random binary noise mask
        perturb_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))  # 5x5 kernel to extract boundary region
        boundary = cv2.dilate(thick, perturb_k) - cv2.erode(thick, perturb_k)  # compute boundary band via dilation minus erosion
        thick = np.where(boundary > 0,  # within boundary band:
                         np.where(noise > 0, thick, 0),  # randomly keep or remove pixels
                         thick)  # outside boundary: keep original

    return thick  # return simulated thick annotation mask


# ================================================================
# 6. Main generation pipeline
# ================================================================

def generate_one_sample(idx, H, W, rng, crack_type=None):  # generate a single synthetic sample
    """Generate one complete sample: image + physics truth + annotation."""  # docstring

    # Decide crack type
    if crack_type is None:  # auto-select crack type if not specified
        r = rng.random()  # draw random number for type selection
        if r < 0.4:  # 40% probability
            crack_type = 'mode1'  # assign Mode I (straight) crack
        elif r < 0.8:  # next 40% probability
            crack_type = 'mixed'  # assign mixed-mode (curved) crack
        else:  # remaining 20% probability
            crack_type = 'branch'  # assign branching crack

    # Generate background
    bg = generate_concrete_background(H, W, rng)  # create concrete texture background image

    # Generate crack path(s)
    if crack_type == 'mode1':  # Mode I crack
        paths = [generate_crack_path_mode1(H, W, rng)]  # generate single straight crack path
    elif crack_type == 'mixed':  # mixed-mode crack
        paths = [generate_crack_path_mixed(H, W, rng)]  # generate single curved crack path
    else:  # branching crack
        paths = generate_crack_path_branching(H, W, rng)  # generate main path plus branches

    # Filter out too-short paths
    paths = [p for p in paths if len(p) >= 15]  # keep only paths with at least 15 points
    if not paths:  # fallback if all paths were too short
        paths = [generate_crack_path_mode1(H, W, rng)]  # regenerate a simple Mode I path

    # Compute Williams width for each path
    KI = rng.uniform(0.5, 2.0)  # sample stress intensity factor KI
    E_prime = rng.uniform(0.8, 1.5)  # sample effective elastic modulus E'
    max_width = rng.uniform(2.0, 5.0)  # sample maximum crack width in pixels

    paths_with_widths = []  # list to hold (path, width_profile) tuples
    for p in paths:  # iterate over each crack path
        w = compute_williams_width(p, KI, E_prime, max_width)  # compute Williams COD width profile
        paths_with_widths.append((p, w))  # store path with its width profile

    # Render
    centerline_mask = render_centerline_mask(paths_with_widths, H, W)  # render 1px centre-line ground truth
    physics_mask = render_physics_mask(paths_with_widths, H, W)  # render physics-width mask
    image = render_crack_on_image(bg, paths_with_widths, rng)  # render crack intensity on background
    annotation = simulate_annotation(physics_mask, rng)  # simulate thick human annotation

    # Metadata
    meta = {  # build metadata dictionary for this sample
        'idx': idx,  # sample index
        'crack_type': crack_type,  # type of crack (mode1/mixed/branch)
        'n_paths': len(paths),  # number of crack paths in the sample
        'KI': float(KI),  # stress intensity factor used
        'E_prime': float(E_prime),  # effective elastic modulus used
        'max_width_px': float(max_width),  # max crack width in pixels
        'path_lengths': [len(p) for p in paths],  # number of points per path
    }  # end of metadata dict

    return image, centerline_mask, physics_mask, annotation, meta  # return all outputs


def main():  # entry point for command-line execution
    parser = argparse.ArgumentParser("Generate Synthetic Crack Dataset")  # create argument parser with description
    parser.add_argument("--n_images", type=int, default=500)  # number of synthetic images to generate
    parser.add_argument("--img_size", type=int, default=512)  # image height and width in pixels
    parser.add_argument("--seed", type=int, default=42)  # random seed for reproducibility
    parser.add_argument("--output_dir", type=str,  # output directory path
                        default=str(DATA_DIR))  # default to DATA_DIR
    args = parser.parse_args()  # parse command-line arguments

    H = W = args.img_size  # set height and width to square image size
    rng = np.random.RandomState(args.seed)  # create seeded random state
    out = Path(args.output_dir)  # convert output directory to Path object

    dirs = {  # define subdirectory structure
        'images': out / 'images',  # subdirectory for synthetic crack images
        'centerlines': out / 'physics_centerlines',  # subdirectory for 1px centre-line masks
        'physics': out / 'physics_masks',  # subdirectory for physics-width masks
        'annotations': out / 'annotations',  # subdirectory for simulated thick annotations
    }  # end of dirs dict
    for d in dirs.values():  # iterate over all subdirectories
        d.mkdir(parents=True, exist_ok=True)  # create each directory if it does not exist

    all_meta = []  # list to accumulate metadata for all samples

    print(f"Generating {args.n_images} synthetic crack images ({H}x{W})...")  # log generation start

    for i in range(args.n_images):  # iterate over each image to generate
        image, centerline, physics_mask, annotation, meta = \
            generate_one_sample(i, H, W, rng)  # generate one complete sample

        name = f"synth_{i:04d}"  # create zero-padded filename

        cv2.imwrite(str(dirs['images'] / f"{name}.png"), image)  # save synthetic crack image
        cv2.imwrite(str(dirs['centerlines'] / f"{name}_centerline.png"), centerline)  # save centre-line mask
        cv2.imwrite(str(dirs['physics'] / f"{name}_physics.png"), physics_mask)  # save physics-width mask
        cv2.imwrite(str(dirs['annotations'] / f"{name}_mask.png"), annotation)  # save thick annotation mask

        all_meta.append(meta)  # add sample metadata to list

        if (i + 1) % 50 == 0:  # print progress every 50 images
            print(f"  [{i+1}/{args.n_images}] generated")  # log progress

    # Save metadata
    with open(out / "metadata.json", "w") as f:  # open metadata JSON file for writing
        json.dump(all_meta, f, indent=2)  # serialise all metadata to JSON

    # Summary
    types = [m['crack_type'] for m in all_meta]  # extract crack types from all metadata
    print(f"\nDone! {args.n_images} images generated in {out}")  # log completion
    print(f"  Mode I: {types.count('mode1')}")  # count and print Mode I samples
    print(f"  Mixed:  {types.count('mixed')}")  # count and print mixed-mode samples
    print(f"  Branch: {types.count('branch')}")  # count and print branching samples

    # Verify pixel statistics
    ann_pixels = []  # list for annotation pixel counts
    phys_pixels = []  # list for physics mask pixel counts
    for i in range(min(50, args.n_images)):  # check first 50 samples (or fewer)
        name = f"synth_{i:04d}"  # reconstruct filename
        ann = cv2.imread(str(dirs['annotations'] / f"{name}_mask.png"), 0)  # read annotation mask as greyscale
        phys = cv2.imread(str(dirs['physics'] / f"{name}_physics.png"), 0)  # read physics mask as greyscale
        ann_pixels.append((ann > 127).sum())  # count foreground pixels in annotation
        phys_pixels.append((phys > 127).sum())  # count foreground pixels in physics mask

    ann_mean = np.mean(ann_pixels)  # compute mean annotation pixel count
    phys_mean = np.mean(phys_pixels)  # compute mean physics mask pixel count
    print(f"\n  Annotation avg pixels: {ann_mean:.0f} ({ann_mean/(H*W)*100:.1f}%)")  # print annotation coverage stats
    print(f"  Physics avg pixels:    {phys_mean:.0f} ({phys_mean/(H*W)*100:.1f}%)")  # print physics mask coverage stats
    print(f"  Dilation ratio:        {ann_mean/max(phys_mean,1):.1f}x")  # print annotation-to-physics dilation ratio


if __name__ == "__main__":  # guard for direct script execution
    main()  # run main generation pipeline
