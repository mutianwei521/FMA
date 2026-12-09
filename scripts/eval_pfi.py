"""  # open module docstring
Physics Fidelity Index (PFI) Evaluation

Paper reference:
  - Section "Physics fidelity validation" (Results)
  - Eq. 18-19: PFI definition (d_annotation / d_physics)
  - Table 3: PFI scores under standard and degraded conditions
  - Fig. 9: PFI visualization (4-panel layout)
  - Fig. S4: Qualitative PFI analysis

Evaluates how well predicted crack paths align with physics-derived trajectories
from the Williams stress field (Eq. 11). A model with PFI > 1 produces predictions
closer to the true physics center-line than the manual annotations.

Conditions tested:
  - Standard: clean synthetic images
  - Degraded: Gaussian noise (sigma=25), blur (k=5), contrast reduction (0.5x)

Key finding: FMA-ViT achieves PFI = 1.281 under degraded conditions,
highest among all evaluated architectures.

Evaluate all existing checkpoints on new synthetic data (v2).
No retraining. Tests generalization to thicker annotations + thinner cracks.

Usage:
  python eval_pfi_v2.py --data_v2 /path/to/data_v2 --results_dir /path/to/results
"""  # close module docstring

import argparse  # import CLI argument parsing
import json  # import JSON serialization/deserialization
import sys  # import system-specific parameters and functions
from collections import defaultdict  # import dict subclass with default factory
from pathlib import Path  # import object-oriented filesystem paths

import cv2  # import OpenCV for image I/O and distance transforms
import numpy as np  # import NumPy for array operations
import torch  # import PyTorch for model inference
from skimage.morphology import skeletonize  # import morphological skeletonization

SCRIPT_DIR = Path(__file__).resolve().parent  # absolute path to the directory containing this script
PROJECT_ROOT = SCRIPT_DIR.parent  # project root is one level above the scripts folder
sys.path.insert(0, str(PROJECT_ROOT))  # prepend project root to sys.path so local packages are importable

import fma_vit_v1       # noqa  # register FMA-ViT v1 model definitions with timm
import fma_vit           # noqa  # register FMA-ViT model definitions with timm
try:  # attempt to import baseline model definitions
    import baseline_models  # noqa  # register baseline models with timm (optional dependency)
except ImportError:  # silently skip if baseline_models package is absent
    pass  # no action needed; baselines are optional
try:  # attempt alternative baselines import path
    from baselines import *  # noqa  # wildcard-import all baseline model registrations
except ImportError:  # silently skip if baselines package is absent
    pass  # no action needed; baselines are optional

from timm.models import create_model  # import timm factory to instantiate models by name
from torchvision import transforms  # import torchvision transforms for image preprocessing


def mean_directed_distance(pred_skel, gt_skel):  # compute mean distance from predicted skeleton to GT skeleton
    if pred_skel.sum() == 0 or gt_skel.sum() == 0:  # guard against empty skeletons
        return float("inf")  # return infinity when either skeleton is empty
    gt_u8 = gt_skel.astype(np.uint8)  # cast GT skeleton to uint8 for distanceTransform
    dt = cv2.distanceTransform(1 - gt_u8, cv2.DIST_L2, 5)  # compute Euclidean distance from each pixel to nearest GT skeleton pixel
    distances = dt[pred_skel > 0]  # gather distances at predicted skeleton pixel locations
    return float(distances.mean()) if len(distances) > 0 else float("inf")  # return mean distance or infinity if no valid pixels


def compute_pfi_one(pred_prob, physics_cl, ann_mask, threshold=0.5):  # compute PFI metric for one image
    pred_bin = (pred_prob > threshold).astype(np.uint8)  # binarize prediction probability map
    if pred_bin.sum() < 5:  # skip if too few predicted pixels
        return None  # not enough prediction to evaluate
    pred_skel = skeletonize(pred_bin > 0).astype(np.uint8)  # skeletonize the binary prediction
    if pred_skel.sum() < 3:  # skip if skeleton is too sparse
        return None  # not enough skeleton pixels
    phys_skel = (physics_cl > 127).astype(np.uint8)  # binarize physics centerline mask
    ann_bin = (ann_mask > 127).astype(np.uint8)  # binarize annotation mask
    ann_skel = skeletonize(ann_bin > 0).astype(np.uint8)  # skeletonize the annotation mask
    if phys_skel.sum() < 3 or ann_skel.sum() < 3:  # skip if either reference skeleton is too sparse
        return None  # insufficient reference data

    dp = mean_directed_distance(pred_skel, phys_skel)  # distance from prediction to physics centerline
    da = mean_directed_distance(pred_skel, ann_skel)  # distance from prediction to annotation skeleton
    dp_rev = mean_directed_distance(phys_skel, pred_skel)  # reverse distance: physics to prediction
    da_rev = mean_directed_distance(ann_skel, pred_skel)  # reverse distance: annotation to prediction
    dp_sym = (dp + dp_rev) / 2  # symmetric distance to physics centerline
    da_sym = (da + da_rev) / 2  # symmetric distance to annotation skeleton
    pfi = da_sym / max(dp_sym, 1e-6)  # PFI = ratio of annotation distance to physics distance
    return {  # return dictionary of PFI metrics
        "d_physics": float(dp_sym),  # symmetric distance to physics centerline
        "d_annotation": float(da_sym),  # symmetric distance to annotation
        "pfi": float(pfi),  # physics fidelity index
        "pred_skel_pixels": int(pred_skel.sum()),  # number of predicted skeleton pixels
        "phys_skel_pixels": int(phys_skel.sum()),  # number of physics skeleton pixels
        "ann_skel_pixels": int(ann_skel.sum()),  # number of annotation skeleton pixels
    }  # end of metrics dict


def main():  # main entry point for PFI evaluation
    parser = argparse.ArgumentParser()  # create argument parser
    parser.add_argument("--data_v2", type=str, required=True)  # path to v2 synthetic data directory
    parser.add_argument("--results_dir", type=str, required=True)  # path to directory containing trained checkpoints
    parser.add_argument("--output", type=str, default=None)  # optional output JSON path
    parser.add_argument("--device", type=str, default="cuda:0")  # device for model inference
    parser.add_argument("--test_start", type=int, default=400)  # start index of test split
    parser.add_argument("--test_end", type=int, default=500)  # end index of test split (exclusive)
    args = parser.parse_args()  # parse command-line arguments

    data_v2 = Path(args.data_v2)  # convert data path string to Path object
    results_dir = Path(args.results_dir)  # convert results path string to Path object
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")  # select GPU if available, else CPU

    test_indices = list(range(args.test_start, args.test_end))  # generate list of test image indices
    print(f"Test images: {len(test_indices)} (indices {args.test_start}-{args.test_end-1})")  # log test set size

    # ImageNet normalization (must match CrackDataset training pipeline)
    imagenet_normalize = transforms.Normalize(  # create ImageNet normalization transform
        mean=[0.485, 0.456, 0.406],  # ImageNet channel means (R, G, B)
        std=[0.229, 0.224, 0.225],  # ImageNet channel standard deviations
    )  # end of Normalize constructor

    ckpt_paths = sorted(results_dir.glob("*/best_model.pth"))  # find all best checkpoint files
    print(f"Found {len(ckpt_paths)} checkpoints")  # log number of checkpoints discovered

    all_results = {}  # dict to accumulate per-run PFI results

    for ckpt_path in ckpt_paths:  # iterate over each checkpoint
        run_name = ckpt_path.parent.name  # extract run/experiment name from parent folder
        print(f"\n--- {run_name} ---")  # log current run being evaluated

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)  # load checkpoint to CPU
        model_name = ckpt["args"].get("model", "tost_crack_v2_tiny")  # get model architecture name from saved args
        num_dirs = ckpt["args"].get("num_dirs", 4)  # get number of directional heads
        img_size = ckpt["args"].get("img_size", 512)  # get input image resolution

        model = create_model(  # instantiate model from timm registry
            model_name, pretrained=False, img_size=img_size, num_dirs=num_dirs  # model config without pretrained weights
        )  # end of create_model call
        model.load_state_dict(ckpt["model"])  # load trained weights into the model
        model = model.to(device).eval()  # move model to device and set to evaluation mode

        per_image = []  # list to store per-image PFI results for this run
        for idx in test_indices:  # iterate over test image indices
            name = f"synth_{idx:04d}"  # construct zero-padded sample name

            img_path = (  # build path to the synthetic crack image
                data_v2 / "synth_data_flat" / "SynthCrack" / f"SynthCrack_{idx:04d}.png"  # flat directory structure
            )  # end of img_path construction
            cl_path = data_v2 / "physics_centerlines" / f"{name}_centerline.png"  # path to physics centerline mask
            ann_path = data_v2 / "annotations" / f"{name}_mask.png"  # path to annotation mask

            if not img_path.exists():  # skip if image file does not exist
                continue  # move to next index

            img = cv2.imread(str(img_path))  # read image as BGR numpy array
            img = cv2.resize(img, (img_size, img_size))  # resize image to model input resolution
            x = (  # convert image to float tensor in CHW format
                torch.from_numpy(img)  # create tensor from numpy array
                .permute(2, 0, 1)  # rearrange from HWC to CHW
                .float()  # cast to float32
                / 255.0  # normalize pixel values to [0, 1]
            )  # end of tensor construction
            x = imagenet_normalize(x).unsqueeze(0)  # apply ImageNet normalization and add batch dimension
            x = x.to(device)  # move input tensor to inference device

            with torch.no_grad(), torch.amp.autocast("cuda"):  # disable gradients and enable mixed precision
                out = model(x)  # forward pass through the model
                if isinstance(out, (list, tuple)):  # check if output is wrapped in a list/tuple
                    preds_dict = out[0]  # extract the first element as predictions
                else:  # output is already the predictions
                    preds_dict = out  # use output directly
                if isinstance(preds_dict, dict):  # check if predictions are in dict form
                    logits = preds_dict.get("mask", list(preds_dict.values())[0])  # get mask logits from dict
                else:  # predictions are raw logits tensor
                    logits = preds_dict  # use tensor directly
                pred = torch.sigmoid(logits).squeeze().cpu().numpy()  # apply sigmoid and convert to numpy probability map

            if pred.ndim == 3:  # if prediction has channel dimension
                pred = pred[0]  # take the first channel only

            physics_cl = cv2.imread(str(cl_path), 0)  # read physics centerline as grayscale
            ann_mask = cv2.imread(str(ann_path), 0)  # read annotation mask as grayscale
            if physics_cl is None or ann_mask is None:  # skip if either file could not be loaded
                continue  # move to next index
            physics_cl = cv2.resize(  # resize centerline to model input resolution
                physics_cl, (img_size, img_size), interpolation=cv2.INTER_NEAREST  # nearest-neighbor to preserve labels
            )  # end of resize
            ann_mask = cv2.resize(  # resize annotation mask to model input resolution
                ann_mask, (img_size, img_size), interpolation=cv2.INTER_NEAREST  # nearest-neighbor to preserve labels
            )  # end of resize

            result = compute_pfi_one(pred, physics_cl, ann_mask)  # compute PFI metrics for this sample
            if result:  # if metrics were successfully computed
                result["image_idx"] = f"{idx:04d}"  # attach zero-padded image index
                per_image.append(result)  # add to per-image results list

        if per_image:  # if at least one valid result exists
            pfis = [r["pfi"] for r in per_image]  # extract PFI values
            dps = [r["d_physics"] for r in per_image]  # extract physics distances
            das = [r["d_annotation"] for r in per_image]  # extract annotation distances
            summary = {  # build summary statistics for this run
                "model": model_name,  # model architecture name
                "n_images": len(per_image),  # number of successfully evaluated images
                "d_physics_mean": float(np.mean(dps)),  # mean symmetric distance to physics centerline
                "d_annotation_mean": float(np.mean(das)),  # mean symmetric distance to annotation
                "pfi_mean": float(np.mean(pfis)),  # mean PFI across test images
                "pfi_std": float(np.std(pfis)),  # standard deviation of PFI
                "pfi_median": float(np.median(pfis)),  # median PFI across test images
                "pfi_gt1_ratio": float(  # fraction of images with PFI > 1 (prediction closer to physics)
                    sum(1 for p in pfis if p > 1) / len(pfis)  # count PFI > 1 and normalize
                ),  # end of pfi_gt1_ratio
                "per_image": per_image,  # full per-image results list
            }  # end of summary dict
            all_results[run_name] = summary  # store summary under the run name
            print(  # log summary statistics for this run
                f"  PFI={np.mean(pfis):.3f} +/- {np.std(pfis):.3f}  "  # mean and std of PFI
                f"d_phys={np.mean(dps):.3f}  d_ann={np.mean(das):.3f}  "  # mean distances
                f"n={len(per_image)}"  # number of evaluated images
            )  # end of print
        else:  # no valid predictions for this run
            print("  No valid predictions")  # log that evaluation yielded no results

        del model  # delete model to free GPU memory
        torch.cuda.empty_cache()  # release cached GPU memory back to CUDA allocator

    out_path = Path(args.output) if args.output else (  # determine output JSON path
        results_dir.parent / "pfi_results_v2.json"  # default path next to results_dir
    )  # end of out_path selection
    with open(out_path, "w") as f:  # open output file for writing
        json.dump(all_results, f, indent=2)  # serialize all results to JSON with indentation
    print(f"\nResults saved to {out_path}")  # log output file location

    print("\n=== PFI v2 Summary (sorted by PFI) ===")  # print header for final summary table
    models = defaultdict(list)  # group PFI values by base model name (ignoring seed suffix)
    for k, v in all_results.items():  # iterate over all run results
        mname = k.rsplit("_seed", 1)[0]  # strip seed suffix to get base model name
        models[mname].append(v["pfi_mean"])  # append this run's mean PFI to the model group
    for name, pfis in sorted(models.items(), key=lambda x: -np.mean(x[1])):  # sort models by descending mean PFI
        std = np.std(pfis) if len(pfis) > 1 else 0.0  # compute std across seeds (0 if only one seed)
        print(f"  {name:20s}: PFI={np.mean(pfis):.3f} +/- {std:.3f}")  # print model name and PFI statistics


if __name__ == "__main__":  # guard for direct script execution
    main()  # run the main evaluation function
