"""
Cross-Domain Generalization Experiment

Paper reference:
  - Section "Cross-domain generalization" (Results)
  - Table 2: Cross-domain F1 scores
  - Fig. 8: Cross-domain results (4-panel layout)
  - Fig. S3: Qualitative cross-domain predictions

Evaluates FMA-ViT transferability to non-concrete domains without domain adaptation:
  Metal surface defects:
    - Magnetic Tile (57 images): magnetic flux leakage defects
    - KolektorSDD2 (712 images): surface defects on commutators

  Asphalt pavement cracks:
    - EdmCrack600 (600 images): Edmonton road surface cracks
    - GAPs384 (509 images): German asphalt pavement cracks

Key finding: FMA-ViT achieves F1 0.82-0.89 on metal and 0.75-0.86 on asphalt,
demonstrating strong cross-domain generalization from physics-inspired attention.

Training entry point for cross-domain generalization experiments.
Wraps the existing train_crack.py pipeline to run FMA-ViT + all baselines
on cross-domain datasets (metal / asphalt).

Usage:
  conda activate tssa
  cd cross_domain_generalization/scripts

  # Single dataset, single model:
  python train_cross_domain.py --dataset MagneticTile --model tost_crack_v2_tiny --seed 42

  # Full benchmark (all datasets x all models x 3 seeds):
  python train_cross_domain.py --run_all

  # Single dataset, all models:
  python train_cross_domain.py --dataset EdmCrack600 --run_all_models
"""

import argparse  # import CLI argument parser for command-line options
import json  # import JSON serialization for saving experiment logs
import os  # import OS-level environment and path utilities
import subprocess  # import subprocess to launch external training scripts
import sys  # import sys for Python executable path and exit codes
import time  # import time for wall-clock elapsed measurement
from pathlib import Path  # import Path for cross-platform filesystem path handling
from datetime import datetime  # import datetime for timestamped log filenames

SCRIPT_DIR = Path(__file__).resolve().parent  # resolve absolute path of this script's directory
PROJECT_ROOT = SCRIPT_DIR.parent  # go up one level to the project root directory
DATASETS_DIR = PROJECT_ROOT / "dataset" / "cross_domain"  # path to cross-domain dataset directory
RESULTS_DIR = PROJECT_ROOT / "outputs" / "cross_domain"  # path to cross-domain experiment outputs

# Dataset registry: name -> (domain, relative path under datasets/)
DATASET_REGISTRY = {  # mapping from dataset name to (domain_tag, relative_folder_path)
    "MagneticTile": ("metal", "metal/MagneticTile"),  # magnetic tile defect dataset under metal domain
    "KolektorSDD2": ("metal", "metal/KolektorSDD2"),  # Kolektor surface defect dataset under metal domain
    "EdmCrack600":  ("asphalt", "asphalt/EdmCrack600"),  # EDM crack dataset under asphalt domain
    "GAPs384":      ("asphalt", "asphalt/GAPs384"),  # GAPs pavement crack dataset under asphalt domain
}  # end of dataset registry

# Model registry: model_name -> (timm_model_id, description)
# FMA-ViT + 7 original baselines + 3 new 2024-2025 SOTA baselines
MODEL_REGISTRY = {  # mapping from display name to (model_id_for_training, description_string)
    "FMA-ViT":        ("tost_crack_v2_tiny", "FMA-ViT (Ours)"),  # our proposed FMA-ViT model
    "U-Net":          ("unet_crack",         "U-Net"),  # classic U-Net encoder-decoder baseline
    "DeepLabV3+":     ("deeplabv3p_crack",   "DeepLabV3+"),  # DeepLabV3+ with atrous convolutions
    "SegFormer":      ("segformer_crack",    "SegFormer"),  # transformer-based SegFormer baseline
    "Swin-UNet":      ("swinunet_crack",     "Swin-UNet"),  # Swin Transformer U-Net baseline
    "CrackFormer-II": ("crackformer2",       "CrackFormer-II"),  # CrackFormer version 2 baseline
    "SFIAN":          ("sfian_crack",        "SFIAN"),  # SFIAN crack segmentation baseline
    "DTrC-Net":       ("dtrcnet_crack",      "DTrC-Net"),  # DTrC-Net dual-transformer baseline
    # 2024-2025 SOTA baselines
    "VM-UNet":        ("vmunet_crack",       "VM-UNet (Mamba)"),  # Vision Mamba U-Net baseline
    "SAM":            ("sam_crack",          "SAM-style"),  # Segment Anything Model baseline
    "EfficientViT":   ("efficientvit_crack", "EfficientViT (LinAttn)"),  # EfficientViT with linear attention
}  # end of model registry

SEEDS = [42, 123, 456]  # three random seeds for reproducibility across experiments

# Default training hyperparameters (identical to main paper)
DEFAULT_HPARAMS = {  # dictionary holding default training hyperparameters
    "epochs": 200,  # maximum number of training epochs
    "batch_size": 4,  # mini-batch size per gradient update
    "lr": 1e-4,  # initial learning rate for the optimizer
    "weight_decay": 0.1,  # L2 regularization weight decay factor
    "grad_clip": 1.0,  # maximum gradient norm for clipping
    "warmup_epochs": 5,  # number of linear warmup epochs at start
    "img_size": 512,  # input image resolution (square crop)
    "num_dirs": 4,  # number of directional attention heads (FMA-ViT specific)
    "early_stop_patience": 30,  # epochs without improvement before early stopping
    "num_workers": 4,  # number of data-loading worker processes
}  # end of default hyperparameters


def get_args():  # parse and return command-line arguments
    p = argparse.ArgumentParser("Cross-Domain Generalization Training")  # create parser with program description

    # Single run mode
    p.add_argument("--dataset", type=str, default=None,  # dataset name for single-run mode
                   choices=list(DATASET_REGISTRY.keys()),  # restrict to registered dataset names
                   help="Dataset to train on")  # help text for --dataset
    p.add_argument("--model", type=str, default="tost_crack_v2_tiny",  # timm model ID, defaults to FMA-ViT
                   help="Model name (timm registry)")  # help text for --model
    p.add_argument("--model_label", type=str, default="FMA-ViT",  # human-readable model name for logs
                   help="Display name for the model")  # help text for --model_label
    p.add_argument("--seed", type=int, default=42)  # random seed for reproducibility, default 42

    # Batch run modes
    p.add_argument("--run_all", action="store_true",  # flag to run full benchmark (all datasets x models x seeds)
                   help="Run ALL datasets x ALL models x 3 seeds")  # help text for --run_all
    p.add_argument("--run_all_models", action="store_true",  # flag to run all models on one dataset
                   help="Run all models on a single --dataset")  # help text for --run_all_models
    p.add_argument("--run_all_seeds", action="store_true",  # flag to run 3 seeds for one dataset+model pair
                   help="Run 3 seeds for --dataset + --model")  # help text for --run_all_seeds
    p.add_argument("--fma_only", action="store_true",  # flag to restrict to FMA-ViT only (skip baselines)
                   help="Only run FMA-ViT (skip baselines)")  # help text for --fma_only

    # Override defaults
    p.add_argument("--epochs", type=int, default=None)  # optional override for max training epochs
    p.add_argument("--batch_size", type=int, default=None)  # optional override for batch size
    p.add_argument("--lr", type=float, default=None)  # optional override for learning rate
    p.add_argument("--img_size", type=int, default=None)  # optional override for image resolution
    p.add_argument("--device", type=str, default="cuda")  # compute device, defaults to CUDA GPU
    p.add_argument("--dry_run", action="store_true",  # flag to print commands without actually running them
                   help="Print commands without executing")  # help text for --dry_run

    return p.parse_args()  # parse argv and return the Namespace object


def check_dataset_ready(dataset_name: str) -> bool:  # check whether a dataset has been prepared
    """Check if a dataset has been converted to flat layout."""
    domain, rel_path = DATASET_REGISTRY[dataset_name]  # unpack domain tag and relative path from registry
    ds_dir = DATASETS_DIR / rel_path  # construct full path to the dataset directory
    mask_files = list(ds_dir.glob(f"{dataset_name}_*_mask.png"))  # find all mask files matching naming convention
    return len(mask_files) > 0  # return True if at least one mask file exists


def build_train_cmd(dataset_name: str, model_id: str, model_label: str,  # build the subprocess command list
                    seed: int, hparams: dict, device: str) -> list[str]:  # returns a list of command tokens
    """Build the training command that will be executed."""
    domain, rel_path = DATASET_REGISTRY[dataset_name]  # unpack domain and relative path for this dataset
    data_root = str(DATASETS_DIR / domain)  # e.g., datasets/metal  # compute path to domain root directory
    subset = dataset_name  # folder name under data_root  # dataset subfolder name equals dataset name

    output_dir = str(RESULTS_DIR / domain / f"{dataset_name}_{model_label}_seed{seed}")  # construct output directory path with dataset, model, and seed

    cmd = [  # begin assembling the training command as a list of string arguments
        sys.executable, str(PROJECT_ROOT / "train.py"),  # Python interpreter and path to training script
        "--data_root", data_root,  # pass the domain-level data root directory
        "--subset", subset,  # pass the specific dataset subset folder name
        "--model", model_id,  # pass the timm model identifier
        "--epochs", str(hparams["epochs"]),  # pass max number of training epochs
        "--batch_size", str(hparams["batch_size"]),  # pass mini-batch size
        "--lr", str(hparams["lr"]),  # pass initial learning rate
        "--weight_decay", str(hparams["weight_decay"]),  # pass weight decay for regularization
        "--grad_clip", str(hparams["grad_clip"]),  # pass gradient clipping threshold
        "--warmup_epochs", str(hparams["warmup_epochs"]),  # pass number of warmup epochs
        "--img_size", str(hparams["img_size"]),  # pass input image resolution
        "--num_dirs", str(hparams["num_dirs"]),  # pass number of directional attention heads
        "--early_stop_patience", str(hparams["early_stop_patience"]),  # pass early stopping patience in epochs
        "--num_workers", str(hparams["num_workers"]),  # pass number of dataloader worker processes
        "--output_dir", output_dir,  # pass the experiment output directory
        "--device", device,  # pass the compute device (cuda or cpu)
        "--seed", str(seed),  # pass the random seed for reproducibility
        "--amp",  # enable automatic mixed precision training for speed
    ]  # end of command list
    return cmd  # return the fully constructed command list


def run_single(dataset_name: str, model_id: str, model_label: str,  # run one training experiment
               seed: int, hparams: dict, device: str,  # training configuration parameters
               dry_run: bool = False) -> dict:  # if True, only print the command without executing
    """Run a single training experiment."""
    domain, _ = DATASET_REGISTRY[dataset_name]  # unpack domain tag (ignore rel_path)
    output_dir = RESULTS_DIR / domain / f"{dataset_name}_{model_label}_seed{seed}"  # build output directory path

    # Check if already completed
    best_ckpt = output_dir / "best_model.pth"  # path to the best model checkpoint file
    if best_ckpt.exists():  # skip if this experiment was already completed
        print(f"  [SKIP] Already completed: {output_dir.name}")  # inform user this run is being skipped
        return {"status": "skipped", "output_dir": str(output_dir)}  # return skip status with output directory

    cmd = build_train_cmd(dataset_name, model_id, model_label,  # build the training command list
                          seed, hparams, device)  # pass seed, hyperparameters, and device

    print(f"\n{'='*70}")  # print a separator line for visual clarity
    print(f"  Dataset: {dataset_name} | Model: {model_label} | Seed: {seed}")  # print experiment configuration
    print(f"  Output:  {output_dir}")  # print the output directory path
    print(f"{'='*70}")  # print closing separator line

    if dry_run:  # if dry-run mode, print the command and return without executing
        print(f"  [DRY RUN] Would execute:")  # label this as a dry run
        print(f"    {' '.join(cmd)}")  # print the full command string
        return {"status": "dry_run", "cmd": " ".join(cmd)}  # return dry-run status with the command

    # Set the random seed via environment variable
    env = os.environ.copy()  # copy current environment variables
    env["PYTHONHASHSEED"] = str(seed)  # set PYTHONHASHSEED for hash reproducibility

    t0 = time.time()  # record start time for elapsed measurement
    try:  # attempt to run the training subprocess
        result = subprocess.run(  # launch training as a subprocess
            cmd, cwd=str(PROJECT_ROOT), env=env,  # run from project root with modified environment
            capture_output=False, text=True  # stream output to console, use text mode
        )  # end of subprocess.run call
        elapsed = time.time() - t0  # compute elapsed wall-clock time in seconds

        if result.returncode != 0:  # check if the training subprocess failed
            print(f"  [FAILED] Return code: {result.returncode} ({elapsed:.0f}s)")  # report failure with return code
            return {"status": "failed", "returncode": result.returncode,  # return failure status and return code
                    "elapsed": elapsed}  # include elapsed time in the result
        else:  # training completed successfully
            print(f"  [OK] Completed in {elapsed:.0f}s")  # report success with elapsed time
            return {"status": "success", "elapsed": elapsed,  # return success status and elapsed time
                    "output_dir": str(output_dir)}  # include output directory path

    except Exception as e:  # catch any unexpected exceptions during subprocess execution
        elapsed = time.time() - t0  # compute elapsed time even on error
        print(f"  [ERROR] {e} ({elapsed:.0f}s)")  # report the error message and elapsed time
        return {"status": "error", "error": str(e), "elapsed": elapsed}  # return error status with details


def main():  # main entry point orchestrating all experiments
    args = get_args()  # parse command-line arguments

    # Build hyperparameters
    hparams = dict(DEFAULT_HPARAMS)  # copy default hyperparameters as a mutable dict
    if args.epochs is not None: hparams["epochs"] = args.epochs  # override epochs if provided via CLI
    if args.batch_size is not None: hparams["batch_size"] = args.batch_size  # override batch_size if provided via CLI
    if args.lr is not None: hparams["lr"] = args.lr  # override learning rate if provided via CLI
    if args.img_size is not None: hparams["img_size"] = args.img_size  # override image size if provided via CLI

    # Determine which experiments to run
    experiments = []  # list to accumulate (dataset, model_id, model_label, seed) tuples

    if args.run_all:  # full benchmark mode: all datasets x all models x 3 seeds
        # All datasets x all models x 3 seeds
        models = MODEL_REGISTRY  # use the full model registry
        if args.fma_only:  # restrict to FMA-ViT only if flag is set
            models = {"FMA-ViT": MODEL_REGISTRY["FMA-ViT"]}  # keep only the FMA-ViT entry
        for ds_name in DATASET_REGISTRY:  # iterate over all registered datasets
            for model_label, (model_id, _) in models.items():  # iterate over all selected models
                for seed in SEEDS:  # iterate over all random seeds
                    experiments.append((ds_name, model_id, model_label, seed))  # add this experiment configuration

    elif args.run_all_models:  # single dataset, all models mode
        # Single dataset, all models, 3 seeds
        if args.dataset is None:  # dataset is required in this mode
            print("ERROR: --dataset is required with --run_all_models")  # print error message
            sys.exit(1)  # exit with non-zero status
        models = MODEL_REGISTRY  # use the full model registry
        if args.fma_only:  # restrict to FMA-ViT only if flag is set
            models = {"FMA-ViT": MODEL_REGISTRY["FMA-ViT"]}  # keep only the FMA-ViT entry
        for model_label, (model_id, _) in models.items():  # iterate over all selected models
            for seed in SEEDS:  # iterate over all random seeds
                experiments.append((args.dataset, model_id, model_label, seed))  # add experiment with specified dataset

    elif args.run_all_seeds:  # single dataset + model, all seeds mode
        # Single dataset + model, 3 seeds
        if args.dataset is None:  # dataset is required in this mode
            print("ERROR: --dataset is required with --run_all_seeds")  # print error message
            sys.exit(1)  # exit with non-zero status
        for seed in SEEDS:  # iterate over all random seeds
            experiments.append((args.dataset, args.model, args.model_label, seed))  # add experiment with each seed

    else:  # single run mode (one dataset, one model, one seed)
        # Single run
        if args.dataset is None:  # dataset is required for single run
            print("ERROR: --dataset is required (or use --run_all)")  # print error message
            sys.exit(1)  # exit with non-zero status
        experiments.append((args.dataset, args.model, args.model_label, args.seed))  # add the single experiment

    # Check dataset readiness
    print("Checking dataset readiness...")  # inform user that dataset checks are starting
    ready_datasets = set()  # set to track which datasets are ready
    for ds_name in set(e[0] for e in experiments):  # iterate over unique dataset names in experiments
        if check_dataset_ready(ds_name):  # check if the dataset has been prepared
            ready_datasets.add(ds_name)  # mark dataset as ready
            n = len(list((DATASETS_DIR / DATASET_REGISTRY[ds_name][1]).glob(f"{ds_name}_*_mask.png")))  # count the number of mask image pairs
            print(f"  {ds_name}: READY ({n} pairs)")  # report dataset is ready with pair count
        else:  # dataset is not prepared yet
            print(f"  {ds_name}: NOT READY (run download_datasets.py + convert_to_flat.py)")  # inform user to prepare the dataset

    # Filter experiments to ready datasets
    experiments = [e for e in experiments if e[0] in ready_datasets]  # keep only experiments with ready datasets

    if not experiments:  # no runnable experiments remain
        print("\nNo experiments to run. Please prepare datasets first.")  # inform user
        sys.exit(1)  # exit with non-zero status

    print(f"\n{len(experiments)} experiments to run:")  # print total number of experiments
    for ds, mid, ml, seed in experiments:  # iterate and print each experiment configuration
        print(f"  {ds} | {ml} | seed={seed}")  # display dataset, model label, and seed

    # Run experiments
    results = []  # list to accumulate result dicts from each experiment
    for i, (ds_name, model_id, model_label, seed) in enumerate(experiments):  # iterate over experiments with index
        print(f"\n[{i+1}/{len(experiments)}]")  # print progress counter (1-indexed)
        result = run_single(ds_name, model_id, model_label, seed,  # run one training experiment
                           hparams, args.device, args.dry_run)  # pass hyperparameters, device, and dry-run flag
        result["dataset"] = ds_name  # attach dataset name to the result dict
        result["model"] = model_label  # attach model label to the result dict
        result["seed"] = seed  # attach seed value to the result dict
        results.append(result)  # append result to the results list

    # Save experiment log
    log_path = RESULTS_DIR / f"train_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"  # build timestamped log filename
    log_path.parent.mkdir(parents=True, exist_ok=True)  # create output directory if it does not exist
    with open(log_path, "w") as f:  # open log file for writing
        json.dump(results, f, indent=2)  # serialize results list as formatted JSON
    print(f"\nExperiment log saved to: {log_path}")  # print the log file path

    # Summary
    print(f"\n{'='*70}")  # print separator line
    print("TRAINING SUMMARY")  # print summary header
    print(f"{'='*70}")  # print separator line
    success = sum(1 for r in results if r["status"] == "success")  # count successful experiments
    skipped = sum(1 for r in results if r["status"] == "skipped")  # count skipped experiments
    failed = sum(1 for r in results if r["status"] in ("failed", "error"))  # count failed or errored experiments
    print(f"  Success: {success}  Skipped: {skipped}  Failed: {failed}")  # print status counts
    print(f"  Total elapsed: {sum(r.get('elapsed', 0) for r in results):.0f}s")  # print total wall-clock time


if __name__ == "__main__":  # guard for direct script execution
    main()  # invoke the main entry point
