"""
Ablation Study Runner

Paper reference:
  - Section "Ablation studies" (Results)
  - Fig. 5: Ablation study results (2x3 panel layout)
  - Tables S5-S13: Per-variant per-dataset detailed metrics

Ablation design (10 variants in 3 groups):
  Group A - Attention mechanism (Section "Fracture Manifold Attention mechanism"):
    A1: Full FMA-ViT (reference, trained via run_benchmarks.sh)
    A2: w/o directional projection bases (Eq. 7 disabled)
    A3: w/o energy-gated router (Eq. 9 replaced with uniform gating)
    A4: Standard multi-head self-attention (all FMA components removed)
    A5: w/o statistics attention weighting (Eq. 10 disabled)
    A6: w/o inhibitory output gain control (Eq. 12 disabled)

  Group B - Encoder architecture:
    B1: Rigid 16x16 patch embedding (CNN stem removed)
    B2: w/o skip connections (decoder receives no encoder features)

  Group C - Loss function (Section "Training objective"):
    C1: Dice-only loss (alpha=0, beta=1, gamma=0)
    C2: w/o Sobel-weighted boundary loss (gamma=0)
    C3: w/o multi-scale deep supervision (aux_weight=0)

Each variant is trained on all 8 datasets with 3 seeds (42, 123, 456).
Total experiments: 9 variants x 8 datasets x 3 seeds = 216 runs.

Usage:
    python scripts/run_ablation.py
    python scripts/run_ablation.py --variants A2 A3 --datasets DeepCrack CFD
"""
import argparse  # import CLI argument parser for command-line options
import subprocess  # import module for spawning child training processes
import sys  # import system-specific parameters (e.g. Python executable path)
import time  # import time utilities for measuring elapsed duration per run
from pathlib import Path  # import Path for cross-platform filesystem path handling

VARIANTS = ['A2', 'A3', 'A4', 'A5', 'A6', 'B1', 'B2', 'C1', 'C2', 'C3']  # ablation variant IDs (A1 = full model, trained separately)
DATASETS = ['CFD', 'CRACK500', 'cracktree200', 'crack',  # first 4 of 8 crack-segmentation benchmark datasets
            'DeepCrack', 'Eugen', 'Rissbilder', 'Volker']  # remaining 4 benchmark datasets
SEEDS = [42, 123, 456]  # 3 random seeds for reproducibility across runs

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # resolve repo root (two levels up from scripts/)

def main():  # main entry point that orchestrates all ablation training runs
    parser = argparse.ArgumentParser()  # create argument parser with default description
    parser.add_argument('--variants', nargs='+', default=VARIANTS)  # list of ablation variant IDs to run
    parser.add_argument('--datasets', nargs='+', default=DATASETS)  # list of dataset names to train on
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)  # list of random seeds for reproducibility
    parser.add_argument('--epochs', type=int, default=200)  # maximum number of training epochs per run
    parser.add_argument('--data_root', default='./dataset/concrete')  # root directory containing all dataset folders
    parser.add_argument('--output_dir', default='./outputs/ablation')  # base output directory for ablation results
    args = parser.parse_args()  # parse command-line arguments into a Namespace object

    total = len(args.variants) * len(args.datasets) * len(args.seeds)  # compute total number of experiments to run
    count = 0  # initialize experiment counter

    for variant in args.variants:  # iterate over each ablation variant
        for dataset in args.datasets:  # iterate over each dataset
            for seed in args.seeds:  # iterate over each random seed
                count += 1  # increment experiment counter
                print(f'\n{"="*60}')  # print top separator line for readability
                print(f'  [{count}/{total}] Variant={variant}, Dataset={dataset}, Seed={seed}')  # print current experiment progress and config
                print(f'{"="*60}\n')  # print bottom separator line
                t0 = time.time()  # record start time for elapsed measurement

                cmd = [  # build the training command as a list of string arguments
                    sys.executable, str(PROJECT_ROOT / 'train.py'),  # Python interpreter and path to training script
                    '--model', 'tost_crack_v2_small',  # use the small FMA-ViT variant as the base model
                    '--ablation', variant,  # specify which ablation variant to apply
                    '--data_root', args.data_root,  # pass the dataset root directory
                    '--subset', dataset,  # pass the specific dataset subset name
                    '--epochs', str(args.epochs),  # pass the maximum number of training epochs
                    '--seed', str(seed),  # pass the random seed for reproducibility
                    '--output_dir', f'{args.output_dir}/{variant}/{dataset}/seed_{seed}',  # construct per-variant per-dataset per-seed output path
                ]  # end of command list
                result = subprocess.run(cmd)  # execute the training command as a subprocess

                elapsed = (time.time() - t0) / 3600  # compute elapsed time in hours
                status = 'OK' if result.returncode == 0 else f'FAILED (code {result.returncode})'  # determine success or failure status string
                print(f'  {variant}/{dataset}/seed_{seed} finished in {elapsed:.1f}h -- {status}')  # print experiment result with elapsed time

    print(f'\n{"="*60}')  # print top separator for final summary
    print('  ALL ABLATION VARIANTS COMPLETE')  # print completion message
    print(f'{"="*60}')  # print bottom separator for final summary


if __name__ == '__main__':  # guard for direct script execution
    main()  # invoke the main entry point
