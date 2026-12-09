#!/bin/bash
# Train FMA-ViT on all 8 concrete crack benchmarks with 3 random seeds.
# Usage: bash scripts/run_benchmarks.sh [GPU_ID]
# Example: bash scripts/run_benchmarks.sh 0

GPU=${1:-0}
DATA_ROOT="./dataset/concrete"
EPOCHS=200
MODEL="tost_crack_v2_small"

DATASETS=("CFD" "CRACK500" "cracktree200" "crack" "DeepCrack" "Eugen" "Rissbilder" "Volker")
SEEDS=(42 123 456)

for DATASET in "${DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        echo "=========================================="
        echo "Training: ${DATASET}, seed=${SEED}"
        echo "=========================================="
        CUDA_VISIBLE_DEVICES=${GPU} python train.py \
            --model ${MODEL} \
            --data_root ${DATA_ROOT} \
            --subset ${DATASET} \
            --epochs ${EPOCHS} \
            --seed ${SEED} \
            --output_dir ./outputs/${DATASET}/seed_${SEED} \
            --batch_size 4 \
            --lr 1e-4 \
            --img_size 512
    done
done

echo "All training complete."
