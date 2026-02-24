#!/bin/bash
# =========================================================================
# TRAINING PIPELINE: CIS, PIR, PIR-CIS
# =========================================================================
# Usage: 
#   ./run_training_pipeline.sh              # Train all with seeds 42,43,44
#   ./run_training_pipeline.sh --seed 42    # Train all with specific seed
# =========================================================================

set -euo pipefail

echo "=========================================================="
echo "RFFI TRAINING PIPELINE - CLOSED SET"
echo "=========================================================="
date
echo ""

# Default seeds
SEEDS=(42 43 44)
METHODS=("pir" "cis" "pir_cis")

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --seed)
            SEEDS=($2)
            shift 2
            ;;
        --seeds)
            SEEDS=($2)
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

echo " Configuration:"
echo "   Methods: ${METHODS[@]}"
echo "   Seeds:   ${SEEDS[@]}"
echo ""

# Create base directories
mkdir -p extractors logs

# Training loop
for METHOD in "${METHODS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        echo ""
        echo "=========================================================="
        echo " Training: ${METHOD} (seed=${SEED})"
        echo "=========================================================="
        
        LOG_FILE="logs/train_${METHOD}_seed${SEED}_$(date +%Y%m%d_%H%M%S).log"
        
        python train_closedset.py \
            --method "${METHOD}" \
            --seed "${SEED}" \
            --train_file "Dataset/Train/dataset_training_aug.h5" \
            --test_file "Dataset/Test/dataset_seen_devices.h5" \
            --packets_per_device 1000 \
            --test_packets 400 \
            --epochs 150 \
            --batch_size 32 \
            --patience 15 \
            2>&1 | tee "${LOG_FILE}"
        
        echo " Completed: ${METHOD} seed=${SEED}"
        echo "   Log: ${LOG_FILE}"
    done
done

echo ""
echo "=========================================================="
echo " TRAINING PIPELINE COMPLETED"
echo "=========================================================="
echo ""
echo " Extractors saved in: ./extractors/"
ls -la extractors/*/*/ | grep feature_extractor.keras || true
echo ""
echo "To check results:"
echo "  ls -la extractors/cis/"
echo "  ls -la extractors/pir/"
echo "  ls -la extractors/pir_cis/"
echo "=========================================================="