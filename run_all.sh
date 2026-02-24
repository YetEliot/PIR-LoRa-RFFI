#!/bin/bash
# =========================================================================
# MASTER SCRIPT: Train + Evaluate all methods
# =========================================================================

set -euo pipefail



echo "=========================================================="
echo "RFFI MASTER PIPELINE - PIR vs CIS"
echo "=========================================================="
date
echo ""

# 1. Training
echo ""
echo " PHASE 1: TRAINING EXTRACTORS"
echo "=========================================================="
./run_training_pipeline.sh --seeds "42 43 44"

# 2. Open-set evaluation
echo ""
echo " PHASE 2: OPEN-SET EVALUATION"
echo "=========================================================="
./run_openset_pipeline.sh

echo ""
echo "=========================================================="
echo " MASTER PIPELINE COMPLETED"
echo "=========================================================="
date