#!/bin/bash
# =========================================================================
# OPEN-SET EVALUATION PIPELINE
# =========================================================================
# Usage: ./run_openset_pipeline.sh
# =========================================================================

set -euo pipefail

echo "=========================================================="
echo "RFFI OPEN-SET EVALUATION PIPELINE"
echo "=========================================================="
date
echo ""

# Find all trained extractors
EXTRACTORS=$(find extractors -name "feature_extractor.keras" | sort)

if [ -z "$EXTRACTORS" ]; then
    echo " No extractors found in ./extractors/"
    echo "   Please run training first: ./run_training_pipeline.sh"
    exit 1
fi

echo " Found extractors:"
echo "$EXTRACTORS"
echo ""

# Create classifiers directory
mkdir -p classifiers logs

# Evaluate each extractor
for EXTRACTOR in $EXTRACTORS; do
    # Extract method from path
    METHOD=$(echo $EXTRACTOR | cut -d'/' -f2)
    
    echo ""
    echo "=========================================================="
    echo " Evaluating: ${METHOD}"
    echo "   Extractor: ${EXTRACTOR}"
    echo "=========================================================="
    
    LOG_FILE="logs/openset_${METHOD}_$(date +%Y%m%d_%H%M%S).log"
    
    python evaluate_openset.py \
        --extractor "${EXTRACTOR}" \
        --method "${METHOD}" \
        --output_dir "classifiers" \
        --seed 42 \
        2>&1 | tee "${LOG_FILE}"
    
    echo " Completed: ${METHOD}"
    echo "   Log: ${LOG_FILE}"
done

echo ""
echo "=========================================================="
echo " OPEN-SET PIPELINE COMPLETED"
echo "=========================================================="
echo ""
echo " Classifiers saved in: ./classifiers/"
ls -la classifiers/*/*/knn_classifier.pkl 2>/dev/null || true
echo ""
echo "To check results:"
echo "  cat classifiers/*/*/openset_results.json | grep -E 'A_LOS|rogue_auc'"
echo "=========================================================="