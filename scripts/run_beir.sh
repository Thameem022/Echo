#!/bin/bash
# Run BEIR experiments end-to-end

set -e

export PYTHONPATH=.

DATASET=${1:-scifact}

echo "Running BEIR experiments on dataset: $DATASET"
python main.py run-beir \
    --dataset "$DATASET" \
    --data_dir data/beir \
    --out_dir "runs/$DATASET" \
    --topk 1000 \
    --alphas 0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 \
    --batch_size 256

echo ""
echo "Done! Results are in runs/$DATASET/"

