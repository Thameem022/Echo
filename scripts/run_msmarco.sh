#!/bin/bash
# Run MS MARCO experiments end-to-end

set -e

export PYTHONPATH=.

echo "Step 1: Preparing MS MARCO dataset..."
python main.py prep-msmarco --data_dir data/msmarco --index_dir indexes/msmarco

echo ""
echo "Step 2: Running MS MARCO experiments..."
python main.py run-msmarco \
    --data_dir data/msmarco \
    --index_dir indexes/msmarco \
    --out_dir runs/msmarco_dev \
    --topk 1000 \
    --alphas 0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 \
    --batch_size 256

echo ""
echo "Done! Results are in runs/msmarco_dev/"

