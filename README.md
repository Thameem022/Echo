# Hybrid Retrieval System: BM25 + E5

A clean, fully-runnable repository for hybrid retrieval experiments combining lexical (BM25) and neural (E5) retrieval methods on **MS MARCO Passage** and **BEIR** datasets.

## Overview

This system implements:
- **BM25** retrieval using Pyserini/Lucene
- **E5** neural retrieval using Sentence-Transformers and FAISS
- **Hybrid fusion** with z-score normalization and linear combination: `Hybrid(q,p) = α·bm25_z + (1−α)·e5_z`

## Installation

### Prerequisites

- **Python 3.10-3.12** (required - Python 3.13+ may have compatibility issues with `onnxruntime` and `pyserini`)
- Java 11+ (required for Pyserini/Lucene)

**Important:** If you're using Python 3.13 or 3.14, you'll need to use Python 3.10-3.12 instead. You can check your Python version with `python3 --version`.

### Setup

1. Clone the repository:
```bash
git clone <repo-url>
cd Echo
```

2. Create a virtual environment with Python 3.10-3.12:
```bash
# If you have multiple Python versions, specify the correct one:
python3.12 -m venv venv  # or python3.11, python3.10
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r env/requirements.txt
```

**Note:** If you encounter `onnxruntime` installation errors, ensure you're using Python 3.10-3.12. The `onnxruntime` package (required by Pyserini) doesn't yet support Python 3.13+ on all platforms.

**Note:** If you encounter FAISS installation issues, ensure you have the correct version:
- For CPU-only: `pip install faiss-cpu`
- For GPU support: `pip install faiss-gpu` (requires CUDA)

4. Download NLTK data (if needed):
```bash
python -c "import nltk; nltk.download('punkt')"
```

## Quick Start

### MS MARCO Passage

**Important:** MS MARCO blob storage URLs are no longer publicly accessible. You need to download the data manually first:

1. **Download MS MARCO data manually:**
   - Visit: https://microsoft.github.io/msmarco/
   - Download the passage collection, dev queries, and dev qrels
   - Place them in `data/msmarco/` with these names:
     - `collection.tsv` (corpus)
     - `queries.dev.small.tsv` (queries)
     - `qrels.dev.small.tsv` (qrels)

2. **Prepare the dataset and build index:**
```bash
python main.py prep-msmarco --data_dir data/msmarco --index_dir indexes/msmarco
```

2. **Run experiments:**
```bash
python main.py run-msmarco \
    --data_dir data/msmarco \
    --index_dir indexes/msmarco \
    --out_dir runs/msmarco_dev \
    --topk 1000 \
    --alphas 0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 \
    --batch_size 256
```

Or use the shell script:
```bash
export PYTHONPATH=.
./scripts/run_msmarco.sh
```

### BEIR Datasets

Run experiments on any BEIR dataset (e.g., `scifact`, `fiqa`, `trec-covid`, `nfcorpus`):

```bash
python main.py run-beir \
    --dataset scifact \
    --data_dir data/beir \
    --out_dir runs/scifact \
    --topk 1000 \
    --alphas 0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 \
    --batch_size 256
```

Or use the shell script:
```bash
export PYTHONPATH=.
./scripts/run_beir.sh scifact
```

## Outputs

After running experiments, you'll find:

### TREC Run Files
- `bm25.trec` - BM25 retrieval results
- `e5.trec` - E5 neural retrieval results
- `hyb_a0.0.trec`, `hyb_a0.1.trec`, ... - Hybrid results for each α value

### Metrics CSV
- **MS MARCO:** `metrics_msmarco.csv` with columns: `method`, `alpha`, `mrr@10`, `ndcg@10`, `recall@100`
- **BEIR:** `metrics_beir_<dataset>.csv` with columns: `method`, `alpha`, `ndcg@10`, `ndcg@100`, `map@10`, `map@100`, `mrr@10`, `recall@10`, `recall@100`

### Plots
- `metrics_vs_alpha.png` - Visualization of metrics vs α values

### Example Metrics Table

| method | alpha | mrr@10 | ndcg@10 | recall@100 |
|--------|-------|--------|---------|------------|
| bm25   | None  | 0.187  | 0.195   | 0.857      |
| e5     | None  | 0.312  | 0.328   | 0.923      |
| hybrid | 0.0   | 0.312  | 0.328   | 0.923      |
| hybrid | 0.1   | 0.318  | 0.334   | 0.931      |
| hybrid | 0.2   | 0.324  | 0.340   | 0.938      |
| ...    | ...   | ...    | ...     | ...        |
| hybrid | 1.0   | 0.187  | 0.195   | 0.857      |

## CLI Reference

### Commands

#### `prep-msmarco`
Prepare MS MARCO Passage dataset: download corpus, queries, qrels, and build Lucene index.

**Options:**
- `--data_dir`: Data directory (default: `data/msmarco`)
- `--index_dir`: Index directory (default: `indexes/msmarco`)

#### `run-msmarco`
Run BM25, E5, and hybrid retrieval experiments on MS MARCO.

**Options:**
- `--data_dir`: Data directory (default: `data/msmarco`)
- `--index_dir`: Index directory (default: `indexes/msmarco`)
- `--out_dir`: Output directory (default: `runs/msmarco_dev`)
- `--topk`: Top-K retrieval (default: `1000`)
- `--alphas`: Alpha values for hybrid (default: `0.0 0.1 ... 1.0`)
- `--batch_size`: Batch size for E5 encoding (default: `256`)

#### `run-beir`
Run experiments on a BEIR dataset.

**Options:**
- `--dataset`: BEIR dataset name (required, e.g., `scifact`, `fiqa`, `trec-covid`, `nfcorpus`)
- `--data_dir`: Data directory (default: `data/beir`)
- `--out_dir`: Output directory (default: `runs/<dataset>`)
- `--topk`: Top-K retrieval (default: `1000`)
- `--alphas`: Alpha values for hybrid (default: `0.0 0.1 ... 1.0`)
- `--batch_size`: Batch size for E5 encoding (default: `256`)

## Implementation Details

### BM25 Retrieval
- Uses Pyserini/Lucene with tuned parameters: `k1=0.82`, `b=0.68`
- Index built with `--storePositions --storeDocvectors --storeRaw`

### E5 Neural Retrieval
- Model: `intfloat/e5-base-v2` via Sentence-Transformers
- Embeddings are L2-normalized
- FAISS `IndexFlatIP` for cosine similarity (via inner product on normalized vectors)
- Query prefix: `"query: "`, Document prefix: `"passage: "`

### Hybrid Fusion
- Candidate set: union of BM25@K and E5@K (default K=1000)
- Per-query z-score normalization of BM25 and E5 scores over candidates
- Linear combination: `hybrid = α * bm25_z + (1-α) * e5_z`

### Evaluation
- **MS MARCO:** MRR@10, nDCG@10, Recall@100 (using `pytrec_eval`)
- **BEIR:** nDCG@10/100, MAP@10/100, MRR@10, Recall@10/100 (using BEIR evaluator)

## Project Structure

```
Echo/
├── env/
│   └── requirements.txt          # Python dependencies
├── ir_hybrid/
│   ├── __init__.py
│   ├── data_ms_marco.py          # MS MARCO data loading & indexing
│   ├── data_beir.py              # BEIR data loading
│   ├── bm25.py                   # BM25 retrieval
│   ├── e5.py                     # E5 neural retrieval
│   ├── hybrid.py                 # Hybrid fusion
│   ├── eval_ms_marco.py          # MS MARCO evaluation
│   └── eval_beir.py              # BEIR evaluation
├── scripts/
│   ├── run_msmarco.sh            # MS MARCO pipeline script
│   └── run_beir.sh               # BEIR pipeline script
├── main.py                       # CLI entrypoint
└── README.md                     # This file
```

## Troubleshooting

### Python Version Issues
- **Problem:** `ERROR: No matching distribution found for onnxruntime>=1.8.1`
- **Solution:** You're likely using Python 3.13+. Switch to Python 3.10-3.12:
  ```bash
  # Check your Python version
  python3 --version
  # If it's 3.13+, create a new venv with Python 3.12:
  python3.12 -m venv venv
  source venv/bin/activate
  pip install -r env/requirements.txt
  ```

### FAISS Installation Issues
- **Problem:** `ImportError: No module named 'faiss'`
- **Solution:** Install `faiss-cpu` explicitly: `pip install faiss-cpu==1.7.4`

### Java/Pyserini Issues
- **Problem:** `java.lang.RuntimeException` or Lucene errors
- **Solution:** Ensure Java 11+ is installed: `java -version`

### Memory Issues
- **Problem:** Out of memory when encoding documents
- **Solution:** Reduce `--batch_size` (e.g., `--batch_size 128`)

### MS MARCO Download Issues
- **Problem:** Download fails or is slow
- **Solution:** The script uses `wget`. Ensure you have internet connection. For manual download, see [MS MARCO website](https://microsoft.github.io/msmarco/).

### BEIR Download Issues
- **Problem:** BEIR dataset download fails
- **Solution:** BEIR datasets are downloaded automatically. Check internet connection and disk space.

## Acceptance Tests

The following commands should complete successfully:

1. **MS MARCO preparation:**
```bash
python main.py prep-msmarco
```
Expected: Creates Lucene index directory.

2. **MS MARCO experiments:**
```bash
python main.py run-msmarco --alphas 0.0 0.1 0.2 --topk 1000 --out_dir runs/msmarco_dev
```
Expected:
- Produces `runs/msmarco_dev/{bm25.trec,e5.trec,hyb_a0.0.trec,...}`
- Writes `metrics_msmarco.csv` and `metrics_vs_alpha.png`
- Console prints best α by MRR@10

3. **BEIR experiments:**
```bash
python main.py run-beir --dataset scifact --alphas 0.0 0.1 0.2 --topk 1000 --out_dir runs/scifact
```
Expected:
- Produces TREC runs + `metrics_beir_scifact.csv` + plot

## License

See LICENSE file.

## Citation

If you use this code, please cite:
- BM25: [Robertson & Zaragoza (2009)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_relevance.pdf)
- E5: [Wang et al. (2022)](https://arxiv.org/abs/2212.03533)
- BEIR: [Thakur et al. (2021)](https://arxiv.org/abs/2104.08663)
