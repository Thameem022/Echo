#!/usr/bin/env python3
"""Main CLI entrypoint for hybrid retrieval experiments."""

import argparse
import logging
import sys
from pathlib import Path
from typing import List
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from ir_hybrid.data_ms_marco import (
    download_msmarco_passage,
    build_lucene_index,
    load_queries,
    load_qrels,
    get_searcher
)
from ir_hybrid.data_beir import load_beir_data, prepare_beir_for_lucene
from ir_hybrid.bm25 import search_bm25, write_trec_run as write_bm25_trec
from ir_hybrid.e5 import E5Retriever
from ir_hybrid.hybrid import fuse_results, write_trec_run as write_hybrid_trec
from ir_hybrid.bm25 import read_trec_run
from ir_hybrid.eval_ms_marco import evaluate_with_pytrec_eval
from ir_hybrid.eval_beir import evaluate_beir, trec_run_to_beir_format

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def prep_msmarco(args):
    """Prepare MS MARCO: download and index."""
    logger.info("Preparing MS MARCO Passage dataset...")
    
    data_dir = args.data_dir or "data/msmarco"
    index_dir = args.index_dir or "indexes/msmarco"
    
    # Download
    paths = download_msmarco_passage(data_dir)
    
    # Build index
    index_path = build_lucene_index(paths["corpus"], index_dir)
    logger.info(f"MS MARCO index ready at: {index_path}")


def run_msmarco(args):
    """Run BM25, E5, and hybrid retrieval on MS MARCO."""
    logger.info("Running MS MARCO experiments...")
    
    data_dir = args.data_dir or "data/msmarco"
    index_dir = args.index_dir or "indexes/msmarco"
    out_dir = Path(args.out_dir or "runs/msmarco_dev")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    topk = args.topk
    alphas = args.alphas
    batch_size = args.batch_size
    
    # Load data
    paths = download_msmarco_passage(data_dir)
    queries = load_queries(paths["queries"])
    qrels = load_qrels(paths["qrels"])
    
    logger.info(f"Loaded {len(queries)} queries, {len(qrels)} qrels")
    
    # BM25
    logger.info("Running BM25...")
    index_path = Path(index_dir) / "index"
    searcher = get_searcher(str(index_path))
    bm25_results = search_bm25(searcher, queries, topk=topk)
    bm25_run_path = out_dir / "bm25.trec"
    write_bm25_trec(bm25_results, str(bm25_run_path))
    
    # E5
    logger.info("Running E5...")
    e5 = E5Retriever(batch_size=batch_size)
    
    # Build corpus from index or load from file
    corpus = {}
    corpus_path = Path(data_dir) / "collection.tsv"
    with open(corpus_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                docid = parts[0]
                text = '\t'.join(parts[1:])
                corpus[docid] = text
    
    e5.build_index(corpus)
    e5_results = e5.search(queries, topk=topk)
    e5_run_path = out_dir / "e5.trec"
    e5.write_trec_run(e5_results, str(e5_run_path))
    
    # Hybrid
    logger.info("Running hybrid fusion...")
    metrics_data = []
    
    for alpha in alphas:
        logger.info(f"  α = {alpha:.1f}")
        hybrid_results = fuse_results(bm25_results, e5_results, alpha)
        hybrid_run_path = out_dir / f"hyb_a{alpha:.1f}.trec"
        write_hybrid_trec(hybrid_results, str(hybrid_run_path), alpha)
        
        # Evaluate
        metrics = evaluate_with_pytrec_eval(str(hybrid_run_path), paths["qrels"])
        metrics['method'] = 'hybrid'
        metrics['alpha'] = alpha
        metrics_data.append(metrics)
    
    # Evaluate BM25 and E5
    logger.info("Evaluating BM25...")
    bm25_metrics = evaluate_with_pytrec_eval(str(bm25_run_path), paths["qrels"])
    bm25_metrics['method'] = 'bm25'
    bm25_metrics['alpha'] = None
    metrics_data.append(bm25_metrics)
    
    logger.info("Evaluating E5...")
    e5_metrics = evaluate_with_pytrec_eval(str(e5_run_path), paths["qrels"])
    e5_metrics['method'] = 'e5'
    e5_metrics['alpha'] = None
    metrics_data.append(e5_metrics)
    
    # Save CSV
    df = pd.DataFrame(metrics_data)
    csv_path = out_dir / "metrics_msmarco.csv"
    df.to_csv(csv_path, index=False)
    logger.info(f"Metrics saved to {csv_path}")
    
    # Find best alpha
    hybrid_df = df[df['method'] == 'hybrid']
    if not hybrid_df.empty:
        best_alpha = hybrid_df.loc[hybrid_df['mrr@10'].idxmax(), 'alpha']
        best_mrr = hybrid_df['mrr@10'].max()
        logger.info(f"Best α by MRR@10: {best_alpha:.1f} (MRR@10 = {best_mrr:.4f})")
    
    # Plot
    plot_metrics_vs_alpha(df, out_dir / "metrics_vs_alpha.png", dataset="MS MARCO")
    logger.info(f"Plot saved to {out_dir / 'metrics_vs_alpha.png'}")


def run_beir(args):
    """Run BM25, E5, and hybrid retrieval on BEIR dataset."""
    dataset = args.dataset
    logger.info(f"Running BEIR experiments on {dataset}...")
    
    data_dir = args.data_dir or f"data/beir"
    out_dir = Path(args.out_dir or f"runs/{dataset}")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    topk = args.topk
    alphas = args.alphas
    batch_size = args.batch_size
    
    # Load data
    corpus, queries, qrels = load_beir_data(dataset, data_dir, split="test")
    
    logger.info(f"Loaded {len(corpus)} docs, {len(queries)} queries, {len(qrels)} qrels")
    
    # Prepare corpus for Lucene (if needed)
    corpus_tsv = out_dir / "corpus.tsv"
    if not corpus_tsv.exists():
        prepare_beir_for_lucene(corpus, str(corpus_tsv))
    
    # Build Lucene index
    index_dir = out_dir / "index"
    from ir_hybrid.data_ms_marco import build_lucene_index
    index_path = build_lucene_index(str(corpus_tsv), str(index_dir))
    
    # BM25
    logger.info("Running BM25...")
    searcher = get_searcher(index_path)
    bm25_results = search_bm25(searcher, queries, topk=topk)
    bm25_run_path = out_dir / "bm25.trec"
    write_bm25_trec(bm25_results, str(bm25_run_path))
    
    # E5
    logger.info("Running E5...")
    e5 = E5Retriever(batch_size=batch_size)
    
    # Convert BEIR corpus format to text dict
    corpus_texts = {}
    for docid, doc in corpus.items():
        title = doc.get('title', '')
        text = doc.get('text', '')
        corpus_texts[docid] = f"{title} {text}".strip()
    
    e5.build_index(corpus_texts)
    e5_results = e5.search(queries, topk=topk)
    e5_run_path = out_dir / "e5.trec"
    e5.write_trec_run(e5_results, str(e5_run_path))
    
    # Hybrid
    logger.info("Running hybrid fusion...")
    metrics_data = []
    
    for alpha in alphas:
        logger.info(f"  α = {alpha:.1f}")
        hybrid_results = fuse_results(bm25_results, e5_results, alpha)
        hybrid_run_path = out_dir / f"hyb_a{alpha:.1f}.trec"
        write_hybrid_trec(hybrid_results, str(hybrid_run_path), alpha)
        
        # Evaluate
        hybrid_beir_format = trec_run_to_beir_format(str(hybrid_run_path))
        metrics = evaluate_beir(hybrid_beir_format, qrels)
        metrics['method'] = 'hybrid'
        metrics['alpha'] = alpha
        metrics_data.append(metrics)
    
    # Evaluate BM25 and E5
    logger.info("Evaluating BM25...")
    bm25_beir_format = trec_run_to_beir_format(str(bm25_run_path))
    bm25_metrics = evaluate_beir(bm25_beir_format, qrels)
    bm25_metrics['method'] = 'bm25'
    bm25_metrics['alpha'] = None
    metrics_data.append(bm25_metrics)
    
    logger.info("Evaluating E5...")
    e5_beir_format = trec_run_to_beir_format(str(e5_run_path))
    e5_metrics = evaluate_beir(e5_beir_format, qrels)
    e5_metrics['method'] = 'e5'
    e5_metrics['alpha'] = None
    metrics_data.append(e5_metrics)
    
    # Save CSV
    df = pd.DataFrame(metrics_data)
    csv_path = out_dir / f"metrics_beir_{dataset}.csv"
    df.to_csv(csv_path, index=False)
    logger.info(f"Metrics saved to {csv_path}")
    
    # Find best alpha
    hybrid_df = df[df['method'] == 'hybrid']
    if not hybrid_df.empty and 'ndcg@10' in hybrid_df.columns:
        best_alpha = hybrid_df.loc[hybrid_df['ndcg@10'].idxmax(), 'alpha']
        best_ndcg = hybrid_df['ndcg@10'].max()
        logger.info(f"Best α by nDCG@10: {best_alpha:.1f} (nDCG@10 = {best_ndcg:.4f})")
    
    # Plot
    plot_metrics_vs_alpha(df, out_dir / "metrics_vs_alpha.png", dataset=dataset)
    logger.info(f"Plot saved to {out_dir / 'metrics_vs_alpha.png'}")


def plot_metrics_vs_alpha(df: pd.DataFrame, output_path: Path, dataset: str):
    """Plot metrics vs alpha."""
    hybrid_df = df[df['method'] == 'hybrid'].copy()
    if hybrid_df.empty:
        logger.warning("No hybrid results to plot")
        return
    
    hybrid_df = hybrid_df.sort_values('alpha')
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    if dataset == "MS MARCO":
        # MRR@10
        axes[0].plot(hybrid_df['alpha'], hybrid_df['mrr@10'], 'o-', label='MRR@10')
        axes[0].set_xlabel('α')
        axes[0].set_ylabel('MRR@10')
        axes[0].set_title('MRR@10 vs α')
        axes[0].grid(True)
        axes[0].legend()
        
        # nDCG@10
        axes[1].plot(hybrid_df['alpha'], hybrid_df['ndcg@10'], 's-', label='nDCG@10', color='orange')
        axes[1].set_xlabel('α')
        axes[1].set_ylabel('nDCG@10')
        axes[1].set_title('nDCG@10 vs α')
        axes[1].grid(True)
        axes[1].legend()
    else:
        # nDCG@10
        axes[0].plot(hybrid_df['alpha'], hybrid_df['ndcg@10'], 'o-', label='nDCG@10')
        axes[0].set_xlabel('α')
        axes[0].set_ylabel('nDCG@10')
        axes[0].set_title('nDCG@10 vs α')
        axes[0].grid(True)
        axes[0].legend()
        
        # MRR@10
        axes[1].plot(hybrid_df['alpha'], hybrid_df['mrr@10'], 's-', label='MRR@10', color='orange')
        axes[1].set_xlabel('α')
        axes[1].set_ylabel('MRR@10')
        axes[1].set_title('MRR@10 vs α')
        axes[1].grid(True)
        axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Hybrid retrieval experiments")
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # prep-msmarco
    prep_parser = subparsers.add_parser('prep-msmarco', help='Prepare MS MARCO dataset')
    prep_parser.add_argument('--data_dir', type=str, help='Data directory')
    prep_parser.add_argument('--index_dir', type=str, help='Index directory')
    
    # run-msmarco
    run_msmarco_parser = subparsers.add_parser('run-msmarco', help='Run MS MARCO experiments')
    run_msmarco_parser.add_argument('--data_dir', type=str, help='Data directory')
    run_msmarco_parser.add_argument('--index_dir', type=str, help='Index directory')
    run_msmarco_parser.add_argument('--out_dir', type=str, help='Output directory')
    run_msmarco_parser.add_argument('--topk', type=int, default=1000, help='Top-K retrieval')
    run_msmarco_parser.add_argument('--alphas', type=float, nargs='+', 
                                   default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                                   help='Alpha values for hybrid')
    run_msmarco_parser.add_argument('--batch_size', type=int, default=256, help='Batch size for E5')
    
    # run-beir
    run_beir_parser = subparsers.add_parser('run-beir', help='Run BEIR experiments')
    run_beir_parser.add_argument('--dataset', type=str, required=True,
                                help='BEIR dataset name (e.g., scifact, fiqa, trec-covid, nfcorpus)')
    run_beir_parser.add_argument('--data_dir', type=str, help='Data directory')
    run_beir_parser.add_argument('--out_dir', type=str, help='Output directory')
    run_beir_parser.add_argument('--topk', type=int, default=1000, help='Top-K retrieval')
    run_beir_parser.add_argument('--alphas', type=float, nargs='+',
                                default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                                help='Alpha values for hybrid')
    run_beir_parser.add_argument('--batch_size', type=int, default=256, help='Batch size for E5')
    
    args = parser.parse_args()
    
    if args.command == 'prep-msmarco':
        prep_msmarco(args)
    elif args.command == 'run-msmarco':
        run_msmarco(args)
    elif args.command == 'run-beir':
        run_beir(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()

