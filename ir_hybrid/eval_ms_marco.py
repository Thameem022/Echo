"""MS MARCO evaluation using pytrec_eval."""

import os
from pathlib import Path
from typing import Dict
import numpy as np
import logging

logger = logging.getLogger(__name__)


def evaluate_msmarco(
    run_path: str,
    qrels_path: str,
    metrics: list = None
) -> Dict[str, float]:
    """
    Evaluate MS MARCO run file using pytrec_eval.
    
    Args:
        run_path: Path to TREC run file
        qrels_path: Path to qrels file
        metrics: List of metrics to compute (default: MRR@10, nDCG@10, Recall@100)
        
    Returns:
        Dictionary of metric name to value
    """
    return evaluate_with_pytrec_eval(run_path, qrels_path)


def evaluate_with_pytrec_eval(
    run_path: str,
    qrels_path: str
) -> Dict[str, float]:
    """
    Evaluate using pytrec_eval directly (more reliable).
    
    Args:
        run_path: Path to TREC run file
        qrels_path: Path to qrels file
        
    Returns:
        Dictionary of metric name to value
    """
    import pytrec_eval
    
    # Load qrels
    qrels = {}
    with open(qrels_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 4:
                qid = parts[0]
                docid = parts[2]
                rel = int(parts[3])
                if qid not in qrels:
                    qrels[qid] = {}
                qrels[qid][docid] = rel
    
    # Load run
    run = {}
    with open(run_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 6:
                qid = parts[0]
                docid = parts[2]
                score = float(parts[4])
                if qid not in run:
                    run[qid] = {}
                run[qid][docid] = score
    
    # Evaluate using pytrec_eval
    # pytrec_eval expects a set of metric names
    metrics = {'recip_rank', 'ndcg_cut_10', 'recall_100'}
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, metrics)
    
    eval_results = evaluator.evaluate(run)
    
    # Aggregate over queries
    recip_ranks = []
    ndcg_scores = []
    recall_scores = []
    
    for qid, metrics_dict in eval_results.items():
        recip_ranks.append(metrics_dict.get('recip_rank', 0.0))
        ndcg_scores.append(metrics_dict.get('ndcg_cut_10', 0.0))
        recall_scores.append(metrics_dict.get('recall_100', 0.0))
    
    results = {
        'mrr@10': np.mean(recip_ranks) if recip_ranks else 0.0,
        'ndcg@10': np.mean(ndcg_scores) if ndcg_scores else 0.0,
        'recall@100': np.mean(recall_scores) if recall_scores else 0.0
    }
    
    return results

