"""BEIR evaluation using BEIR's evaluator."""

from typing import Dict
from beir.retrieval.evaluation import EvaluateRetrieval
import logging

logger = logging.getLogger(__name__)


def evaluate_beir(
    run_results: Dict[str, Dict[str, float]],
    qrels: Dict[str, Dict[str, int]],
    metrics: list = None
) -> Dict[str, float]:
    """
    Evaluate BEIR retrieval results.
    
    Args:
        run_results: Dictionary mapping qid to {docid: score}
        qrels: Dictionary mapping qid to {docid: relevance}
        metrics: List of metrics to compute
        
    Returns:
        Dictionary of metric name to value
    """
    if metrics is None:
        metrics = ['ndcg@10', 'ndcg@100', 'map@10', 'map@100', 'mrr@10', 'recall@10', 'recall@100']
    
    # Use BEIR's evaluator
    evaluator = EvaluateRetrieval()
    
    # BEIR evaluator expects metrics as a list, returns dict with metric names
    # Map our metric names to BEIR's expected format
    beir_metrics = []
    for metric in metrics:
        # BEIR uses uppercase with @ symbol
        beir_metric = metric.replace('ndcg', 'NDCG').replace('map', 'MAP').replace('mrr', 'MRR').replace('recall', 'Recall')
        beir_metrics.append(beir_metric)
    
    # Evaluate
    try:
        results = evaluator.evaluate(qrels, run_results, beir_metrics)
    except Exception as e:
        logger.warning(f"BEIR evaluator failed with metrics {beir_metrics}, trying default: {e}")
        # Try with default metrics
        results = evaluator.evaluate(qrels, run_results, ['NDCG@10', 'MRR@10'])
    
    # Extract metric values - BEIR returns dict with uppercase keys
    metric_values = {}
    metric_map = {
        'ndcg@10': ['NDCG@10', 'ndcg@10'],
        'ndcg@100': ['NDCG@100', 'ndcg@100'],
        'map@10': ['MAP@10', 'map@10'],
        'map@100': ['MAP@100', 'map@100'],
        'mrr@10': ['MRR@10', 'mrr@10'],
        'recall@10': ['Recall@10', 'recall@10'],
        'recall@100': ['Recall@100', 'recall@100']
    }
    
    for metric in metrics:
        found = False
        for alt_name in metric_map.get(metric, [metric]):
            if alt_name in results:
                metric_values[metric] = results[alt_name]
                found = True
                break
        if not found:
            metric_values[metric] = 0.0
            logger.warning(f"Metric {metric} not found in results. Available: {list(results.keys())}")
    
    return metric_values


def trec_run_to_beir_format(run_path: str) -> Dict[str, Dict[str, float]]:
    """
    Convert TREC run file to BEIR format.
    
    Args:
        run_path: Path to TREC run file
        
    Returns:
        Dictionary mapping qid to {docid: score}
    """
    results = {}
    with open(run_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 6:
                qid = parts[0]
                docid = parts[2]
                score = float(parts[4])
                if qid not in results:
                    results[qid] = {}
                results[qid][docid] = score
    
    return results

