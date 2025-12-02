"""Hybrid retrieval combining BM25 and E5 with z-score normalization."""

import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import logging

from ir_hybrid.bm25 import read_trec_run

logger = logging.getLogger(__name__)


def z_score_normalize(scores: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    """
    Apply z-score normalization to scores.
    
    Args:
        scores: Array of scores
        epsilon: Small value to avoid division by zero
        
    Returns:
        Normalized scores
    """
    mean = np.mean(scores)
    std = np.std(scores)
    if std < epsilon:
        return np.zeros_like(scores)
    return (scores - mean) / (std + epsilon)


def fuse_results(
    bm25_results: Dict[str, List[Tuple[str, float]]],
    e5_results: Dict[str, List[Tuple[str, float]]],
    alpha: float
) -> Dict[str, List[Tuple[str, float]]]:
    """
    Fuse BM25 and E5 results using z-score normalization and linear combination.
    
    Args:
        bm25_results: Dictionary mapping qid to list of (docid, score) tuples
        e5_results: Dictionary mapping qid to list of (docid, score) tuples
        alpha: Weight for BM25 (1-alpha for E5)
        
    Returns:
        Dictionary mapping qid to list of (docid, hybrid_score) tuples
    """
    hybrid_results = {}
    
    for qid in set(bm25_results.keys()) | set(e5_results.keys()):
        # Get candidate sets
        bm25_hits = {docid: score for docid, score in bm25_results.get(qid, [])}
        e5_hits = {docid: score for docid, score in e5_results.get(qid, [])}
        
        # Union of candidates
        candidate_docids = set(bm25_hits.keys()) | set(e5_hits.keys())
        
        if not candidate_docids:
            hybrid_results[qid] = []
            continue
        
        # Build score arrays aligned to candidates
        bm25_scores = np.array([bm25_hits.get(docid, 0.0) for docid in candidate_docids])
        e5_scores = np.array([e5_hits.get(docid, 0.0) for docid in candidate_docids])
        
        # Z-score normalize per method
        bm25_z = z_score_normalize(bm25_scores)
        e5_z = z_score_normalize(e5_scores)
        
        # Linear combination
        hybrid_scores = alpha * bm25_z + (1 - alpha) * e5_z
        
        # Create result list
        docid_list = list(candidate_docids)
        hybrid_hits = [(docid_list[i], float(hybrid_scores[i])) for i in range(len(docid_list))]
        hybrid_hits.sort(key=lambda x: x[1], reverse=True)
        
        hybrid_results[qid] = hybrid_hits
    
    return hybrid_results


def write_trec_run(
    results: Dict[str, List[Tuple[str, float]]],
    output_path: str,
    alpha: float
):
    """
    Write hybrid results to TREC run format.
    
    Args:
        results: Dictionary mapping qid to list of (docid, score) tuples
        output_path: Path to write TREC run file
        alpha: Alpha value for run tag
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    tag = f"HYB-a{alpha:.1f}"
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for qid, hits in results.items():
            for rank, (docid, score) in enumerate(hits, start=1):
                f.write(f"{qid}\tQ0\t{docid}\t{rank}\t{score:.6f}\t{tag}\n")
    
    logger.info(f"Wrote hybrid TREC run (α={alpha}) to {output_path}")

