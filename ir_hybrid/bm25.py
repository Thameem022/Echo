"""BM25 retrieval using Pyserini/Lucene."""

import os
from pathlib import Path
from typing import Dict, List, Tuple
from pyserini.search.lucene import LuceneSearcher
import logging

logger = logging.getLogger(__name__)


def search_bm25(
    searcher: LuceneSearcher,
    queries: Dict[str, str],
    topk: int = 1000,
    k1: float = 0.82,
    b: float = 0.68
) -> Dict[str, List[Tuple[str, float]]]:
    """
    Run BM25 search for all queries.
    
    Args:
        searcher: LuceneSearcher instance
        queries: Dictionary mapping qid to query text
        topk: Number of top results to retrieve
        k1: BM25 k1 parameter
        b: BM25 b parameter
        
    Returns:
        Dictionary mapping qid to list of (docid, score) tuples
    """
    searcher.set_bm25(k1=k1, b=b)
    
    results = {}
    for qid, query in queries.items():
        hits = searcher.search(query, k=topk)
        results[qid] = [(hit.docid, hit.score) for hit in hits]
        if len(results) % 100 == 0:
            logger.info(f"Processed {len(results)} queries...")
    
    logger.info(f"BM25 search completed for {len(results)} queries")
    return results


def write_trec_run(
    results: Dict[str, List[Tuple[str, float]]],
    output_path: str,
    run_name: str = "BM25"
):
    """
    Write results to TREC run format.
    
    Format: qid Q0 docid rank score tag
    
    Args:
        results: Dictionary mapping qid to list of (docid, score) tuples
        output_path: Path to write TREC run file
        run_name: Run tag name
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for qid, hits in results.items():
            for rank, (docid, score) in enumerate(hits, start=1):
                f.write(f"{qid}\tQ0\t{docid}\t{rank}\t{score:.6f}\t{run_name}\n")
    
    logger.info(f"Wrote TREC run to {output_path}")


def read_trec_run(run_path: str) -> Dict[str, List[Tuple[str, float]]]:
    """
    Read a TREC run file.
    
    Args:
        run_path: Path to TREC run file
        
    Returns:
        Dictionary mapping qid to list of (docid, score) tuples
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
                    results[qid] = []
                results[qid].append((docid, score))
    
    # Sort by score descending
    for qid in results:
        results[qid].sort(key=lambda x: x[1], reverse=True)
    
    return results

