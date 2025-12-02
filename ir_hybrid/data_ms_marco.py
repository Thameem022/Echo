"""MS MARCO Passage dataset loading and indexing utilities."""

import os
import json
import urllib.request
import tarfile
from pathlib import Path
from typing import Dict, List, Tuple
from pyserini.search.lucene import LuceneSearcher
from pyserini.index.lucene import LuceneIndexer
import logging

logger = logging.getLogger(__name__)


def download_msmarco_passage(data_dir: str = "data/msmarco") -> Dict[str, str]:
    """
    Download MS MARCO passage corpus, queries, and qrels.
    
    Note: MS MARCO blob storage URLs are no longer publicly accessible.
    This function checks if files exist and provides instructions if they don't.
    
    Returns:
        Dictionary with paths to corpus, queries, and qrels
    """
    
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    
    corpus_path = data_path / "collection.tsv"
    queries_path = data_path / "queries.dev.small.tsv"
    qrels_path = data_path / "qrels.dev.small.tsv"
    
    # Check if files exist, if not provide instructions
    missing_files = []
    if not corpus_path.exists():
        missing_files.append("collection.tsv")
    if not queries_path.exists():
        missing_files.append("queries.dev.small.tsv")
    if not qrels_path.exists():
        missing_files.append("qrels.dev.small.tsv")
    
    if missing_files:
        logger.error("MS MARCO files not found. Please download manually:")
        logger.error("1. Visit: https://microsoft.github.io/msmarco/")
        logger.error("2. Download the following files to {}:".format(data_path))
        for f in missing_files:
            logger.error(f"   - {f}")
        logger.error("")
        logger.error("Or use the HuggingFace datasets library:")
        logger.error("  from datasets import load_dataset")
        logger.error("  # Then manually process and save to the expected paths")
        logger.error("")
        logger.error("Expected file locations:")
        logger.error(f"  Corpus: {corpus_path}")
        logger.error(f"  Queries: {queries_path}")
        logger.error(f"  Qrels: {qrels_path}")
        raise FileNotFoundError(f"MS MARCO files not found: {', '.join(missing_files)}")
    
    logger.info("MS MARCO files found, proceeding...")
    
    return {
        "corpus": str(corpus_path),
        "queries": str(queries_path),
        "qrels": str(qrels_path)
    }


def build_lucene_index(corpus_path: str, index_dir: str) -> str:
    """
    Build a Lucene index from MS MARCO passage corpus.
    
    Args:
        corpus_path: Path to collection.tsv file
        index_dir: Directory to store the index
        
    Returns:
        Path to the index directory
    """
    index_path = Path(index_dir) / "index"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    
    if index_path.exists() and (index_path / "segments_1").exists():
        logger.info(f"Index already exists at {index_path}")
        return str(index_path)
    
    logger.info(f"Building Lucene index from {corpus_path}...")
    
    # Use Pyserini's indexer
    # Note: BM25 parameters (k1, b) are set on the searcher, not the indexer
    indexer = LuceneIndexer(str(index_path))
    
    # Read corpus and index
    doc_count = 0
    with open(corpus_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                docid = parts[0]
                text = '\t'.join(parts[1:])
                # Use add_doc_dict with id and contents fields
                doc_dict = {'id': docid, 'contents': text}
                indexer.add_doc_dict(doc_dict)
                doc_count += 1
                if doc_count % 100000 == 0:
                    logger.info(f"Indexed {doc_count} documents...")
    
    indexer.close()
    logger.info(f"Index built at {index_path} with {doc_count} documents")
    return str(index_path)


def load_queries(queries_path: str) -> Dict[str, str]:
    """
    Load queries from MS MARCO format.
    
    Args:
        queries_path: Path to queries file (TSV: qid\tquery)
        
    Returns:
        Dictionary mapping qid to query text
    """
    queries = {}
    with open(queries_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                qid = parts[0]
                query = '\t'.join(parts[1:])
                queries[qid] = query
    return queries


def load_qrels(qrels_path: str) -> Dict[str, Dict[str, int]]:
    """
    Load qrels from MS MARCO format.
    
    Args:
        qrels_path: Path to qrels file (TSV: qid\t0\tdocid\trelevance)
        
    Returns:
        Dictionary mapping qid to {docid: relevance}
    """
    qrels = {}
    with open(qrels_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 4:
                qid = parts[0]
                docid = parts[2]
                relevance = int(parts[3])
                if qid not in qrels:
                    qrels[qid] = {}
                qrels[qid][docid] = relevance
    return qrels


def get_searcher(index_path: str) -> LuceneSearcher:
    """Get a Lucene searcher for the index."""
    return LuceneSearcher(index_path)

