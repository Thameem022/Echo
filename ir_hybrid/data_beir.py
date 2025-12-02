"""BEIR dataset loading utilities."""

import os
from pathlib import Path
from typing import Dict, List, Tuple
from beir import util
from beir.datasets.data_loader import GenericDataLoader
import logging

logger = logging.getLogger(__name__)


def download_beir_dataset(dataset: str, data_dir: str = "data/beir") -> Dict[str, str]:
    """
    Download a BEIR dataset.
    
    Args:
        dataset: BEIR dataset name (e.g., 'scifact', 'fiqa', 'trec-covid', 'nfcorpus')
        data_dir: Base directory for BEIR data
        
    Returns:
        Dictionary with paths to corpus, queries, and qrels
    """
    data_path = Path(data_dir)
    dataset_path = data_path / dataset
    
    if dataset_path.exists() and (dataset_path / "corpus.jsonl").exists():
        logger.info(f"Dataset {dataset} already exists at {dataset_path}")
        return {
            "corpus": str(dataset_path / "corpus.jsonl"),
            "queries": str(dataset_path / "queries.jsonl"),
            "qrels": str(dataset_path / "qrels" / "test.tsv")
        }
    
    logger.info(f"Downloading BEIR dataset: {dataset}...")
    
    # Download using BEIR's utility
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"
    out_dir = str(data_path)
    data_path = util.download_and_unzip(url, out_dir)
    
    return {
        "corpus": str(Path(data_path) / "corpus.jsonl"),
        "queries": str(Path(data_path) / "queries.jsonl"),
        "qrels": str(Path(data_path) / "qrels" / "test.tsv")
    }


def load_beir_data(dataset: str, data_dir: str = "data/beir", split: str = "test") -> Tuple[Dict, Dict, Dict]:
    """
    Load BEIR dataset using GenericDataLoader.
    
    Args:
        dataset: BEIR dataset name
        data_dir: Base directory for BEIR data
        split: Split to load ('test' or 'train')
        
    Returns:
        Tuple of (corpus, queries, qrels) dictionaries
    """
    data_path = Path(data_dir) / dataset
    
    # Download if not exists
    if not data_path.exists():
        download_beir_dataset(dataset, data_dir)
    
    # Load using BEIR's loader
    data_path = str(data_path)
    corpus, queries, qrels = GenericDataLoader(data_path).load(split=split)
    
    logger.info(f"Loaded {dataset}: {len(corpus)} docs, {len(queries)} queries, {len(qrels)} qrels")
    
    return corpus, queries, qrels


def prepare_beir_for_lucene(corpus: Dict, output_path: str):
    """
    Convert BEIR corpus to TSV format for Lucene indexing.
    
    Args:
        corpus: BEIR corpus dictionary {docid: {'title': ..., 'text': ...}}
        output_path: Path to write TSV file
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        for docid, doc in corpus.items():
            title = doc.get('title', '')
            text = doc.get('text', '')
            # Combine title and text
            content = f"{title} {text}".strip()
            f.write(f"{docid}\t{content}\n")
    
    logger.info(f"Wrote {len(corpus)} documents to {output_path}")

