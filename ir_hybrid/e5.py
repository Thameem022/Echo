"""E5 neural retrieval using Sentence-Transformers and FAISS."""

import os
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import torch
from sentence_transformers import SentenceTransformer
import faiss
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)


class E5Retriever:
    """E5 neural retriever with FAISS index."""
    
    def __init__(
        self,
        model_name: str = "intfloat/e5-base-v2",
        device: Optional[str] = None,
        batch_size: int = 256
    ):
        """
        Initialize E5 retriever.
        
        Args:
            model_name: HuggingFace model name
            device: Device to use ('cuda' or 'cpu')
            batch_size: Batch size for encoding
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.device = device
        self.batch_size = batch_size
        logger.info(f"Loading E5 model: {model_name} on {device}")
        self.model = SentenceTransformer(model_name, device=device)
        self.index = None
        self.docids = None
    
    def build_index(
        self,
        corpus: Dict[str, str],
        normalize: bool = True
    ):
        """
        Build FAISS index from corpus.
        
        Args:
            corpus: Dictionary mapping docid to text
            normalize: Whether to L2-normalize embeddings
        """
        logger.info(f"Building FAISS index for {len(corpus)} documents...")
        
        docids = list(corpus.keys())
        texts = [corpus[docid] for docid in docids]
        
        # Encode documents in batches
        embeddings = []
        for i in tqdm(range(0, len(texts), self.batch_size), desc="Encoding documents"):
            batch = texts[i:i + self.batch_size]
            # E5 models expect input with prefix "passage: " for documents
            batch_prefixed = [f"passage: {text}" for text in batch]
            batch_emb = self.model.encode(
                batch_prefixed,
                batch_size=len(batch),
                show_progress_bar=False,
                convert_to_numpy=True
            )
            if normalize:
                # L2 normalize for cosine similarity via inner product
                batch_emb = batch_emb / np.linalg.norm(batch_emb, axis=1, keepdims=True)
            embeddings.append(batch_emb)
        
        embeddings = np.vstack(embeddings).astype('float32')
        dim = embeddings.shape[1]
        
        # Create FAISS index (IndexFlatIP for inner product = cosine with normalized vectors)
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        self.docids = docids
        
        logger.info(f"FAISS index built: {len(docids)} documents, dimension {dim}")
    
    def search(
        self,
        queries: Dict[str, str],
        topk: int = 1000
    ) -> Dict[str, List[Tuple[str, float]]]:
        """
        Search queries against the index.
        
        Args:
            queries: Dictionary mapping qid to query text
            topk: Number of top results to retrieve
            
        Returns:
            Dictionary mapping qid to list of (docid, score) tuples
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        logger.info(f"Searching {len(queries)} queries...")
        
        qids = list(queries.keys())
        query_texts = [queries[qid] for qid in qids]
        
        # Encode queries in batches
        query_embeddings = []
        for i in tqdm(range(0, len(query_texts), self.batch_size), desc="Encoding queries"):
            batch = query_texts[i:i + self.batch_size]
            # E5 models expect input with prefix "query: " for queries
            batch_prefixed = [f"query: {text}" for text in batch]
            batch_emb = self.model.encode(
                batch_prefixed,
                batch_size=len(batch),
                show_progress_bar=False,
                convert_to_numpy=True
            )
            # L2 normalize
            batch_emb = batch_emb / np.linalg.norm(batch_emb, axis=1, keepdims=True)
            query_embeddings.append(batch_emb)
        
        query_embeddings = np.vstack(query_embeddings).astype('float32')
        
        # Search
        results = {}
        for i, qid in enumerate(qids):
            query_emb = query_embeddings[i:i+1]
            scores, indices = self.index.search(query_emb, topk)
            
            hits = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(self.docids):
                    docid = self.docids[idx]
                    hits.append((docid, float(score)))
            
            results[qid] = hits
        
        logger.info(f"E5 search completed for {len(results)} queries")
        return results
    
    def write_trec_run(
        self,
        results: Dict[str, List[Tuple[str, float]]],
        output_path: str
    ):
        """Write results to TREC run format."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for qid, hits in results.items():
                for rank, (docid, score) in enumerate(hits, start=1):
                    f.write(f"{qid}\tQ0\t{docid}\t{rank}\t{score:.6f}\tE5\n")
        
        logger.info(f"Wrote TREC run to {output_path}")

