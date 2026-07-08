"""
Hybrid Retrieval: Dense + Sparse
=================================
Difficulty 1 core solution for the resume!

Interview explanation:
- Dense Retrieval: Uses embedding vectors to find semantically similar chunks.
  Good at: understanding meaning, synonyms, paraphrases.
  Bad at: exact keyword matching, rare terms.

- Sparse Retrieval (BM25): Traditional keyword-based retrieval.
  Good at: exact term matching, rare/technical terms.
  Bad at: understanding context, synonyms.

- Hybrid: Combine scores from both methods with weighted sum.
  Best of both worlds!

Why it matters (for interview):
Single retrieval method often fails in production. For example:
- User asks "How to reset password?" - dense retrieval catches this
- User asks "What's the error code E1002?" - BM25 catches the exact code
- Together they cover more scenarios.
"""
from typing import List
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from src.config import settings
from src.vector_store.store import VectorStore


class BM25Retriever:
    """Sparse retrieval using BM25 algorithm (keyword-based)."""
    def __init__(self):
        self.corpus = []
        self.doc_map = []  # maps index -> Document
        self.bm25 = None

    def build_index(self, documents: List[Document]):
        """Build BM25 index from a list of documents."""
        self.doc_map = documents
        self.corpus = [doc.page_content for doc in documents]
        tokenized = [self._tokenize(text) for text in self.corpus]
        self.bm25 = BM25Okapi(tokenized)
        print(f"  BM25 index built with {len(documents)} documents")

    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenizer - lower case + split by whitespace/punctuation."""
        import re
        return re.findall(r"\w+", text.lower())

    def retrieve(self, query: str, k: int = None) -> List[Document]:
        if k is None:
            k = settings.TOP_K
        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        # Get top k indices
        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:k]
        return [self.doc_map[i] for i in top_indices]


class HybridRetriever:
    """
    Combines dense (vector) and sparse (BM25) retrieval.

    How the fusion works:
    1. Get results from both retrievers separately
    2. Use Reciprocal Rank Fusion (RRF): each document gets a score = 1/(rank + k)
       where k is a constant (typically 60)
    3. Documents appearing in BOTH results get boosted ranks
    4. Return the top K combined results

    This is a simple but effective fusion strategy used in production RAG systems.
    """
    def __init__(self):
        self.vector_store = VectorStore()
        self.bm25_retriever = BM25Retriever()
        self.bm25_index_built = False

    def build_bm25_index(self, docs: List[Document]):
        self.bm25_retriever.build_index(docs)
        self.bm25_index_built = True

    def retrieve(self, query: str, k: int = None) -> List[Document]:
        if k is None:
            k = settings.TOP_K

        # Dense retrieval
        dense_docs = self.vector_store.similarity_search(query, k=k * 2)

        # Sparse retrieval (if index is built)
        sparse_docs = []
        if self.bm25_index_built:
            sparse_docs = self.bm25_retriever.retrieve(query, k=k * 2)

        # RRF fusion
        return self._reciprocal_rank_fusion(
            [dense_docs, sparse_docs],
            weights=[settings.DENSE_WEIGHT, settings.SPARSE_WEIGHT],
            k=k,
        )

    def _reciprocal_rank_fusion(
        self, result_lists: List[List[Document]], weights: List[float], k: int
    ) -> List[Document]:
        """RRF: RRF_score = sum( weight / (rank + 60) ) for each doc in all lists."""
        from collections import defaultdict

        RRF_CONST = 60
        scores = defaultdict(float)

        for rank_list, weight in zip(result_lists, weights):
            for rank, doc in enumerate(rank_list):
                # Use content as key for deduplication
                key = doc.page_content[:100]
                scores[key] += weight / (rank + RRF_CONST)
                # Store the doc object too
                if not hasattr(doc, "_rrf_key"):
                    doc._rrf_key = key

        # Sort by score descending
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]

        # Map back to original documents
        seen = set()
        result = []
        for key, _ in ranked:
            if key not in seen:
                seen.add(key)
                for docs in result_lists:
                    for doc in docs:
                        if doc.page_content[:100] == key:
                            result.append(doc)
                            break
                if len(result) >= k:
                    break
        return result
