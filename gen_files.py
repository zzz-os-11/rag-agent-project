import os

BASE = r"D:\codex\codex2\rag-agent-project"

def write(path, text):
    full = os.path.join(BASE, path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        f.write(text)
    print("  OK: " + path)

# ============ 1. CONFIG ============
print("=== [1/10] Config ===")
write("src/config.py", '''"""
Config - centralized settings from .env
"""
import os
from dotenv import load_dotenv
load_dotenv()

class Settings:
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    OPENAI_MODEL_NAME: str = os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini")
    TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.1"))
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    COLLECTION_NAME: str = "knowledge_base"
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))
    TOP_K: int = int(os.getenv("TOP_K", "5"))
    SPARSE_WEIGHT: float = 0.3
    DENSE_WEIGHT: float = 0.7
    CONFIDENCE_THRESHOLD: float = 0.65

settings = Settings()
''')

write(".env.example", '''# OpenAI
OPENAI_API_KEY=sk-your-key-here
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL_NAME=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
TEMPERATURE=0.1

# ChromaDB
CHROMA_PERSIST_DIR=./chroma_db

# Chunking
CHUNK_SIZE=512
CHUNK_OVERLAP=50

# Retrieval
TOP_K=5
SPARSE_WEIGHT=0.3
DENSE_WEIGHT=0.7

# Hallucination Guard
CONFIDENCE_THRESHOLD=0.65
''')

# ============ 2. DOCUMENT LOADER ============
print("=== [2/10] Document Loader ===")
write("src/document_loader/loader.py", '''"""
Multi-format document loader (PDF, DOCX, MD, TXT)
LangChain provides many built-in loaders for different formats.
"""
from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyMuPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    UnstructuredWordDocumentLoader,
)

class MultiFormatLoader:
    """Auto-selects the right loader based on file extension."""
    SUPPORTED_EXTS = {".pdf", ".docx", ".md", ".txt"}

    @staticmethod
    def load(file_path: str) -> List[Document]:
        path = Path(file_path)
        ext = path.suffix.lower()
        if ext == ".pdf":
            loader = PyMuPDFLoader(str(path))
        elif ext == ".docx":
            loader = UnstructuredWordDocumentLoader(str(path))
        elif ext == ".md":
            loader = UnstructuredMarkdownLoader(str(path))
        elif ext == ".txt":
            loader = TextLoader(str(path), encoding="utf-8")
        else:
            raise ValueError(f"Unsupported file type: {ext}")
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = path.name
            doc.metadata["file_type"] = ext
        return docs

    @staticmethod
    def load_directory(dir_path: str) -> List[Document]:
        """Batch load all supported files in a directory."""
        all_docs = []
        for f in Path(dir_path).rglob("*"):
            if f.suffix.lower() in MultiFormatLoader.SUPPORTED_EXTS:
                try:
                    docs = MultiFormatLoader.load(str(f))
                    all_docs.extend(docs)
                    print(f"  Loaded: {f.name}")
                except Exception as e:
                    print(f"  SKIP: {f.name} - {e}")
        return all_docs
''')

# ============ 3. CHUNKER ============
print("=== [3/10] Chunker (Adaptive Chunking - Difficulty 1) ===")
write("src/chunking/chunker.py", '''"""
Adaptive Chunking Strategy
=================================
Key Interview Point (��点1):
- Why chunk? LLMs have limited context windows, and smaller chunks improve retrieval precision.
- What is RecursiveCharacterTextSplitter? It recursively splits on different separators
  (\\n\\n -> \\n -> . -> space) to keep semantically related text together.
- Why adaptive? Different documents (PDF, code, markdown) have different structures.
  Fixed-size chunks break semantic boundaries (e.g., splitting a table in half).

Strategy:
  - Use RecursiveCharacterTextSplitter with separators tuned for Chinese + English mixed text
  - For code/markdown: preserve code blocks and headers
  - Add overlap to avoid cutting off important context at chunk boundaries
"""
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import settings


def create_chunks(documents: List[Document]) -> List[Document]:
    """
    Adaptive chunking that adjusts parameters based on document type.

    How it works (interview-ready explanation):
    1. Takes raw documents from the loader
    2. Splits each document into smaller chunks using RecursiveCharacterTextSplitter
    3. The splitter first tries to split at double newlines (paragraphs),
       then single newlines, then periods, then spaces - preserving semantics
    4. Overlap helps maintain continuity between chunks (e.g., a sentence
       that spans two chunks still has context from the previous chunk)
    """
    # For markdown/code: use smaller chunks, preserve structure
    # For plain text: use standard chunking
    chunk_map = {
        ".md": RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\\n## ", "\\n# ", "\\n\\n", "\\n", ".", " ", ""],
        ),
        ".txt": RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\\n\\n", "\\n", ".", "?", "!", " ", ""],
        ),
    }

    all_chunks = []
    for doc in documents:
        ext = doc.metadata.get("file_type", ".txt")
        splitter = chunk_map.get(ext, chunk_map[".txt"])
        chunks = splitter.split_documents([doc])
        # Preserve source metadata across all chunks
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = f"{doc.metadata['source']}#{i}"
        all_chunks.extend(chunks)

    print(f"  Chunked {len(documents)} docs -> {len(all_chunks)} chunks")
    return all_chunks
''')

# ============ 4. EMBEDDING & VECTOR STORE ============
print("=== [4/10] Embedding + Vector Store ===")
write("src/embedding/embedder.py", '''"""
Embedding layer - converts text chunks into vector representations.

Interview point: What is an embedding?
- An embedding is a dense vector (list of floats) that captures the semantic meaning of text.
- Similar texts have similar vectors (close in vector space).
- text-embedding-3-small creates 1536-dimensional vectors.
- Why not use the LLM directly? Embedding is MUCH cheaper and faster,
  and optimized specifically for similarity search.
"""
from langchain_openai import OpenAIEmbeddings
from src.config import settings

def get_embedding_model():
    return OpenAIEmbeddings(
        model=settings.EMBEDDING_MODEL,
        openai_api_key=settings.OPENAI_API_KEY,
        openai_api_base=settings.OPENAI_BASE_URL,
    )
''')

write("src/vector_store/store.py", '''"""
Vector Store - ChromaDB wrapper

Interview point: What is a vector database?
- Traditional databases (MySQL) search by exact keyword match.
- Vector databases search by semantic similarity.
- ChromaDB is a lightweight, open-source vector DB that runs locally.
- It stores: (text_chunk, embedding_vector, metadata)
- When you query, it finds the TOP_K most similar vectors using cosine similarity.

Why ChromaDB for this project?
- No separate server needed (embeddable)
- Good for prototyping and small-to-medium scale knowledge bases
- LangChain has a first-class ChromaDB integration
"""
from typing import List
from langchain_core.documents import Document
from langchain_chroma import Chroma
from src.config import settings
from src.embedding.embedder import get_embedding_model


class VectorStore:
    def __init__(self):
        embedding = get_embedding_model()
        self.db = Chroma(
            collection_name=settings.COLLECTION_NAME,
            embedding_function=embedding,
            persist_directory=settings.CHROMA_PERSIST_DIR,
        )

    def add_documents(self, documents: List[Document]):
        """Add documents to the vector store."""
        self.db.add_documents(documents)

    def similarity_search(self, query: str, k: int = None) -> List[Document]:
        """Basic dense retrieval - finds chunks by semantic similarity."""
        if k is None:
            k = settings.TOP_K
        return self.db.similarity_search(query, k=k)

    def similarity_search_with_score(self, query: str, k: int = None):
        """Returns (document, score) pairs. Lower score = more similar."""
        if k is None:
            k = settings.TOP_K
        return self.db.similarity_search_with_relevance_scores(query, k=k)

    def count(self) -> int:
        return self.db._collection.count()
''')

# ============ 5. HYBRID RETRIEVER ============
print("=== [5/10] Hybrid Retriever (Difficulty 1 core) ===")
write("src/retrieval/hybrid_retriever.py", '''"""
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
        return re.findall(r"\\w+", text.lower())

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
''')

print("Part 1 done - config, loader, chunker, embedding, vector store, hybrid retriever")
