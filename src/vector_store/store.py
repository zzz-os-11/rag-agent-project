"""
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
