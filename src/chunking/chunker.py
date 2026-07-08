"""
Adaptive Chunking Strategy
=================================
Key Interview Point (��点1):
- Why chunk? LLMs have limited context windows, and smaller chunks improve retrieval precision.
- What is RecursiveCharacterTextSplitter? It recursively splits on different separators
  (\n\n -> \n -> . -> space) to keep semantically related text together.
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
            separators=["\n## ", "\n# ", "\n\n", "\n", ".", " ", ""],
        ),
        ".txt": RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ".", "?", "!", " ", ""],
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
