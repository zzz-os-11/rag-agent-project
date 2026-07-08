"""
FastAPI backend for the RAG Agent.
Provides REST API endpoints.

Run with: uvicorn src.main:app --reload
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import tempfile

from src.agent.rag_agent import RAGAgent
from src.document_loader.loader import MultiFormatLoader

app = FastAPI(title="RAG Agent API", version="1.0.0")
agent = RAGAgent()


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    confidence: float
    sources: List[str]


@app.post("/ingest", summary="Upload and index documents")
async def ingest(files: List[UploadFile] = File(...)):
    """Upload one or more documents and add them to the knowledge base."""
    all_docs = []
    for f in files:
        suffix = f.filename[f.filename.rfind("."):] if "." in f.filename else ".txt"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await f.read()
            tmp.write(content)
            tmp_path = tmp.name
        try:
            docs = MultiFormatLoader.load(tmp_path)
            all_docs.extend(docs)
        finally:
            os.unlink(tmp_path)

    if not all_docs:
        raise HTTPException(status_code=400, detail="No documents could be parsed.")

    agent.ingest_documents(all_docs)
    return {"message": f"Indexed {len(all_docs)} document chunks from {len(files)} files."}


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    """Ask a question to the RAG agent."""
    answer, sources, confidence = agent.query(req.question)
    return QueryResponse(
        answer=answer,
        confidence=confidence,
        sources=[s.metadata.get("source", "unknown") for s in sources],
    )


@app.post("/reset")
async def reset():
    """Reset conversation memory."""
    agent.reset_conversation()
    return {"message": "Conversation reset."}


@app.get("/health")
async def health():
    """Health check."""
    return {"status": "ok"}
