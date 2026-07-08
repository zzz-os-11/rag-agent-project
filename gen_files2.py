import os

BASE = r"D:\codex\codex2\rag-agent-project"

def write(path, text):
    full = os.path.join(BASE, path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        f.write(text)
    print("  OK: " + path)

# ============ 6. MEMORY (Difficulty 2) ============
print("=== [6/10] Memory - Dual Layer (Difficulty 2) ===")
write("src/memory/memory_manager.py", '''"""
Dual-Layer Memory Management (��点2)
======================================
Interview explanation:

Why do we need memory?
Without memory, every question is treated independently. The agent can't remember
what was said 2 turns ago. For example:
  User: "What is the refund policy?"
  Agent: [explains refund policy]
  User: "What about holiday returns?"  <-- Agent doesn't know we're still talking about refunds!

Solution: Two-layer memory system

Layer 1 - Short-term Memory (Sliding Window):
  - Stores the most recent N exchanges (e.g., last 5 Q&A pairs)
  - Implementation: ConversationBufferWindowMemory
  - Pro: Simple, fast, low token cost
  - Con: Old context is dropped permanently

Layer 2 - Long-term Memory (Summary Compression):
  - Periodically summarizes old conversations into a condensed form
  - Implementation: ConversationSummaryMemory with LLM-generated summaries
  - Pro: Retains key information without unbounded token growth
  - Con: May lose details during summarization

Combined approach:
  - Short-term keeps the immediate context for coherent multi-turn dialogue
  - Long-term preserves key facts from earlier in the conversation
  - Together they solve the "long conversation context loss" problem
"""
from typing import List, Dict, Any
from langchain.memory import ConversationBufferWindowMemory
from langchain.memory import ConversationSummaryMemory
from langchain_openai import ChatOpenAI
from src.config import settings


class ConversationMemory:
    """
    Dual-layer memory combining short-term buffer and long-term summary.

    The LLM receives:
      [Long-term Summary (compressed)]
      [Recent History (last N turns)]
      [Current User Query]
    """

    def __init__(self, window_size: int = 5):
        self.llm = ChatOpenAI(
            model=settings.OPENAI_MODEL_NAME,
            temperature=0,
            openai_api_key=settings.OPENAI_API_KEY,
            openai_api_base=settings.OPENAI_BASE_URL,
        )

        # Layer 1: Short-term - remembers last N exchanges
        self.short_term = ConversationBufferWindowMemory(
            k=window_size,
            return_messages=True,
            memory_key="chat_history",
        )

        # Layer 2: Long-term - compresses old conversation into summaries
        self.long_term = ConversationSummaryMemory(
            llm=self.llm,
            return_messages=True,
            memory_key="summary",
        )

        self.turn_count = 0
        self.summarize_interval = 6  # Summarize every 6 turns

    def add_turn(self, user_query: str, ai_response: str):
        """Record one Q&A turn into both memory layers."""
        self.short_term.save_context(
            {"input": user_query}, {"output": ai_response}
        )
        self.long_term.save_context(
            {"input": user_query}, {"output": ai_response}
        )
        self.turn_count += 1

    def get_context(self) -> str:
        """
        Build the complete context string for the LLM prompt.

        Structure:
        1. Long-term summary (if available)
        2. Recent short-term history
        """
        parts = []

        # 1. Long-term summary
        if self.long_term.load_memory_variables({}).get("summary"):
            summary = self.long_term.load_memory_variables({})["summary"]
            if isinstance(summary, list):
                summary = summary[-1].content if summary else ""
            if summary:
                parts.append(f"[Conversation Summary]:\\n{summary}")

        # 2. Short-term history
        history = self.short_term.load_memory_variables({}).get("chat_history", [])
        if history:
            history_str = "\\n".join(
                [f"{'User' if m.type == 'human' else 'Assistant'}: {m.content}"
                 for m in history]
            )
            parts.append(f"[Recent History]:\\n{history_str}")

        return "\\n\\n".join(parts)

    def clear(self):
        """Reset both memory layers."""
        self.short_term.clear()
        self.long_term.clear()
        self.turn_count = 0
''')

# ============ 7. AGENT + HALLUCINATION GUARD (Difficulty 3) ============
print("=== [7/10] RAG Agent + Hallucination Guard (Difficulty 3) ===")
write("src/agent/rag_agent.py", '''"""
RAG Agent with Hallucination Suppression (难点3)
==================================================

Interview explanation:

What is the RAG workflow?
  1. User asks a question
  2. Retrieve relevant chunks from knowledge base (hybrid retrieval)
  3. Inject chunks into the LLM prompt as context
  4. LLM generates answer based ONLY on the provided context
  5. Return answer with citations

What is hallucination?
  - LLMs sometimes generate plausible-sounding but incorrect information
  - In RAG, hallucination = answer that is NOT supported by the retrieved context
  - This is dangerous in enterprise settings (wrong policy, incorrect data)

How we suppress hallucination (three-layer defense):

  Layer 1: Prompt Engineering
    - Explicitly instruct the LLM: "Only answer based on the provided context"
    - "If the context doesn't contain the answer, say 'I cannot find this information'"
    - This is the simplest and most important defense

  Layer 2: Confidence Check
    - After generation, check if the retrieved chunks actually contain relevant info
    - If the similarity score is below threshold, the context may not be relevant
    - In that case, trigger a fallback action instead of guessing

  Layer 3: Citation Enforcement
    - Force the LLM to cite which document(s) support each claim
    - This makes answers verifiable and reduces made-up content
    - Human reviewers can quickly validate citations
"""
from typing import List, Optional, Tuple
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from src.config import settings
from src.retrieval.hybrid_retriever import HybridRetriever
from src.memory.memory_manager import ConversationMemory


# System prompt with anti-hallucination instructions
SYSTEM_PROMPT = """You are a helpful AI assistant with access to a knowledge base.
Follow these rules STRICTLY:

1. ONLY answer based on the provided "Context" below.
2. If the context does NOT contain the answer, say:
   "I cannot find this information in the knowledge base."
3. ALWAYS cite the source document name for each claim using [Source: filename].
4. If you are unsure, be honest and say you're not sure.
5. Do NOT make up or infer information that isn't in the context.
6. Answer in the same language as the user's question."""


def build_rag_prompt(query: str, context_docs: List[Document], memory_context: str = "") -> str:
    """Build the full prompt with context, memory, and query."""
    context_parts = []
    for i, doc in enumerate(context_docs):
        source = doc.metadata.get("source", "unknown")
        context_parts.append(f"[Document {i+1}] (from {source}):\\n{doc.page_content}")

    context_str = "\\n\\n---\\n\\n".join(context_parts)

    prompt = f"""{SYSTEM_PROMPT}

=== Context ===
{context_str}

=== Conversation Memory ===
{memory_context}

=== User Question ===
{query}

=== Your Response (with citations) ===
"""
    return prompt


class RAGAgent:
    """Main RAG Agent that orchestrates retrieval, generation, and safety checks."""

    def __init__(self):
        self.llm = ChatOpenAI(
            model=settings.OPENAI_MODEL_NAME,
            temperature=settings.TEMPERATURE,
            openai_api_key=settings.OPENAI_API_KEY,
            openai_api_base=settings.OPENAI_BASE_URL,
        )
        self.hybrid_retriever = HybridRetriever()
        self.memory = ConversationMemory(window_size=5)

    def ingest_documents(self, docs: List[Document]):
        """Add documents to both vector store and BM25 index."""
        from src.chunking.chunker import create_chunks
        from src.vector_store.store import VectorStore

        # Step 1: Chunk
        chunks = create_chunks(docs)

        # Step 2: Add to vector store
        store = VectorStore()
        store.add_documents(chunks)
        print(f"  Added {len(chunks)} chunks to vector store. Total: {store.count()}")

        # Step 3: Build BM25 index for hybrid retrieval
        self.hybrid_retriever.build_bm25_index(chunks)

    def query(self, user_query: str) -> Tuple[str, List[Document], float]:
        """
        Full RAG query pipeline:
        1. Retrieve relevant context
        2. Check confidence
        3. Build prompt with memory
        4. Generate answer
        5. Update memory
        6. Return answer with citations
        """
        # Step 1: Hybrid retrieval
        retrieved_docs = self.hybrid_retriever.retrieve(user_query)

        # Step 2: Confidence check (hallucination guard)
        confidence = self._check_confidence(user_query, retrieved_docs)
        if confidence < settings.CONFIDENCE_THRESHOLD:
            # Low confidence - fallback response
            fallback = ("I cannot find sufficient information to answer this question "
                        "in the knowledge base. Please rephrase or provide more details.")
            return fallback, retrieved_docs, confidence

        # Step 3: Get memory context
        memory_ctx = self.memory.get_context()

        # Step 4: Build prompt and generate
        prompt = build_rag_prompt(user_query, retrieved_docs, memory_ctx)
        response = self.llm.invoke(prompt)

        # Step 5: Update memory
        self.memory.add_turn(user_query, response.content)

        # Step 6: Return
        return response.content, retrieved_docs, confidence

    def _check_confidence(self, query: str, docs: List[Document]) -> float:
        """
        Confidence check: how relevant are the retrieved documents?
        Uses the average similarity score from vector search.
        
        If retrieved docs have low similarity, the context might not contain
        the answer, so we should not let the LLM guess.
        """
        from src.vector_store.store import VectorStore
        store = VectorStore()
        results = store.similarity_search_with_score(query, k=len(docs))
        if not results:
            return 0.0
        # Convert scores: Chroma returns distance (0 = identical), so we invert
        # Typical range: 0.0 (identical) to 2.0 (completely different)
        # We normalize to 0-1 where 1 = high confidence
        scores = [max(0, 1.0 - score / 2.0) for _, score in results]
        avg_score = sum(scores) / len(scores)
        return avg_score

    def reset_conversation(self):
        """Clear conversation memory."""
        self.memory.clear()
''')

# ============ 8. STREAMLIT UI ============
print("=== [8/10] Streamlit UI ===")
write("src/ui/app.py", '''"""
Streamlit UI for the RAG Agent - simple chat interface

Run with: streamlit run src/ui/app.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import streamlit as st
from src.agent.rag_agent import RAGAgent
from src.document_loader.loader import MultiFormatLoader


def init_session():
    if "agent" not in st.session_state:
        st.session_state.agent = RAGAgent()
        st.session_state.messages = []
        st.session_state.kb_loaded = False


def main():
    st.set_page_config(page_title="RAG Knowledge Agent", layout="wide")
    st.title("📚 Multi-modal RAG Agent")
    st.caption("Upload documents and ask questions. The agent retrieves relevant context and answers with citations.")

    init_session()
    agent = st.session_state.agent

    # Sidebar: Document upload
    with st.sidebar:
        st.header("📁 Knowledge Base")

        # Option 1: Upload files
        uploaded_files = st.file_uploader(
            "Upload documents",
            type=["pdf", "docx", "md", "txt"],
            accept_multiple_files=True,
        )

        # Option 2: Load from data directory
        data_path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "sample_docs")
        if os.path.exists(data_path):
            st.caption(f"Or place files in: data/sample_docs/")

        if st.button("📥 Load & Index Documents", type="primary"):
            with st.spinner("Loading and indexing documents..."):
                docs = []
                # From uploaded files
                if uploaded_files:
                    for f in uploaded_files:
                        import tempfile
                        with tempfile.NamedTemporaryFile(delete=False, suffix=f.name) as tmp:
                            tmp.write(f.getvalue())
                            tmp_path = tmp.name
                        try:
                            loaded = MultiFormatLoader.load(tmp_path)
                            docs.extend(loaded)
                            st.success(f"Loaded: {f.name}")
                        finally:
                            os.unlink(tmp_path)

                # From local data directory
                if os.path.exists(data_path):
                    local_docs = MultiFormatLoader.load_directory(data_path)
                    docs.extend(local_docs)

                if docs:
                    agent.ingest_documents(docs)
                    st.session_state.kb_loaded = True
                    st.success(f"Indexed {len(docs)} document chunks!")
                else:
                    st.warning("No documents found to load.")

        if st.session_state.kb_loaded:
            st.info("✅ Knowledge base is loaded and ready.")
            if st.button("🔄 Reset Conversation"):
                agent.reset_conversation()
                st.session_state.messages = []
                st.success("Conversation reset!")

    # Main chat area
    chat_container = st.container()

    with chat_container:
        # Display chat history
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if "sources" in msg:
                    with st.expander("📎 Retrieved Sources"):
                        for i, s in enumerate(msg["sources"]):
                            src = s.metadata.get("source", "unknown")
                            st.text(f"[{i+1}] {src}")
                            st.caption(s.page_content[:200] + "...")

    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        if not st.session_state.kb_loaded:
            st.warning("Please load documents first!")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response, sources, confidence = agent.query(prompt)
                    st.markdown(response)

                    # Show confidence
                    st.caption(f"Confidence: {confidence:.2%}")
                    if confidence < 0.5:
                        st.warning("⚠ Low confidence - consider rephrasing or adding more documents.")

                    if sources:
                        with st.expander("📎 Source Documents"):
                            for i, s in enumerate(sources):
                                src = s.metadata.get("source", "unknown")
                                st.write(f"**[{i+1}] {src}**")
                                st.caption(s.page_content[:300])

            st.session_state.messages.append({
                "role": "assistant",
                "content": response,
                "sources": sources,
            })


if __name__ == "__main__":
    main()
''')

# ============ 9. FASTAPI BACKEND ============
print("=== [9/10] FastAPI Backend ===")
write("src/main.py", '''"""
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
''')

# ============ 10. MAIN ENTRY + INGEST SCRIPT ============
print("=== [10/10] Ingest script + requirements.txt ===")
write("ingest.py", '''"""
Standalone script to ingest documents from data/sample_docs/ into the vector store.

Usage: python ingest.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.document_loader.loader import MultiFormatLoader
from src.agent.rag_agent import RAGAgent


def main():
    data_dir = os.path.join(os.path.dirname(__file__), "data", "sample_docs")

    if not os.path.exists(data_dir):
        print(f"Creating sample_docs directory: {data_dir}")
        os.makedirs(data_dir)
        print("Please add your documents to data/sample_docs/ and run again.")
        return

    print(f"Loading documents from: {data_dir}")
    docs = MultiFormatLoader.load_directory(data_dir)

    if not docs:
        print("No documents found. Add some files to data/sample_docs/ and try again.")
        return

    print(f"Loaded {len(docs)} document chunks. Now indexing...")
    agent = RAGAgent()
    agent.ingest_documents(docs)
    print("Done! All documents indexed and ready.")
    print("")
    print("Start the UI: streamlit run src/ui/app.py")
    print("Start the API: uvicorn src.main:app --reload")


if __name__ == "__main__":
    main()
''')

print("All files created successfully!")
print("")
print("Project structure:")
print("  rag-agent-project/")
print("  ├── src/")
print("  │   ├── config.py")
print("  │   ├── main.py (FastAPI)")
print("  │   ├── document_loader/loader.py")
print("  │   ├── chunking/chunker.py")
print("  │   ├── embedding/embedder.py")
print("  │   ├── vector_store/store.py")
print("  │   ├── retrieval/hybrid_retriever.py")
print("  │   ├── memory/memory_manager.py")
print("  │   ├── agent/rag_agent.py")
print("  │   └── ui/app.py (Streamlit)")
print("  ├── data/sample_docs/")
print("  ├── ingest.py")
print("  ├── .env.example")
print("  └── requirements.txt")
