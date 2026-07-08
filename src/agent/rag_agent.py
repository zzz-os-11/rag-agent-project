"""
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
        context_parts.append(f"[Document {i+1}] (from {source}):\n{doc.page_content}")

    context_str = "\n\n---\n\n".join(context_parts)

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
