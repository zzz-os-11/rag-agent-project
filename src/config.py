"""
配置文件 — 集中管理所有环境变量
默认配置为 DeepSeek v4（兼容 OpenAI 格式）
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # ---- LLM（默认 DeepSeek v4） ----
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_BASE_URL: str = os.getenv(
        "OPENAI_BASE_URL", "https://api.deepseek.com/v1"
    )
    OPENAI_MODEL_NAME: str = os.getenv("OPENAI_MODEL_NAME", "deepseek-chat")
    TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.1"))

    # ---- Embedding ----
    # DeepSeek 也有兼容 OpenAI 的 embedding 接口
    # 如果需要，也可以在 .env 里改为本地模型: EMBEDDING_MODEL=local
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002")
    LOCAL_EMBEDDING_MODEL: str = os.getenv(
        "LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"
    )

    # ---- Vector Store ----
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    COLLECTION_NAME: str = "knowledge_base"

    # ---- Chunking ----
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

    # ---- Retrieval ----
    TOP_K: int = int(os.getenv("TOP_K", "5"))
    SPARSE_WEIGHT: float = 0.3
    DENSE_WEIGHT: float = 0.7

    # ---- Hallucination Guard ----
    CONFIDENCE_THRESHOLD: float = 0.65


settings = Settings()
