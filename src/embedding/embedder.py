"""
Embedding layer - local HuggingFace / remote API

EMBEDDING_MODEL=local         : local model (default)
EMBEDDING_MODEL=<model_name>  : remote API (OpenAI/DeepSeek)

First time use, pre-download the model:
  python -c "from sentence_transformers import SentenceTransformer;
  SentenceTransformer('BAAI/bge-small-zh-v1.5')"
"""
import sys
from src.config import settings

def get_embedding_model():
    m = settings.EMBEDDING_MODEL
    if m == 'local':
        return _get_local()
    return _get_remote(m)

def _get_remote(model):
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model=model, openai_api_key=settings.OPENAI_API_KEY, openai_api_base=settings.OPENAI_BASE_URL)

def _get_local():
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name=settings.LOCAL_EMBEDDING_MODEL, model_kwargs={'device': 'cpu'}, encode_kwargs={'normalize_embeddings': True})
    except Exception as e:
        print('='*60)
        print('[ERROR] Local embedding model failed to load:')
        print(e)
        print()
        print('Pre-download the model first:')
        print('  python -c "from sentence_transformers import SentenceTransformer;')
        print('  SentenceTransformer(\'' + settings.LOCAL_EMBEDDING_MODEL + '\')')
        print()
        print('='*60)
        sys.exit(1)
