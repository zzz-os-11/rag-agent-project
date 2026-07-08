"""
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
