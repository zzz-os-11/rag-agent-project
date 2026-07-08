"""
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
            # Multi-modal: extract images from PDF
            try:
                from src.multimodal import extract_images_from_pdf
                doc_id = path.stem.replace(" ", "_")[:20]
                imgs = extract_images_from_pdf(str(path), doc_id)
                if imgs:
                    print(f"  Extracted {len(imgs)} images from {path.name}")
            except Exception as e:
                print(f"  [img] {path.name}: {e}")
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
