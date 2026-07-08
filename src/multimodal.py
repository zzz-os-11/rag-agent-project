"""Multi-modal support - image extraction and handling"""
import os, hashlib
from pathlib import Path
from PIL import Image
import fitz  # PyMuPDF

# Directory to store extracted images
IMAGE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "data", "extracted_images"
)
os.makedirs(IMAGE_DIR, exist_ok=True)


def extract_images_from_pdf(pdf_path: str, doc_id: str = "") -> list:
    """
    Extract all images from a PDF, save to disk, return metadata list.
    Each item: {"path": ..., "page": ..., "width": ..., "height": ...}
    """
    images = []
    pdf = fitz.open(pdf_path)
    for page_num in range(len(pdf)):
        page = pdf[page_num]
        image_list = page.get_images()
        for img_idx, img in enumerate(image_list):
            xref = img[0]
            base = pdf.extract_image(xref)
            img_bytes = base["image"]
            img_ext = base["ext"]
            if img_ext.lower() not in ("png", "jpg", "jpeg"):
                continue
            img_hash = hashlib.md5(img_bytes).hexdigest()[:12]
            filename = f"img_{doc_id}_p{page_num+1}_{img_idx+1}_{img_hash}.{img_ext}"
            filepath = os.path.join(IMAGE_DIR, filename)
            with open(filepath, "wb") as f:
                f.write(img_bytes)
            images.append({
                "path": filepath,
                "page": page_num + 1,
                "index": img_idx + 1,
                "width": base["width"],
                "height": base["height"],
            })
    pdf.close()
    return images


def get_relative_image_path(abs_path: str) -> str:
    """Convert absolute path to relative (for UI display)."""
    base = os.path.dirname(os.path.dirname(__file__))
    return os.path.relpath(abs_path, base)
