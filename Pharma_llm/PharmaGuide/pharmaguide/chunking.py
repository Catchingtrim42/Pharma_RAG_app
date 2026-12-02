"""Chunking with metadata. Each chunk is prefixed with '[Title | Section]' for better retrieval."""
from typing import Dict, List

from .config import CHUNK_OVERLAP, CHUNK_SIZE


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
        return splitter.split_text(text)
    except ImportError:  # minimal fallback
        out, start = [], 0
        while start < len(text):
            out.append(text[start:start + size])
            start += max(1, size - overlap)
        return out


def chunk_segments(segments: List[dict]) -> List[Dict]:
    chunks: List[Dict] = []
    counters: Dict[str, int] = {}
    for seg in segments:
        prefix = ""
        if seg.get("title"):
            tag = seg["title"] + (f" | {seg['section']}" if seg.get("section") else "")
            prefix = f"[{tag}] "
        for part in split_text(seg["text"]):
            part = part.strip()
            if not part:
                continue
            src = seg["source"]
            n = counters.get(src, 0)
            counters[src] = n + 1
            chunks.append({
                "id": f"{src}::{n}", "text": prefix + part, "source": src,
                "location": seg["location"], "page": seg.get("page"),
                "title": seg.get("title"), "section": seg.get("section"),
            })
    return chunks
