"""Persistent vector store (FAISS inner-product index, numpy fallback)."""
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from .config import INDEX_DIR
from .embeddings import Embedder

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None


class VectorStore:
    def __init__(self, embedder: Embedder, index_dir: Path = INDEX_DIR):
        self.embedder = embedder
        self.dir = Path(index_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.chunks: List[Dict] = []
        self.emb = np.zeros((0, 0), dtype="float32")
        self._index = None

    # ---- index management
    def _rebuild(self):
        self._index = None
        if faiss is not None and len(self.chunks):
            self._index = faiss.IndexFlatIP(self.emb.shape[1])
            self._index.add(self.emb)

    def add(self, chunks: List[Dict]):
        if not chunks:
            return
        vecs = self.embedder.encode([c["text"] for c in chunks])
        self.emb = vecs if len(self.chunks) == 0 else np.vstack([self.emb, vecs])
        self.chunks.extend(chunks)
        self._rebuild()
        self.save()

    def remove_source(self, source: str):
        keep = [i for i, c in enumerate(self.chunks) if c["source"] != source]
        if len(keep) == len(self.chunks):
            return
        self.chunks = [self.chunks[i] for i in keep]
        self.emb = self.emb[keep] if keep else np.zeros((0, 0), dtype="float32")
        self._rebuild()
        self.save()

    def sources(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for c in self.chunks:
            out[c["source"]] = out.get(c["source"], 0) + 1
        return out

    # ---- search
    def similarities(self, query: str) -> np.ndarray:
        if not self.chunks:
            return np.zeros(0, dtype="float32")
        q = self.embedder.encode([query])
        return (self.emb @ q[0]).astype("float32")

    def search(self, query: str, k: int = 20):
        """Return [(chunk_index, cosine)] best-first."""
        if not self.chunks:
            return []
        k = min(k, len(self.chunks))
        q = self.embedder.encode([query])
        if self._index is not None:
            scores, idx = self._index.search(q, k)
            return [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]
        sims = self.emb @ q[0]
        order = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in order]

    # ---- persistence
    def save(self):
        (self.dir / "chunks.json").write_text(json.dumps(self.chunks), encoding="utf-8")
        np.save(self.dir / "embeddings.npy", self.emb)
        (self.dir / "meta.json").write_text(json.dumps({"embedder": self.embedder.name}))

    def load(self):
        cp, ep, mp = self.dir / "chunks.json", self.dir / "embeddings.npy", self.dir / "meta.json"
        if not cp.exists():
            return
        self.chunks = json.loads(cp.read_text(encoding="utf-8"))
        saved = json.loads(mp.read_text()).get("embedder") if mp.exists() else None
        if ep.exists() and saved == self.embedder.name:
            self.emb = np.load(ep)
        else:  # embedding backend changed -> re-embed
            self.emb = self.embedder.encode([c["text"] for c in self.chunks])
            self.save()
        self._rebuild()
