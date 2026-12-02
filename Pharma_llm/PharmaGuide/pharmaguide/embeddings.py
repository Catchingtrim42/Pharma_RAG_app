"""Embeddings: Sentence Transformers, with an offline TF-IDF hashing fallback."""
import os
from typing import List

import numpy as np

from .config import EMBEDDING_MODEL


class Embedder:
    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.model = None
        self.name = "hashing-tfidf"
        if os.getenv("PHARMAGUIDE_FORCE_HASHING", "0") != "1":
            try:
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(model_name)
                self.name = model_name
            except Exception:
                self.model = None
        if self.model is None:
            from sklearn.feature_extraction.text import HashingVectorizer

            self._hv = HashingVectorizer(n_features=4096, ngram_range=(1, 2),
                                         alternate_sign=False, norm="l2",
                                         stop_words="english")

    @property
    def is_semantic(self) -> bool:
        return self.model is not None

    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype="float32")
        if self.model is not None:
            v = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(v, dtype="float32")
        return self._hv.transform(texts).toarray().astype("float32")
