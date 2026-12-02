"""Hybrid retriever: dense (semantic) + BM25 (keyword) fused with Reciprocal Rank Fusion.

Includes an evidence gate for hallucination control: if the question names specific
terms (e.g. a drug) that do not occur anywhere in the corpus, nothing is returned.
"""
import re
from typing import Dict, List

import numpy as np
from rank_bm25 import BM25Okapi

from .config import DENSE_MIN, RRF_K, TOP_K, W_BM25, W_DENSE
from .vectorstore import VectorStore


def stem(tok: str) -> str:
    if len(tok) > 3 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


STOP = set("""a an the of for to in on at by with and or is are was were be been what which who whom how why when where
does do did can could should would will may might it its this that these those there their them they i me my we you your
about from as into than then so if not no any some tell give please explain describe""".split())

# Words common in drug questions that don't identify a *specific* subject.
GENERIC = {stem(w) for w in """side effect adverse reaction use used uses indication dose dosage drug medicine medication
common serious mechanism action class interaction contraindication contraindicated precaution warning work works treat
treatment treated tablet patient patients safe risk profile compare difference differences between versus main
important know information""".split()}


# Light intent expansion: map question phrasing to the section names used in monographs.
INTENT_EXPANSION = [
    (r"\bused for\b|\buses\b|\bindicat|\bwhat is .* for\b|\btreat", "indications"),
    (r"side effect|adverse|reaction|toxicit", "adverse effects"),
    (r"mechanism|how does .* work|mode of action", "mechanism of action"),
    (r"\bclass\b|categor|belong", "drug class"),
    (r"contraindicat|should not be (used|given|taken)|avoid", "contraindications"),
    (r"interact", "interactions"),
    (r"cautio|precaution|monitor|careful", "precautions"),
]

# Suffixes typical of drug names; used to catch questions about a drug that has no monograph.
DRUG_SUFFIXES = ("pril", "sartan", "statin", "cillin", "mycin", "azole", "olol", "dipine", "profen", "prazole",
                 "tidine", "parin", "cycline", "floxacin", "zepam", "oxetine", "formin", "gliptin", "mab",
                 "nib", "vir", "in")


def expand_query(query: str) -> str:
    q = query.lower()
    extra = [terms for pat, terms in INTENT_EXPANSION if re.search(pat, q)]
    return query + (" " + " ".join(extra) if extra else "")


def tokenize(text: str) -> List[str]:
    toks = re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text.lower())
    return [stem(t) for t in toks if t not in STOP]


class HybridRetriever:
    def __init__(self, store: VectorStore):
        self.store = store
        self.bm25 = None
        self.vocab = set()
        self.refresh()

    def refresh(self):
        self.titles = {stem(t.lower()) for c in self.store.chunks for t in [c.get("title")] if t}
        docs = [tokenize(c["text"]) for c in self.store.chunks]
        # tokens from untitled sources (e.g. PDF pages) – a drug mentioned there counts as documented
        self.untitled_vocab = {t for c, d in zip(self.store.chunks, docs) if not c.get("title") for t in d}
        self.vocab = {t for d in docs for t in d}
        self.bm25 = BM25Okapi(docs) if docs else None

    def specific_terms(self, query: str) -> List[str]:
        return [t for t in tokenize(query) if t not in GENERIC]

    def names_unknown_drug(self, query: str) -> bool:
        """Heuristic: the question has a drug-like word, names no known monograph, but monographs exist."""
        if not self.titles:
            return False
        toks = self.specific_terms(query)
        if any(t in self.titles for t in toks):
            return False
        return any(len(t) >= 6 and t.endswith(DRUG_SUFFIXES) and t not in self.untitled_vocab for t in toks)

    def has_evidence_terms(self, query: str) -> bool:
        spec = self.specific_terms(query)
        return bool(spec) and any(t in self.vocab for t in spec) and not self.names_unknown_drug(query)

    def search(self, query: str, k: int = TOP_K, pool: int = 20) -> List[Dict]:
        if not self.store.chunks or self.bm25 is None or not self.has_evidence_terms(query):
            return []
        # Boost the subject (e.g. the drug name) over generic section words added by intent expansion.
        subject = " ".join(self.specific_terms(query) * 2)
        query = expand_query(query) + " " + subject
        dense = self.store.search(query, pool)
        dense_rank = {i: r for r, (i, _) in enumerate(dense)}
        cos = self.store.similarities(query)

        bm = np.asarray(self.bm25.get_scores(tokenize(query)), dtype="float32")
        bm_top = [int(i) for i in np.argsort(-bm)[:pool] if bm[i] > 0]
        bm_rank = {i: r for r, i in enumerate(bm_top)}
        bm_max = float(bm.max()) if bm.size and bm.max() > 0 else 1.0

        fused: Dict[int, float] = {}
        for i, r in dense_rank.items():
            fused[i] = fused.get(i, 0.0) + W_DENSE / (RRF_K + r + 1)
        for i, r in bm_rank.items():
            fused[i] = fused.get(i, 0.0) + W_BM25 / (RRF_K + r + 1)

        hits = []
        for i, score in sorted(fused.items(), key=lambda x: -x[1]):
            if cos[i] < DENSE_MIN and bm[i] <= 0:
                continue
            hit = dict(self.store.chunks[i])
            hit.update(score=round(score, 5), dense=round(float(cos[i]), 3),
                       bm25=round(float(bm[i] / bm_max), 3))
            hits.append(hit)
            if len(hits) >= k:
                break
        return hits
