"""RAG pipeline: ask (with memory + citations), drug profile, drug comparison."""
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional

from .chunking import chunk_segments
from .config import DB_PATH, INDEX_DIR, SAMPLE_DIR, SUPPORTED_EXTENSIONS, TOP_K, UPLOAD_DIR
from .db import Database
from .embeddings import Embedder
from .ingest import load_document
from .llm import GeminiLLM, LLMError
from .retriever import HybridRetriever
from .vectorstore import VectorStore

NOT_FOUND = "I couldn't find this in the uploaded documents."

SAFETY_MESSAGE = (
    "PharmaGuide is an **educational** tool. It can't give personal dosing, diagnosis, or treatment "
    "decisions. Please ask a pharmacist or prescriber about your situation. I can explain what the "
    "reference documents say about a medicine in general — try rephrasing as a general question."
)

_UNSAFE = [
    r"\bhow (much|many)\b.*\b(should|can|do) i (take|use|give|have)\b",
    r"\bwhat (dose|dosage)\b.*\b(should|for me|my|i)\b",
    r"\bshould i (take|stop|start|increase|decrease|switch|skip)\b",
    r"\bcan i (take|stop|combine|mix)\b.*\b(my|with my)\b",
    r"\b(diagnose|diagnosis for)\b",
    r"\bprescribe (me|for me)\b",
    r"\b(my|for my) (child|son|daughter|baby|wife|husband|mother|father|kid)\b.*\b(dose|take|give)\b",
]

SYSTEM = f"""You are PharmaGuide, an educational pharmacy knowledge assistant for pharmacy students and professionals.
Rules:
1. Answer ONLY from the numbered context passages. Never use outside knowledge, even if you know the answer.
2. If the context does not contain the answer, reply exactly: "{NOT_FOUND}"
3. Cite every claim with the passage tag, e.g. [S1] or [S2][S3].
4. Educational use only. Do not diagnose, give individualized dosing, or make treatment decisions; refer such requests to a pharmacist or prescriber.
5. Be concise. Use short markdown sections or bullets when it helps."""

PROFILE_FIELDS = {
    "Drug class": ["class"],
    "Mechanism of action": ["mechanism"],
    "Indications": ["indication", "use"],
    "Common & serious adverse effects": ["adverse", "side"],
    "Contraindications": ["contraindic"],
    "Precautions": ["precaution", "warning"],
    "Interactions": ["interaction"],
}


def _make_sources(hits: List[Dict], start: int = 1) -> List[Dict]:
    return [{"id": f"S{start + i}", "source": h["source"], "location": h["location"],
             "snippet": h["text"], "dense": h.get("dense"), "bm25": h.get("bm25")}
            for i, h in enumerate(hits)]


def _context(sources: List[Dict]) -> str:
    return "\n\n".join(f"[{s['id']}] ({s['source']}, {s['location']})\n{s['snippet']}" for s in sources)


def _strip_prefix(text: str) -> str:
    return re.sub(r"^\[[^\]]+\]\s*", "", text)


class PharmaGuide:
    def __init__(self, index_dir: Path = INDEX_DIR, db_path: Path = DB_PATH, upload_dir: Path = UPLOAD_DIR):
        self.upload_dir = Path(upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = Embedder()
        self.store = VectorStore(self.embedder, index_dir)
        self.store.load()
        self.retriever = HybridRetriever(self.store)
        self.llm = GeminiLLM()
        self.db = Database(db_path)
        self.top_k = TOP_K

    # ------------------------------------------------------------------ documents
    def ingest(self, path) -> int:
        path = Path(path)
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {path.suffix}")
        self.store.remove_source(path.name)  # re-ingest replaces old version
        chunks = chunk_segments(load_document(path))
        self.store.add(chunks)
        self.retriever.refresh()
        self.db.upsert_document(path.name, len(chunks))
        return len(chunks)

    def ingest_samples(self) -> Dict[str, int]:
        return {p.name: self.ingest(p) for p in sorted(SAMPLE_DIR.iterdir())
                if p.suffix.lower() in SUPPORTED_EXTENSIONS}

    def save_upload(self, name: str, data: bytes) -> Path:
        dest = self.upload_dir / Path(name).name
        dest.write_bytes(data)
        return dest

    def remove_document(self, name: str):
        self.store.remove_source(name)
        self.retriever.refresh()
        self.db.delete_document(name)

    def documents(self) -> Dict[str, int]:
        return self.store.sources()

    def known_titles(self) -> List[str]:
        return sorted({c["title"] for c in self.store.chunks if c.get("title")})

    # ------------------------------------------------------------------ retrieval
    def retrieve(self, query: str, k: Optional[int] = None) -> List[Dict]:
        return self.retriever.search(query, k or self.top_k)

    # ------------------------------------------------------------------ chat memory
    def condense_question(self, question: str, history: Optional[List[Dict]]) -> str:
        """Turn a follow-up ('what about its side effects?') into a standalone question."""
        if not history:
            return question
        recent = history[-6:]
        if self.llm.available:
            convo = "\n".join(f"{m['role']}: {m['content'][:400]}" for m in recent)
            try:
                out = self.llm.generate(
                    "Rewrite the user's last question as a standalone question using the conversation. "
                    "Return only the rewritten question. If it is already standalone, return it unchanged.",
                    f"Conversation:\n{convo}\n\nLast question: {question}")
                if out:
                    return out.strip().strip('"')
            except LLMError:
                pass
        # offline heuristic: inject the most recently mentioned known drug
        lowered = question.lower()
        titles = self.known_titles()
        if any(t.lower() in lowered for t in titles):
            return question
        if re.search(r"\b(it|its|this|that|they|them|these|those|the drug|the medicine|the medication)\b", lowered):
            for m in reversed(history):
                for t in titles:
                    if t.lower() in m["content"].lower():
                        return f"{question} (about {t})"
        return question

    # ------------------------------------------------------------------ ask
    def ask(self, question: str, history: Optional[List[Dict]] = None, session: str = "default") -> Dict:
        q = question.strip()
        result = {"question": q, "standalone": q, "answer": "", "sources": [], "grounded": False,
                  "mode": "refused", "warning": None}
        if any(re.search(p, q.lower()) for p in _UNSAFE):
            result["answer"] = SAFETY_MESSAGE
            self._log(session, q, result)
            return result

        standalone = self.condense_question(q, history)
        result["standalone"] = standalone
        hits = self.retrieve(standalone)
        if not hits:
            result.update(answer=NOT_FOUND, mode="no-evidence")
            self._log(session, q, result)
            return result

        sources = _make_sources(hits)
        result["sources"] = sources
        answer = None
        if self.llm.available:
            try:
                answer = self.llm.generate(SYSTEM, f"Context passages:\n\n{_context(sources)}\n\nQuestion: {standalone}")
                result["mode"] = "llm"
            except LLMError as exc:
                result["warning"] = f"LLM unavailable ({exc[:120] if isinstance(exc, str) else str(exc)[:120]}); showing extractive answer."
        if answer is None:
            answer = self._extractive(sources)
            result["mode"] = "extractive"
        result["answer"] = answer
        result["grounded"] = NOT_FOUND not in answer
        if not result["grounded"]:
            result["sources"] = []
        self._log(session, q, result)
        return result

    @staticmethod
    def _extractive(sources: List[Dict], n: int = 3) -> str:
        lines = ["*Extractive mode (no LLM key configured) — most relevant passages:*", ""]
        for s in sources[:n]:
            lines.append(f"**{s['location']}** [{s['id']}]  \n{_strip_prefix(s['snippet'])[:500]}")
            lines.append("")
        return "\n".join(lines).strip()

    def _log(self, session: str, q: str, result: Dict):
        self.db.log_message(session, "user", q)
        self.db.log_message(session, "assistant", result["answer"])

    # ------------------------------------------------------------------ drug profile / compare
    def _drug_hits(self, drug: str) -> List[Dict]:
        hits = self.retriever.search(f"{drug} class mechanism indications adverse effects contraindications "
                                     f"precautions interactions", k=12)
        d = drug.lower()
        by_title = [h for h in hits if (h.get("title") or "").lower() == d]
        if by_title:
            return by_title
        # untitled sources (e.g. PDF pages): fall back to a text mention
        return [h for h in hits if not h.get("title") and d in h["text"].lower()]

    @staticmethod
    def _fields(sources: List[Dict]) -> Dict[str, tuple]:
        out: Dict[str, tuple] = {}
        for s in sources:
            sec = s["location"].split("›")[-1].strip().lower()
            for field, keys in PROFILE_FIELDS.items():
                if field not in out and any(k in sec for k in keys):
                    out[field] = (_strip_prefix(s["snippet"]), s["id"])
        return out

    def drug_profile(self, drug: str) -> Dict:
        hits = self._drug_hits(drug)
        if not hits:
            return {"drug": drug, "answer": NOT_FOUND, "sources": [], "grounded": False}
        sources = _make_sources(hits)
        answer = None
        if self.llm.available:
            try:
                answer = self.llm.generate(
                    SYSTEM + "\n6. Task: write a structured educational drug profile with headings: Drug class, "
                    "Mechanism of action, Indications, Common adverse effects, Serious adverse effects, "
                    "Contraindications, Precautions, Interactions. Write 'Not stated in sources' for any missing field. "
                    "No dosing.",
                    f"Context passages:\n\n{_context(sources)}\n\nDrug: {drug}")
            except LLMError:
                answer = None
        if answer is None:
            fields = self._fields(sources)
            lines = [f"### {drug.title()} — profile (extractive)", ""]
            for field in PROFILE_FIELDS:
                if field in fields:
                    text, sid = fields[field]
                    lines.append(f"**{field}:** {text} [{sid}]")
                else:
                    lines.append(f"**{field}:** Not stated in sources")
                lines.append("")
            answer = "\n".join(lines).strip()
        return {"drug": drug, "answer": answer, "sources": sources, "grounded": True}

    def compare(self, drug_a: str, drug_b: str) -> Dict:
        ha, hb = self._drug_hits(drug_a), self._drug_hits(drug_b)
        missing = [d for d, h in ((drug_a, ha), (drug_b, hb)) if not h]
        if missing:
            return {"answer": f"I couldn't find information about {', '.join(missing)} in the uploaded documents.",
                    "sources": [], "grounded": False}
        sa = _make_sources(ha)
        sb = _make_sources(hb, start=len(sa) + 1)
        sources = sa + sb
        answer = None
        if self.llm.available:
            try:
                answer = self.llm.generate(
                    SYSTEM + "\n6. Task: compare the two drugs. Output a markdown table with rows: Drug class, "
                    "Mechanism, Indications, Common adverse effects, Contraindications/Precautions, Interactions, "
                    "with one column per drug and a citation in each cell. Then add 'Key differences' bullets. "
                    "Use 'Not stated in sources' where missing. No dosing or treatment recommendations.",
                    f"Passages for {drug_a}:\n\n{_context(sa)}\n\nPassages for {drug_b}:\n\n{_context(sb)}\n\n"
                    f"Compare {drug_a} and {drug_b}.")
            except LLMError:
                answer = None
        if answer is None:
            fa, fb = self._fields(sa), self._fields(sb)

            def cell(f, field):
                if field not in f:
                    return "Not stated in sources"
                text, sid = f[field]
                text = " ".join(text.split())
                return (text[:220] + "…" if len(text) > 220 else text).replace("|", "/") + f" [{sid}]"

            rows = [f"| Field | {drug_a.title()} | {drug_b.title()} |", "|---|---|---|"]
            rows += [f"| {field} | {cell(fa, field)} | {cell(fb, field)} |" for field in PROFILE_FIELDS]
            answer = "*Extractive comparison (no LLM key configured)*\n\n" + "\n".join(rows)
        return {"answer": answer, "sources": sources, "grounded": True}
