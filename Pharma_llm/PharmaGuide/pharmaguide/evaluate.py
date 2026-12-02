"""RAG evaluation: retrieval (hit@k, MRR), answer quality (keyword recall),
faithfulness (lexical support, or LLM judge when available) and abstention accuracy."""
import json
import re
from pathlib import Path
from typing import Dict, List

from .config import EVAL_SET
from .rag import NOT_FOUND, PharmaGuide
from .retriever import STOP, stem, tokenize


def load_eval_set(path=EVAL_SET) -> List[Dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lexical_faithfulness(answer: str, context: str) -> float:
    """Share of answer sentences whose content words are mostly present in the retrieved context."""
    ctx = set(tokenize(context))
    answer = re.sub(r"^\*Extractive[^\n]*$", "", answer, flags=re.M)  # drop the mode banner
    clean = re.sub(r"\[S\d+\]|[*#_`|>-]", " ", answer)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", clean) if s.strip()]
    scored = []
    for s in sentences:
        words = [w for w in tokenize(s) if len(w) > 3 and w not in STOP]
        if len(words) < 3:
            continue
        scored.append(sum(w in ctx for w in words) / len(words) >= 0.6)
    return sum(scored) / len(scored) if scored else 1.0


def llm_faithfulness(app: PharmaGuide, answer: str, context: str):
    try:
        out = app.llm.generate(
            "You grade faithfulness. Reply with a single number from 0 to 1: the fraction of claims in the "
            "ANSWER that are supported by the CONTEXT.", f"CONTEXT:\n{context}\n\nANSWER:\n{answer}", 0.0)
        return float(re.search(r"[01](?:\.\d+)?", out).group())
    except Exception:
        return None


def run_evaluation(app: PharmaGuide, eval_set: List[Dict] = None, k: int = 5) -> Dict:
    eval_set = eval_set or load_eval_set()
    rows = []
    for item in eval_set:
        q = item["question"]
        answerable = item.get("answerable", True)
        hits = app.retrieve(q, k)
        rank = next((i + 1 for i, h in enumerate(hits)
                     if item.get("expected_title") and (h.get("title") or "").lower() == item["expected_title"].lower()), None)
        res = app.ask(q, session="eval")
        answer = res["answer"]
        context = "\n".join(s["snippet"] for s in res["sources"])
        kws = item.get("expected_keywords", [])
        recall = (sum(kw.lower() in answer.lower() for kw in kws) / len(kws)) if kws else None
        faith = None
        if res["grounded"]:
            faith = llm_faithfulness(app, answer, context) if app.llm.available else None
            if faith is None:
                faith = lexical_faithfulness(answer, context)
        abstained = (not res["grounded"]) or NOT_FOUND in answer
        rows.append({
            "question": q, "answerable": answerable,
            "hit@k": (rank is not None) if answerable else None,
            "rr": (1 / rank if rank else 0.0) if answerable else None,
            "keyword_recall": recall, "faithfulness": faith,
            "correct_behavior": (not abstained) if answerable else abstained,
            "mode": res["mode"],
        })
    ans = [r for r in rows if r["answerable"]]
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
    summary = {
        "questions": len(rows),
        f"hit@{k}": mean([float(r["hit@k"]) for r in ans]),
        "MRR": mean([r["rr"] for r in ans]),
        "keyword_recall": mean([r["keyword_recall"] for r in ans if r["keyword_recall"] is not None]),
        "faithfulness": mean([r["faithfulness"] for r in rows if r["faithfulness"] is not None]),
        "abstention_accuracy": mean([float(r["correct_behavior"]) for r in rows if not r["answerable"]]),
        "answer_rate_on_answerable": mean([float(r["correct_behavior"]) for r in ans]),
    }
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    app = PharmaGuide()
    if not app.documents():
        app.ingest_samples()
    out = run_evaluation(app)
    print(json.dumps(out["summary"], indent=2))
    Path("eval/last_run.json").write_text(json.dumps(out, indent=2))
