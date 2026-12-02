# 💊 PharmaGuide — AI Pharmacy Knowledge Assistant

An educational **RAG (Retrieval-Augmented Generation)** app. Upload pharmacy references (PDF, DOCX, TXT, MD),
ask questions in natural language and get answers **grounded in your documents, with citations**.
If the documents don't contain the answer, PharmaGuide says so instead of guessing.

> Educational use only. No diagnosis, individualized dosing, or treatment decisions. The bundled sample
> monographs are short study notes for demo purposes, not an authoritative reference.

## Features
| Feature | Where |
|---|---|
| PDF / DOCX / TXT / MD ingestion (PyMuPDF, python-docx) | `pharmaguide/ingest.py` |
| Chunking with metadata (source, page/section) | `pharmaguide/chunking.py` |
| Embeddings (Sentence Transformers; offline hashing fallback) | `pharmaguide/embeddings.py` |
| FAISS vector store, persisted to disk | `pharmaguide/vectorstore.py` |
| **Hybrid search**: dense + BM25 fused with Reciprocal Rank Fusion | `pharmaguide/retriever.py` |
| RAG chat with citations `[S1]` and source passages | `pharmaguide/rag.py` |
| Drug profile mode | `PharmaGuide.drug_profile` |
| **Drug comparison mode** (evidence per drug, cited table) | `PharmaGuide.compare` |
| Conversation memory (follow-ups rewritten to standalone questions) | `PharmaGuide.condense_question` |
| **Hallucination control**: evidence gate + strict "answer only from context" prompt | retriever + `SYSTEM` prompt |
| Safety guard for personal dosing / diagnosis questions | `_UNSAFE` in `rag.py` |
| **RAG evaluation** (hit@k, MRR, keyword recall, faithfulness, abstention) | `pharmaguide/evaluate.py` |
| SQLite for document metadata and chat history | `pharmaguide/db.py` |
| Streamlit UI (dark theme) | `app.py` |

## Architecture
```
Documents → extract & clean → chunk + metadata → embeddings → FAISS  ┐
                                                  └──── BM25 index ───┤
Question → (follow-up rewrite) → hybrid retrieval (RRF) → evidence gate
        → prompt with numbered passages → Gemini → answer + [S#] citations
```

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # add GEMINI_API_KEY (free key: aistudio.google.com)
streamlit run app.py
```
The sample monographs are indexed automatically on first launch.

**No API key?** The app still works in *extractive mode* (shows the most relevant passages with citations).
**No internet for model download?** Set `PHARMAGUIDE_FORCE_HASHING=1` to use lightweight TF-IDF hashing embeddings.

## Tests and evaluation
```bash
pytest -q                      # unit/integration tests (offline)
python -m pharmaguide.evaluate # prints metrics, saves eval/last_run.json
```
Edit `eval/eval_set.json` to add your own questions (`expected_title`, `expected_keywords`, `answerable`).

## How hallucination is controlled
1. **Evidence gate** — if the question's specific terms (e.g. a drug name) aren't in the corpus, or it names a
   drug-like word with no monograph, retrieval returns nothing and the app answers "I couldn't find this…".
2. **Grounded prompt** — the LLM may only use numbered passages and must cite them or reply with the not-found message.
3. **Citations** — every answer shows document, page/section and the retrieved text.

Known limitation: the unknown-drug heuristic relies on section titles (`# Drug` headings). For plain PDFs
without headings, abstention depends mainly on the prompt, so run the evaluation on your own documents.

## Document format tips
Markdown/DOCX files with `# Drug name` and `## Section` headings (Indications, Adverse effects, …) give the best
retrieval and enable structured drug profiles. PDFs are indexed per page.

## Project layout
```
app.py                 Streamlit UI
pharmaguide/           core package
data/sample_docs/      demo monographs
eval/eval_set.json     evaluation questions
tests/                 pytest suite
.streamlit/config.toml dark theme
```

## Ideas to extend
Cross-encoder re-ranking, OCR for scanned PDFs, per-user document collections, RAGAS/LLM-judge metrics,
Docker deployment, ChromaDB backend.
