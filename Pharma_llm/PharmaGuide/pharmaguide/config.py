"""Central configuration (env-overridable)."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
SAMPLE_DIR = DATA_DIR / "sample_docs"
UPLOAD_DIR = DATA_DIR / "uploads"
INDEX_DIR = DATA_DIR / "index"
DB_PATH = DATA_DIR / "pharmaguide.db"
EVAL_SET = BASE_DIR / "eval" / "eval_set.json"
for _d in (UPLOAD_DIR, INDEX_DIR):
    _d.mkdir(parents=True, exist_ok=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
TOP_K = int(os.getenv("TOP_K", "5"))
DENSE_MIN = float(os.getenv("DENSE_MIN", "0.25"))  # min cosine to keep a dense-only hit
RRF_K = 60
W_DENSE = float(os.getenv("W_DENSE", "1.0"))
W_BM25 = float(os.getenv("W_BM25", "1.0"))

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
