"""Document extraction and cleaning (PDF / DOCX / TXT / MD) into located segments."""
import re
from pathlib import Path
from typing import Dict, List

Segment = Dict[str, object]


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(\w)", r"\1", text)      # de-hyphenate line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_markdown(text: str, source: str) -> List[Segment]:
    """'# Drug' = title, '## Section' = section. Each section becomes a segment."""
    segments: List[Segment] = []
    title, section, buf = None, None, []

    def flush():
        body = clean_text("\n".join(buf))
        if body:
            if title and section:
                loc = f"{title} › {section}"
            else:
                loc = title or section or "Document"
            segments.append({"text": body, "source": source, "location": loc,
                             "page": None, "title": title, "section": section})
        buf.clear()

    for line in text.splitlines():
        if line.startswith("# "):
            flush(); title, section = line[2:].strip(), None
        elif line.startswith("## "):
            flush(); section = line[3:].strip()
        else:
            buf.append(line)
    flush()
    return segments


def _load_pdf(path: Path) -> List[Segment]:
    try:
        import pymupdf as fitz  # PyMuPDF >= 1.24.3
    except ImportError:
        import fitz

    segments: List[Segment] = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            body = clean_text(page.get_text("text"))
            if body:
                segments.append({"text": body, "source": path.name, "location": f"Page {i}",
                                 "page": i, "title": None, "section": None})
    return segments


def _load_docx(path: Path) -> List[Segment]:
    import docx

    lines = []
    for p in docx.Document(str(path)).paragraphs:
        style = (p.style.name or "").lower() if p.style is not None else ""
        t = p.text.strip()
        if not t:
            continue
        if style.startswith("heading 1") or style == "title":
            lines.append(f"# {t}")
        elif style.startswith("heading 2"):
            lines.append(f"## {t}")
        else:
            lines.append(t)
    return _parse_markdown("\n".join(lines), path.name)


def load_document(path) -> List[Segment]:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _load_pdf(path)
    if ext == ".docx":
        return _load_docx(path)
    if ext in (".txt", ".md"):
        return _parse_markdown(path.read_text(encoding="utf-8", errors="ignore"), path.name)
    raise ValueError(f"Unsupported file type: {ext}")
