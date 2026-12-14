"""PDF text extraction (PyMuPDF) with page numbers, and clause-aware chunking that keeps page metadata."""
import re
from dataclasses import dataclass, field

PAGE_MARK = "[[PAGE {n}]]"
_PAGE_RE = re.compile(r"\[\[PAGE (\d+)\]\]")
# A new clause starts at: ARTICLE X / Section N / "12." / "12.3" / "12.3.1" followed by a capital letter or quote.
_CLAUSE_START = re.compile(
    r"(?m)^(?=[ \t]*(?:ARTICLE\b|Article\b|SECTION\b|Section\s+\d|\d{1,2}(?:\.\d{1,2}){0,3}\.?[ \t]+[A-Z\"“(]))"
)


@dataclass
class Page:
    number: int      # 1-based PDF page number
    text: str


@dataclass
class Chunk:
    id: int
    text: str                       # contains inline [[PAGE n]] markers where pages change
    pages: list = field(default_factory=list)


def extract_pages(source) -> tuple[list[Page], list[str]]:
    """source: file path or bytes. Returns (pages, warnings). Warns on scanned/low-text PDFs."""
    try:
        import pymupdf as fitz
    except ImportError:  # older PyMuPDF
        import fitz

    doc = fitz.open(stream=source, filetype="pdf") if isinstance(source, (bytes, bytearray)) else fitz.open(source)
    pages = [Page(i + 1, p.get_text("text")) for i, p in enumerate(doc)]
    doc.close()
    warnings = []
    if not pages:
        warnings.append("PDF has no pages.")
    elif sum(len(p.text.strip()) for p in pages) / len(pages) < 200:
        warnings.append("Very little extractable text per page - the PDF may be scanned. OCR is required before review.")
    return pages, warnings


def full_text(pages: list[Page]) -> str:
    return "".join(f"\n{PAGE_MARK.format(n=p.number)}\n{p.text}" for p in pages)


def norm(s: str) -> str:
    """Normalise for verbatim matching: de-hyphenate line breaks, drop page markers, collapse whitespace/quotes."""
    s = _PAGE_RE.sub(" ", s)
    s = re.sub(r"-\s*\n\s*", "", s)
    s = s.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'").replace(" ", " ")
    return re.sub(r"\s+", " ", s).strip().lower()


def _split_long(piece: str, max_chars: int) -> list[str]:
    if len(piece) <= max_chars:
        return [piece]
    sentences = re.split(r"(?<=[.;:])\s+", piece)
    out, cur = [], ""
    for s in sentences:
        if cur and len(cur) + len(s) > max_chars:
            out.append(cur)
            cur = ""
        cur += (" " if cur else "") + s
    if cur:
        out.append(cur)
    # a single sentence longer than max_chars: hard split
    final = []
    for o in out:
        final += [o[i:i + max_chars] for i in range(0, len(o), max_chars)] if len(o) > max_chars else [o]
    return final


def chunk_pages(pages: list[Page], max_chars: int = 2200) -> list[Chunk]:
    """Split on clause boundaries across page breaks, then pack pieces up to max_chars.
    Pages covered are recovered from the inline markers, so a clause that spans two pages keeps both."""
    text = full_text(pages)
    pieces = []
    for p in _CLAUSE_START.split(text):
        if p.strip():
            pieces += _split_long(p, max_chars)
    chunks, cur, current_page = [], "", pages[0].number if pages else 1
    start_page = current_page

    def flush():
        nonlocal cur, start_page
        if cur.strip():
            found = [int(x) for x in _PAGE_RE.findall(cur)]
            pgs = sorted(set([start_page] + found))
            chunks.append(Chunk(id=len(chunks), text=cur.strip(), pages=pgs))
        cur = ""

    for piece in pieces:
        if cur and len(cur) + len(piece) > max_chars:
            last = _PAGE_RE.findall(cur)
            current_page = int(last[-1]) if last else current_page
            flush()
            start_page = current_page
        cur += piece
    flush()
    return chunks
