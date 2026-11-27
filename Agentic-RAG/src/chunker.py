"""Page-aware document parser and overlapping chunker for PDF, Markdown, and Text files."""

from dataclasses import asdict, dataclass
from pathlib import Path
import re
import pymupdf


PAGE_MARKER_RE = re.compile(r"^##\s*\[Page\s+([^\]]+)\]\s*(.*)$", re.IGNORECASE)
HEADING_RE = re.compile(r"^#{1,3}\s+(.+)$")


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    doc_name: str
    page: str
    section: str
    text: str
    token_estimate: int

    def to_dict(self) -> dict:
        return asdict(self)


def estimate_tokens(text: str) -> int:
    """Fast heuristic (~4 characters per token for English prose/tables)."""
    return max(1, (len(text) + 3) // 4)


def split_with_overlap(text: str, max_chars: int = 1100, overlap_chars: int = 180) -> list[str]:
    """Splits text into overlapping chunks preferring paragraph and sentence boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    n = len(cleaned)

    while start < n:
        hard_end = min(n, start + max_chars)
        if hard_end == n:
            chunks.append(cleaned[start:hard_end].strip())
            break

        # Prefer splitting at a newline or sentence break near the tail of the window.
        split_at = cleaned.rfind("\n\n", start + max_chars // 2, hard_end)
        if split_at == -1:
            split_at = cleaned.rfind("\n", start + max_chars // 2, hard_end)
        if split_at == -1:
            split_at = cleaned.rfind(". ", start + max_chars // 2, hard_end)
            if split_at != -1:
                split_at += 1
        if split_at == -1 or split_at <= start:
            split_at = hard_end

        part = cleaned[start:split_at].strip()
        if part:
            chunks.append(part)

        next_start = max(start + 1, split_at - overlap_chars)
        if next_start >= n:
            break
        start = next_start

    return chunks


def _extract_pdf_sections(path: Path) -> list[tuple[str, str, str]]:
    """Extracts `(page_label, section_title, text)` segments from a PDF using PyMuPDF."""
    segments: list[tuple[str, str, str]] = []
    with pymupdf.open(path) as doc:
        for idx, page in enumerate(doc, start=1):
            raw = page.get_text("text").strip()
            if not raw:
                continue
            first_line = raw.splitlines()[0].strip()[:80]
            segments.append((str(idx), first_line or f"Page {idx}", raw))
    return segments


def _extract_markdown_sections(path: Path) -> list[tuple[str, str, str]]:
    """Extracts `(page_label, section_title, text)` segments from Markdown/Text files."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()

    segments: list[tuple[str, str, str]] = []
    current_page = "1"
    current_section = path.stem
    buffer: list[str] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            segments.append((current_page, current_section, text))

    for line in lines:
        page_match = PAGE_MARKER_RE.match(line.strip())
        if page_match:
            flush()
            buffer.clear()
            current_page = page_match.group(1).strip()
            title = page_match.group(2).strip()
            if title:
                current_section = title
            continue

        heading_match = HEADING_RE.match(line.strip())
        if heading_match and not buffer:
            current_section = heading_match.group(1).strip()

        buffer.append(line)

    flush()
    return segments


def load_and_chunk_directory(
    docs_dir: Path,
    max_chars: int = 1100,
    overlap_chars: int = 180,
) -> list[DocumentChunk]:
    """Parses all supported `.pdf`, `.md`, and `.txt` files in `docs_dir` into DocumentChunks."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    supported_exts = {".pdf", ".md", ".txt"}
    files = sorted(
        p for p in docs_dir.iterdir() if p.is_file() and p.suffix.lower() in supported_exts
    )

    chunks: list[DocumentChunk] = []
    for path in files:
        segments = (
            _extract_pdf_sections(path)
            if path.suffix.lower() == ".pdf"
            else _extract_markdown_sections(path)
        )

        doc_counter = 0
        for page_label, section_title, text in segments:
            for part in split_with_overlap(text, max_chars=max_chars, overlap_chars=overlap_chars):
                doc_counter += 1
                chunk_id = f"{path.name}#p{page_label}-c{doc_counter:03d}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        doc_name=path.name,
                        page=page_label,
                        section=section_title,
                        text=part,
                        token_estimate=estimate_tokens(part),
                    )
                )

    return chunks
