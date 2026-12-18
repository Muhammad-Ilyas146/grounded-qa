"""Load documents and split them into retrievable chunks.

Chunks never cross a section boundary: a section heading is a strong topic signal, and a chunk
that mixes "Sick Leave" with "Parental Leave" retrieves badly for both. Long sections are cut
into overlapping word windows.
"""

import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".md", ".txt", ".pdf"}


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    doc_title: str
    section: str
    text: str

    def index_text(self, contextual_headers: bool = True) -> str:
        """Text that gets indexed. With contextual headers, the chunk carries its document title
        and section name, so "How long is probation?" can match a chunk whose body never says
        "probation" but sits under the "Probation" heading."""
        if contextual_headers:
            return f"{self.doc_title} > {self.section}\n{self.text}"
        return self.text


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _read(path: Path) -> str:
    if path.suffix == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8")


def load_documents(directory: str | Path) -> list[Document]:
    docs = []
    for path in sorted(Path(directory).iterdir()):
        if path.suffix.lower() not in SUPPORTED:
            continue
        text = _read(path)
        title_match = re.search(r"^# (.+)$", text, flags=re.MULTILINE)
        title = title_match.group(1).strip() if title_match else path.stem.replace("-", " ").title()
        docs.append(Document(doc_id=path.stem, title=title, text=text))
    return docs


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (section heading, body) pairs on '## ' headings.
    Text before the first heading becomes an 'Overview' section."""
    sections: list[tuple[str, str]] = []
    current, buffer = "Overview", []
    for line in text.splitlines():
        if line.startswith("# ") and not line.startswith("## "):
            continue  # document title, stored separately
        heading = re.match(r"^#{2,3} (.+)$", line)
        if heading:
            if "".join(buffer).strip():
                sections.append((current, "\n".join(buffer).strip()))
            current, buffer = heading.group(1).strip(), []
        else:
            buffer.append(line)
    if "".join(buffer).strip():
        sections.append((current, "\n".join(buffer).strip()))
    return sections


def _windows(words: list, size: int, overlap: int) -> list[list]:
    if len(words) <= size:
        return [words]
    step = max(1, size - overlap)
    out = []
    for start in range(0, len(words), step):
        out.append(words[start : start + size])
        if start + size >= len(words):
            break
    return out


def chunk_document(doc: Document, chunk_words: int = 120, overlap: int = 20) -> list[Chunk]:
    chunks = []
    for section, body in split_sections(doc.text):
        for i, window in enumerate(_windows(body.split(), chunk_words, overlap)):
            chunks.append(
                Chunk(
                    id=f"{doc.doc_id}#{_slug(section)}-{i}",
                    doc_id=doc.doc_id,
                    doc_title=doc.title,
                    section=section,
                    text=" ".join(window),
                )
            )
    return chunks


def chunk_documents(
    docs: list[Document], chunk_words: int = 120, overlap: int = 20, strategy: str = "sections"
) -> list[Chunk]:
    chunker = chunk_document if strategy == "sections" else chunk_document_fixed
    return [c for d in docs for c in chunker(d, chunk_words, overlap)]


def chunk_document_fixed(doc: Document, chunk_words: int = 120, overlap: int = 20) -> list[Chunk]:
    """Naive baseline: fixed word windows over the whole document, ignoring headings.
    Kept for the evaluation; `section` lists every section the window touches, joined by ' | '."""
    tagged = [(w, section) for section, body in split_sections(doc.text) for w in body.split()]
    chunks = []
    for i, window in enumerate(_windows(tagged, chunk_words, overlap)):
        sections = list(dict.fromkeys(s for _, s in window))
        chunks.append(
            Chunk(
                id=f"{doc.doc_id}#w{i}",
                doc_id=doc.doc_id,
                doc_title=doc.title,
                section=" | ".join(sections),
                text=" ".join(w for w, _ in window),
            )
        )
    return chunks
