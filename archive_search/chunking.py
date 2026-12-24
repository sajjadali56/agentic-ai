"""Step 2 of RAG: chunking. Split documents into overlapping word windows.

Why chunk at all?
* Retrieval should return the *relevant passage*, not a whole 20-page file.
* LLMs have limited context windows; small chunks let us send only what matters.

Why overlap?
* A sentence that straddles a boundary would otherwise be cut in half and
  neither chunk would match it well. Overlap repeats the edge words in both.
"""

from dataclasses import dataclass

from archive_search.documents import Document

DEFAULT_SIZE, DEFAULT_OVERLAP = 40, 10     # words; shared by the page, the CLI and the evaluation


@dataclass(frozen=True)
class Chunk:
    chunk_id: str          # "<doc_id>#<index>"
    doc_id: str
    index: int             # position of the chunk inside its document
    text: str
    metadata: dict
    chunking: str = ""     # "size/overlap": chunk ids repeat between settings, so the store needs it


def split_words(text: str, size: int, overlap: int) -> list[str]:
    """Sliding window over words: windows of ``size`` words, stepping by ``size - overlap``."""
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")

    words = text.split()
    if len(words) <= size:
        return [" ".join(words)] if words else []

    step = size - overlap
    windows = []
    for start in range(0, len(words), step):
        windows.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return windows


def chunk_documents(documents: list[Document], size: int = DEFAULT_SIZE, overlap: int = DEFAULT_OVERLAP) -> list[Chunk]:
    chunks = []
    for document in documents:
        for index, text in enumerate(split_words(document.text, size, overlap)):
            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}#{index}",
                    doc_id=document.doc_id,
                    index=index,
                    text=text,
                    metadata=document.metadata,
                    chunking=f"{size}/{overlap}",
                )
            )
    return chunks
