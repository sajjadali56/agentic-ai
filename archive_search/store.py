"""A vector store in plain SQLite: persist, sync, filter, search.

SQLite keeps the vectors and applies the metadata filters; NumPy does the maths.
Search is *exact*: the query is compared with every allowed vector, so the store
never changes a ranking. Everything here can be rebuilt from ``news.db``, which
is why the file lives in ``.cache/`` and not in git.
"""

import hashlib
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from archive_search.chunking import Chunk
from archive_search.filters import Filters

STORE_PATH = Path(__file__).resolve().parents[1] / ".cache" / "vectors.db"

# (model, chunking) names one collection: vectors from different models never mix,
# and "news-12#0" at 40 words does not overwrite "news-12#0" at 60 words.
SCHEMA = """
CREATE TABLE IF NOT EXISTS vectors (
    model     TEXT NOT NULL,
    chunking  TEXT NOT NULL,     -- "size/overlap", see Chunk.chunking
    chunk_id  TEXT NOT NULL,
    text_hash TEXT NOT NULL,     -- tells us when a chunk's text has changed
    doc_id    TEXT NOT NULL,
    source    TEXT NOT NULL,
    published TEXT NOT NULL,     -- ISO 8601 in UTC, so text order == time order
    vector    BLOB NOT NULL,     -- float32 numbers, unit length
    PRIMARY KEY (model, chunking, chunk_id)
)"""


@dataclass(frozen=True)
class SyncReport:
    embedded: int
    deleted: int
    unchanged: int


class VectorStore:
    def __init__(self, path: Path = STORE_PATH):
        self.path = path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """One short-lived connection per call, so Streamlit threads never share one."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path)
        try:
            with db:              # transaction: commit everything, or roll back
                db.execute(SCHEMA)
                yield db
        finally:
            db.close()            # `with db` alone does not close it

    def sync(
        self, model: str, chunking: str, chunks: Sequence[Chunk], embed: Callable[[list[str]], np.ndarray]
    ) -> SyncReport:
        """Make the collection match ``chunks``, embedding only new or changed text."""
        with self._connect() as db:
            stored = dict(db.execute(
                "SELECT chunk_id, text_hash FROM vectors WHERE model = ? AND chunking = ?", (model, chunking)
            ))
        # Metadata is part of the hash: a corrected date must reach the filters too.
        hashes = {
            c.chunk_id: hashlib.sha1(
                "\n".join((c.text, c.metadata.get("source", ""), c.metadata.get("published", ""))).encode()
            ).hexdigest()
            for c in chunks
        }
        todo = [c for c in chunks if stored.get(c.chunk_id) != hashes[c.chunk_id]]
        gone = [chunk_id for chunk_id in stored if chunk_id not in hashes]
        if todo or gone:
            vectors = embed([c.text for c in todo]) if todo else []   # slow part: outside the transaction
            with self._connect() as db:
                db.executemany(
                    "DELETE FROM vectors WHERE model = ? AND chunking = ? AND chunk_id = ?",
                    [(model, chunking, chunk_id) for chunk_id in gone],
                )
                db.executemany(
                    "INSERT OR REPLACE INTO vectors VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (model, chunking, c.chunk_id, hashes[c.chunk_id], c.doc_id, c.metadata.get("source", ""),
                         c.metadata.get("published", ""), np.asarray(v, dtype=np.float32).tobytes())
                        for c, v in zip(todo, vectors)
                    ],
                )
        return SyncReport(len(todo), len(gone), len(chunks) - len(todo))

    def load(self, model: str, chunking: str, where: Filters | None = None) -> tuple[list[str], np.ndarray]:
        """Chunk ids and their vectors (one row each), after the metadata filter."""
        condition, params = (where or Filters()).sql()
        with self._connect() as db:
            rows = db.execute(
                f"SELECT chunk_id, vector FROM vectors WHERE model = :model AND chunking = :chunking AND {condition} "
                "ORDER BY rowid",
                {"model": model, "chunking": chunking, **params},
            ).fetchall()
        if not rows:
            return [], np.empty((0, 0), dtype=np.float32)
        matrix = np.frombuffer(b"".join(row[1] for row in rows), dtype=np.float32).reshape(len(rows), -1)
        return [row[0] for row in rows], matrix

    def search(
        self, model: str, chunking: str, query: np.ndarray, limit: int,
        where: Filters | None = None, min_score: float = -1.0,
    ) -> list[tuple[str, float]]:
        """Filter in SQL first, then rank what is left by cosine similarity."""
        ids, matrix = self.load(model, chunking, where)
        if not ids:
            return []
        scores = matrix @ query                       # unit vectors: dot product == cosine
        order = np.argsort(-scores, kind="stable")[:limit]
        return [(ids[i], float(scores[i])) for i in order if scores[i] >= min_score]
