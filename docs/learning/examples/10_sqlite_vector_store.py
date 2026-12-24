"""Example 10: a vector store in plain SQLite: persist, sync, filter, search.

SQLite stores and filters; NumPy does the maths. No vector database needed.

Run:  pipenv run python docs/learning/examples/10_sqlite_vector_store.py
"""

import hashlib
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from archive_search.chunking import chunk_documents  # noqa: E402
from archive_search.documents import load_news_documents  # noqa: E402
from archive_search.embeddings import load_model  # noqa: E402
from news_briefing.nodes import DATABASE_PATH  # noqa: E402

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SCHEMA = """
CREATE TABLE IF NOT EXISTS vectors (
    chunk_id  TEXT NOT NULL,
    model     TEXT NOT NULL,     -- vectors from different models never mix
    text_hash TEXT NOT NULL,     -- tells us when a chunk's text has changed
    title     TEXT NOT NULL,
    source    TEXT NOT NULL,
    published TEXT NOT NULL,     -- ISO 8601 in UTC (documents.py converts it)
    vector    BLOB NOT NULL,     -- 384 float32 numbers = 1536 bytes
    PRIMARY KEY (chunk_id, model)
)"""


def embed(texts):
    return load_model(MODEL).encode(texts, normalize_embeddings=True, show_progress_bar=False)


def sync(db, chunks):
    """Embed only new or changed chunks; delete the ones that no longer exist."""
    stored = dict(db.execute("SELECT chunk_id, text_hash FROM vectors WHERE model = ?", (MODEL,)))
    hashes = {c.chunk_id: hashlib.sha1(c.text.encode()).hexdigest() for c in chunks}
    todo = [c for c in chunks if stored.get(c.chunk_id) != hashes[c.chunk_id]]
    gone = [(chunk_id, MODEL) for chunk_id in stored if chunk_id not in hashes]
    vectors = embed([c.text for c in todo]) if todo else []
    with db:                                      # one transaction: all of it or none of it
        db.executemany("DELETE FROM vectors WHERE chunk_id = ? AND model = ?", gone)
        db.executemany(
            "INSERT OR REPLACE INTO vectors VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(c.chunk_id, MODEL, hashes[c.chunk_id], c.metadata["title"], c.metadata["source"],
              c.metadata["published"], v.astype(np.float32).tobytes())
             for c, v in zip(todo, vectors)],
        )
    return f"embedded {len(todo)}, deleted {len(gone)}, unchanged {len(chunks) - len(todo)}"


def search(db, query, k=3, source=None, since=None):
    """Filter in SQL first, then rank what is left by cosine similarity."""
    rows = db.execute(
        """SELECT title, source, published, vector FROM vectors
           WHERE model = :model
             AND (:source IS NULL OR source = :source)
             AND (:since IS NULL OR published >= :since)
           ORDER BY chunk_id""",
        {"model": MODEL, "source": source, "since": since},
    ).fetchall()
    if not rows:
        return []
    matrix = np.frombuffer(b"".join(r[3] for r in rows), dtype=np.float32).reshape(len(rows), -1)
    scores = matrix @ embed([query])[0]           # unit vectors: dot product == cosine
    return [(float(scores[i]), *rows[i][:3]) for i in np.argsort(-scores)[:k]]


def show(label, hits):
    print(f"\n{label}")
    for score, title, source, published in hits:
        print(f"  {score:.2f}  {published[:10]}  {source:<13} {title.encode('ascii', 'ignore').decode()[:44]}")


documents = load_news_documents(DATABASE_PATH)
older, everything = chunk_documents(documents[1:]), chunk_documents(documents)
query = "peace negotiations"

with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "vectors.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute(SCHEMA)
        print("first sync:       ", sync(db, older))
        print("one new article:  ", sync(db, everything))

    with closing(sqlite3.connect(path)) as db:    # a new connection, like restarting the app
        print("after a restart:  ", sync(db, everything))
        show("no filter", search(db, query))
        show("BBC News only (filter, then rank)", search(db, query, source="BBC News"))
        late = [h for h in search(db, query) if h[2] == "BBC News"]
        show(f"rank, then filter: {len(late)} of 3 results left", late)
        show("since 2026-12-22", search(db, query, since="2026-12-22"))

        # Same ranking as one big in-memory matrix? The store must not change the results.
        direct = np.sort(embed([c.text for c in everything]) @ embed([query])[0])[::-1][:10]
        stored = [h[0] for h in search(db, query, k=10)]
        print("\nsame top-10 scores as in memory:", np.allclose(direct, stored, atol=1e-5))
