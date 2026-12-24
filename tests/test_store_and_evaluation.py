"""Unit tests for the vector store, filters, hybrid search and metrics. No model is loaded.

Run:  pipenv run python tests/test_store_and_evaluation.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from archive_search.bm25 import BM25Index  # noqa: E402
from archive_search.chunking import chunk_documents  # noqa: E402
from archive_search.documents import Document, iso_utc, load_news_documents  # noqa: E402
from archive_search.evaluate import load_labels, ndcg_at, recall_at, reciprocal_rank  # noqa: E402
from archive_search.filters import Filters  # noqa: E402
from archive_search.hybrid import RRF_K, HybridRetriever  # noqa: E402
from archive_search.lsa import LSAIndex  # noqa: E402
from archive_search.retriever import Hit  # noqa: E402
from archive_search.store import SyncReport, VectorStore  # noqa: E402
from news_briefing.nodes import DATABASE_PATH  # noqa: E402

# Hand-made 2-D unit vectors: the first number is the cosine with QUERY.
VECTORS = {"apple": [1.0, 0.0], "pear": [0.8, 0.6], "car": [0.6, 0.8], "bus": [0.0, 1.0]}
QUERY = np.array([1.0, 0.0], dtype=np.float32)


def documents(words=("apple", "pear", "car", "bus")):
    meta = {
        "apple": ("BBC", "2026-12-20T10:00:00+00:00"),
        "pear": ("BBC", "2026-12-22T10:00:00+00:00"),
        "car": ("NPR", "2026-12-22T11:00:00+00:00"),
        "bus": ("NPR", ""),                                 # no readable date
    }
    return [Document(w, w, {"title": w, "source": meta[w][0], "published": meta[w][1]}) for w in words]


class FakeModel:
    """Looks vectors up in VECTORS and remembers what it was asked to embed."""

    def __init__(self):
        self.embedded = []

    def __call__(self, texts):
        self.embedded += texts
        return np.array([VECTORS[t.split()[0]] for t in texts], dtype=np.float32)


def fresh_store(folder):
    return VectorStore(Path(folder) / "vectors.db")


def test_sync_embeds_only_what_changed():
    with tempfile.TemporaryDirectory() as folder:
        store, model = fresh_store(folder), FakeModel()
        first = chunk_documents(documents(("apple", "pear")))
        assert store.sync("m", "40/10", first, model) == SyncReport(embedded=2, deleted=0, unchanged=0)
        assert store.sync("m", "40/10", first, model) == SyncReport(0, 0, 2)
        # A new store object is like restarting the app: the vectors are still there.
        more = chunk_documents(documents(("apple", "pear", "car")))
        assert fresh_store(folder).sync("m", "40/10", more, model) == SyncReport(1, 0, 2)
        assert model.embedded == ["apple", "pear", "car"]


def test_sync_updates_changed_text_and_deletes_removed_chunks():
    with tempfile.TemporaryDirectory() as folder:
        store, model = fresh_store(folder), FakeModel()
        store.sync("m", "40/10", chunk_documents(documents(("apple", "pear"))), model)
        changed = chunk_documents([Document("apple", "bus now", {"source": "BBC", "published": ""})])
        assert store.sync("m", "40/10", changed, model) == SyncReport(1, 1, 0)
        ids, matrix = store.load("m", "40/10")
        assert ids == ["apple#0"] and matrix.tolist() == [VECTORS["bus"]]


def test_a_failed_embedding_leaves_the_store_untouched():
    def broken(_texts):
        raise RuntimeError("no model")

    with tempfile.TemporaryDirectory() as folder:
        store = fresh_store(folder)
        store.sync("m", "40/10", chunk_documents(documents(("apple",))), FakeModel())
        try:
            store.sync("m", "40/10", chunk_documents(documents(("pear",))), broken)
        except RuntimeError:
            pass
        assert store.load("m", "40/10")[0] == ["apple#0"]


def test_models_and_chunk_settings_do_not_mix():
    with tempfile.TemporaryDirectory() as folder:
        store, model = fresh_store(folder), FakeModel()
        store.sync("m", "40/10", chunk_documents(documents()), model)
        store.sync("m", "60/15", chunk_documents(documents(("bus",)), 60, 15), model)
        store.sync("other", "40/10", chunk_documents(documents(("car",))), model)
        assert len(store.load("m", "40/10")[0]) == 4
        assert store.load("m", "60/15")[0] == ["bus#0"]
        assert store.load("other", "40/10")[0] == ["car#0"]


def test_store_filters_before_ranking():
    with tempfile.TemporaryDirectory() as folder:
        store = fresh_store(folder)
        store.sync("m", "40/10", chunk_documents(documents()), FakeModel())
        assert [i for i, _ in store.search("m", "40/10", QUERY, limit=2)] == ["apple#0", "pear#0"]
        # The top 2 are both BBC. Filtering after ranking would leave nothing.
        npr = store.search("m", "40/10", QUERY, limit=2, where=Filters(sources=("NPR",)))
        assert [i for i, _ in npr] == ["car#0", "bus#0"]
        assert [i for i, _ in store.search("m", "40/10", QUERY, limit=9, min_score=0.7)] == ["apple#0", "pear#0"]
        assert store.search("m", "40/10", QUERY, limit=2, where=Filters(sources=("Nobody",))) == []


def test_python_and_sql_filters_agree():
    chunks = chunk_documents(documents())
    cases = [
        Filters(),
        Filters(sources=("BBC",)),
        Filters(sources=("BBC", "NPR"), since="2026-12-22"),
        Filters(since="2026-12-22T10:30"),
        Filters(doc_ids=frozenset({"apple", "bus"})),
        Filters(doc_ids=frozenset()),
        Filters(sources=("x' OR '1'='1",)),                  # values are bound, not pasted into the SQL
    ]
    with tempfile.TemporaryDirectory() as folder:
        store = fresh_store(folder)
        store.sync("m", "40/10", chunks, FakeModel())
        for where in cases:
            expected = {c.chunk_id for c in chunks if where.allows(c)}
            assert set(store.load("m", "40/10", where)[0]) == expected, where


def test_word_based_retrievers_filter_before_ranking():
    docs = [
        Document(f"b{i}", "summit summit talks", {"source": "BBC", "published": ""}) for i in range(5)
    ] + [Document("n", "summit talks about many other things", {"source": "NPR", "published": ""})]
    chunks = chunk_documents(docs)
    for retriever in (BM25Index(chunks), LSAIndex(chunks, n_topics=2)):
        hits = retriever.search("summit", top_k=1, where=Filters(sources=("NPR",)))
        assert [h.chunk.doc_id for h in hits] == ["n"], retriever.name


def test_iso_utc():
    assert iso_utc("Tue, 22 Dec 2026 08:52:41 -0500") == "2026-12-22T13:52:41+00:00"
    assert iso_utc("Wed, 23 Dec 2026 09:00:29 GMT") == "2026-12-23T09:00:29+00:00"
    assert iso_utc("") == iso_utc("yesterday") == ""


class FixedList:
    def __init__(self, name, chunks, order):
        self.name, self.chunks, self.order = name, chunks, order

    def search(self, query, top_k=5, one_per_document=True, where=None):
        by_id = {c.doc_id: c for c in self.chunks}
        return [Hit(by_id[d], 1.0, {}) for d in self.order if not where or where.allows(by_id[d])][:top_k]


def test_hybrid_rewards_agreement():
    chunks = chunk_documents(documents())
    hybrid = HybridRetriever([FixedList("A", chunks, ["apple", "car"]), FixedList("B", chunks, ["pear", "car"])])
    hits = hybrid.search("q")
    assert hits[0].chunk.doc_id == "car"                     # 2nd twice beats 1st once
    assert abs(hits[0].score - 2 / (RRF_K + 2)) < 1e-12
    assert set(hits[0].contributions) == {"A #2", "B #2"}
    assert [h.chunk.doc_id for h in hybrid.search("q", where=Filters(sources=("NPR",)))] == ["car"]


def test_metrics():
    relevant = frozenset({"A", "C"})                         # same numbers as handbook example 08
    assert recall_at(3, ["A", "B", "C"], relevant) == 1.0 and recall_at(1, ["A", "B", "C"], relevant) == 0.5
    assert reciprocal_rank(["B", "A", "D", "C"], relevant) == 0.5 and reciprocal_rank(["B"], relevant) == 0.0
    assert ndcg_at(5, ["A", "C", "B"], relevant) == 1.0
    assert abs(ndcg_at(5, ["A", "B", "C"], relevant) - 0.9197) < 1e-4


def test_labels_point_at_real_articles():
    labels, labelled_up_to = load_labels()
    known = {d.doc_id for d in load_news_documents(DATABASE_PATH)}
    assert 15 <= sum(1 for label in labels if label.relevant) <= 30
    assert len({label.query for label in labels}) == len(labels)
    for label in labels:
        assert label.relevant <= known, label.query
        assert (label.kind == "none") == (not label.relevant), label.query
        assert len(label.relevant) <= 5, label.query         # else recall@5 could never reach 1
        assert all(int(d.split("-")[1]) <= labelled_up_to for d in label.relevant), label.query


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok   {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {exc!r}")
    sys.exit(1 if failed else 0)
