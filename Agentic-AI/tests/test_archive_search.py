"""Unit tests for the retrieval pipeline. No network, no database.

Run:  pipenv run python tests/test_archive_search.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from archive_search.bm25 import BM25Index  # noqa: E402
from archive_search.chunking import chunk_documents, split_words  # noqa: E402
from archive_search.documents import Document  # noqa: E402
from archive_search.lsa import LSAIndex  # noqa: E402
from archive_search.retriever import Retriever  # noqa: E402
from archive_search.text import tokenize  # noqa: E402


def test_split_words_overlap():
    words = " ".join(str(i) for i in range(10))
    assert split_words(words, size=4, overlap=1) == ["0 1 2 3", "3 4 5 6", "6 7 8 9"]
    assert split_words("short text", size=4, overlap=1) == ["short text"]
    assert split_words("", size=4, overlap=1) == []


def test_split_words_rejects_bad_overlap():
    for size, overlap in [(4, 4), (4, -1), (0, 0)]:
        try:
            split_words("a b c", size, overlap)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for size={size}, overlap={overlap}")


def test_tokenize_normalises():
    assert tokenize("The Elections and the voters' policies") == ["election", "voter", "policy"]
    assert tokenize("Christmas crisis virus class") == ["christmas", "crisis", "virus", "class"]


def corpus() -> BM25Index:
    docs = [
        Document("a", "Climate summit agrees new climate finance deal", {"title": "A"}),
        Document("b", "Football final ends in dramatic penalty shootout", {"title": "B"}),
        Document("c", "Summit on trade opens as leaders meet", {"title": "C"}),
    ]
    return BM25Index(chunk_documents(docs, size=50, overlap=5))


def test_bm25_ranks_and_explains():
    hits = corpus().search("climate summit")
    assert [h.chunk.doc_id for h in hits] == ["a", "c"]          # both match, 'a' matches more
    assert set(hits[0].contributions) == {"climate", "summit"}
    assert abs(hits[0].score - sum(hits[0].contributions.values())) < 1e-9


def test_rare_terms_weigh_more():
    index = corpus()
    assert index.idf("football") > index.idf("summit")           # 1 chunk vs 2 chunks


def test_no_overlap_returns_nothing():
    assert corpus().search("basketball") == []
    assert corpus().search("the and of") == []                   # only stopwords


def synonym_corpus():
    """Two clear themes. 'car' and 'vehicle' co-occur, but doc 'c' only says 'vehicle'."""
    docs = [
        Document("a", "car vehicle road engine", {"title": "A"}),
        Document("b", "car vehicle road traffic", {"title": "B"}),
        Document("c", "vehicle road traffic engine", {"title": "C"}),
        Document("d", "banana fruit sweet juice", {"title": "D"}),
        Document("e", "apple fruit sweet juice", {"title": "E"}),
        Document("f", "mango fruit juice market", {"title": "F"}),
    ]
    return chunk_documents(docs, size=50, overlap=5)


def test_lsa_finds_synonym_bm25_misses():
    chunks = synonym_corpus()
    bm25_ids = {h.chunk.doc_id for h in BM25Index(chunks).search("car", top_k=10)}
    lsa_ids = {h.chunk.doc_id for h in LSAIndex(chunks, n_topics=2, min_df=1).search("car", top_k=10)}
    assert "c" not in bm25_ids                   # 'c' never says 'car'
    assert "c" in lsa_ids                        # ...but shares the vehicle topic
    assert not lsa_ids & {"d", "e", "f"}         # fruit stays far away


def test_lsa_scores_are_cosines_and_explained():
    hits = LSAIndex(synonym_corpus(), n_topics=2, min_df=1).search("vehicle traffic", top_k=3)
    assert hits and all(-1.0 <= h.score <= 1.0 + 1e-9 for h in hits)
    assert all(sum(h.contributions.values()) <= h.score + 1e-9 for h in hits)   # top-3 topic shares


def test_lsa_unknown_words():
    lsa = LSAIndex(synonym_corpus(), n_topics=2, min_df=1)
    assert lsa.search("spaceship") == []
    assert lsa.unknown_terms("spaceship car") == ["spaceship"]


def test_both_satisfy_retriever_protocol():
    chunks = synonym_corpus()
    retrievers: list[Retriever] = [BM25Index(chunks), LSAIndex(chunks, n_topics=2, min_df=1)]
    for retriever in retrievers:
        assert retriever.name and retriever.chunks is chunks
        assert isinstance(retriever.search("road", top_k=2), list)


def test_page_answers_a_query():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.run()
    app.switch_page("views/archive.py")
    app.run()
    app.text_input(key="archive.query").set_value("climate summit").run()
    assert not app.exception, [e.message for e in app.exception]
    html = " ".join(m.value for m in app.markdown)
    assert "BM25 · keyword match" in html and "LSA · topic match" in html     # Compare is the default

    for method in ("BM25", "LSA"):
        app.session_state["archive.method"] = method
        app.run()
        assert not app.exception, [e.message for e in app.exception]
        html = " ".join(m.value for m in app.markdown)
        assert "Best passage" in html or "No results" in html, method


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
