"""Unit tests for the retrieval pipeline. The Sentence-BERT test needs the cached model.

Run:  pipenv run python tests/test_archive_search.py
"""

import sys
import tempfile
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


def test_simple_stemmer():
    assert tokenize("The Elections and the voters' policies", "simple") == ["election", "voter", "policy"]
    assert tokenize("Christmas crisis virus class", "simple") == ["christmas", "crisis", "virus", "class"]


def test_library_stemmers():
    assert tokenize("running runs connection connected", "porter") == ["run", "run", "connect", "connect"]
    assert tokenize("generously", "snowball") == ["generous"]
    # Stems need not be words; they only need to be consistent between query and document.
    assert tokenize("policies", "snowball") == tokenize("policy", "snowball")


def test_catalog_builds_word_based_retrievers():
    from archive_search.catalog import BY_KEY

    chunks = synonym_corpus()
    settings = {"stemmer": "porter", "n_topics": 2}
    for key in ("bm25", "lsa"):
        spec = BY_KEY[key]
        retriever = spec.build(chunks, **{name: settings[name] for name in spec.uses})
        assert retriever.search("vehicles", top_k=1), key       # 'vehicles' stems to 'vehicl'


def test_sentence_bert_understands_paraphrase():
    """Skipped automatically if sentence-transformers or the model isn't available."""
    try:
        from archive_search.embeddings import EmbeddingIndex, load_model

        load_model("sentence-transformers/all-MiniLM-L6-v2")
    except Exception as exc:  # noqa: BLE001
        print(f"     (skipped: {exc.__class__.__name__})")
        return
    from archive_search.store import VectorStore

    with tempfile.TemporaryDirectory() as folder:       # never touch the app's own store
        store = VectorStore(Path(folder) / "vectors.db")
        sbert = EmbeddingIndex(synonym_corpus(), "sentence-transformers/all-MiniLM-L6-v2", "SBERT", store=store)
        top = [h.chunk.doc_id for h in sbert.search("automobile", top_k=3)]
    assert set(top) <= {"a", "b", "c"}, top     # no word overlap at all, still the vehicle docs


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
    assert set(hits[0].contributions) == set(corpus().tokenize("climate summit"))   # stemmed terms
    assert abs(hits[0].score - sum(hits[0].contributions.values())) < 1e-9


def test_rare_terms_weigh_more():
    index = corpus()
    football, summit = index.tokenize("football summit")
    assert index.doc_freq[football] == 1 and index.doc_freq[summit] == 2
    assert index.idf(football) > index.idf(summit)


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

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)   # first run may embed with BERT
    app.run()
    app.switch_page("views/archive.py")
    app.run()
    app.text_input(key="archive.query").set_value("ceasefire talks").run()
    assert not app.exception, [e.message for e in app.exception]
    html = " ".join(m.value for m in app.markdown)
    assert "Which model found what" in html and "Best passage" in html

    # Filters reach every model: with one publisher chosen, no other one appears.
    app.multiselect(key="archive.sources").set_value(["BBC News"]).run()
    assert not app.exception, [e.message for e in app.exception]
    results = " ".join(m.value for m in app.markdown if "result-list" in m.value or "matrix-wrap" in m.value)
    assert "BBC News" in results and "Democracy Now" not in results

    app.button(key="archive.evaluate").click().run()
    assert not app.exception, [e.message for e in app.exception]
    assert any("recall@5" in frame.value.columns for frame in app.dataframe)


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
