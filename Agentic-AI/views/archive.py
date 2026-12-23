"""Ask the Archive page: compare retrievers (BM25 keywords vs LSA topics) on the news archive."""

import pandas as pd
import streamlit as st

from archive_search.bm25 import BM25Index
from archive_search.chunking import Chunk, chunk_documents
from archive_search.documents import load_news_documents
from archive_search.lsa import LSAIndex
from archive_search.retriever import Hit
from archive_search.text import normalise, tokenize
from news_briefing.nodes import DATABASE_PATH
from ui.components import (
    column_heading,
    empty_state,
    hero,
    highlight,
    pill_row,
    quote,
    search_results,
    section_title,
    sidebar_label,
    stat_tiles,
    steps,
)

QUERY, EXAMPLE = "archive.query", "archive.example"
EXAMPLES = ["climate summit", "global warming", "election results", "war ceasefire", "economy inflation"]
METHODS = ["Compare", "BM25", "LSA"]


# ---------------------------------------------------------------- cached indexes
# Each is rebuilt only when its own inputs change (db_version = news.db mtime).

@st.cache_resource(show_spinner="Chunking the archive…")
def load_chunks(size: int, overlap: int, db_version: float) -> tuple[int, list[Chunk]]:
    documents = load_news_documents(DATABASE_PATH)
    return len(documents), chunk_documents(documents, size, overlap)


@st.cache_resource(show_spinner="Building the BM25 index…")
def bm25_index(size: int, overlap: int, db_version: float) -> BM25Index:
    return BM25Index(load_chunks(size, overlap, db_version)[1])


@st.cache_resource(show_spinner="Fitting TF-IDF + SVD…")
def lsa_index(size: int, overlap: int, db_version: float, n_topics: int) -> LSAIndex:
    return LSAIndex(load_chunks(size, overlap, db_version)[1], n_topics=n_topics)


# ---------------------------------------------------------------- helpers

def shared_terms(hit: Hit, terms: set[str]) -> set[str]:
    return terms & set(tokenize(hit.chunk.text))


def cards(hits: list[Hit], terms: set[str], badges_for) -> None:
    search_results(
        {
            "number": number,
            "score": hit.score,
            "max_score": hits[0].score,
            "title": hit.chunk.metadata["title"],
            "source": hit.chunk.metadata["source"],
            "published": hit.chunk.metadata["published"],
            "link": hit.chunk.metadata["link"],
            "chunk_label": hit.chunk.chunk_id,
            "body_html": highlight(hit.chunk.text, terms, normalise),
            "terms": hit.contributions,
            "badges": badges_for(hit),
        }
        for number, hit in enumerate(hits, start=1)
    )


def meaning_badge(hit: Hit, terms: set[str]) -> list[tuple[str, str]]:
    """LSA results that share no word with the query were found purely by topic."""
    return [] if shared_terms(hit, terms) else [("found by meaning", "planned")]


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    sidebar_label("Retriever")
    method = st.segmented_control(
        "Method", METHODS, default="Compare", key="archive.method", label_visibility="collapsed"
    ) or "Compare"
    sidebar_label("Chunking")
    chunk_size = st.slider("Chunk size (words)", 10, 120, 40, step=5)
    overlap = st.slider("Overlap (words)", 0, chunk_size - 5, min(10, chunk_size - 5))
    sidebar_label("LSA")
    n_topics = st.slider("Topics (SVD dimensions)", 5, 200, 100, step=5)
    min_similarity = st.slider("Minimum cosine similarity", 0.0, 0.9, 0.1, step=0.05)
    sidebar_label("Results")
    top_k = st.slider("Results (top k)", 1, 15, 5)
    one_per_doc = st.toggle("One result per article", value=True)

# ---------------------------------------------------------------- main

hero(
    eyebrow="Module · RAG step 2 · sparse vs dense retrieval",
    title="Ask the Archive",
    subtitle=(
        "Search every story the News Briefing graph collected, with two retrievers behind one "
        "interface: BM25 matches words, LSA matches topics. Compare them on the same query."
    ),
    chips=("Chunking", "BM25", "TF-IDF", "SVD / LSA", "Cosine similarity", "Citations"),
)

if not DATABASE_PATH.exists():
    empty_state("🗄️", "No archive yet", "Run the News Briefing module first to collect articles.")
    st.stop()

version = DATABASE_PATH.stat().st_mtime
n_documents, chunks = load_chunks(chunk_size, overlap, version)
if len(chunks) < 3:
    empty_state("🗄️", "The archive is too small", "Run the News Briefing module first to collect articles.")
    st.stop()
bm25 = bm25_index(chunk_size, overlap, version)
lsa = lsa_index(chunk_size, overlap, version, n_topics)

search_tab, inspect_tab, how_tab = st.tabs(
    [":material/search: Search", ":material/biotech: Inspect", ":material/school: How it works"]
)

with search_tab:
    stat_tiles(
        [
            ("Documents", n_documents, "articles in news.db"),
            ("Chunks", len(chunks), f"{chunk_size} words, {overlap} overlap"),
            ("BM25 vocabulary", bm25.vocabulary_size, "every term, sparse"),
            ("LSA topics", lsa.n_topics, f"{100 * lsa.variance_kept:.0f}% of variance kept"),
        ]
    )

    def use_example() -> None:
        # Runs only when a pill is clicked, so typing a custom query isn't overwritten.
        if st.session_state.get(EXAMPLE):
            st.session_state[QUERY] = st.session_state[EXAMPLE]

    st.pills("Try", EXAMPLES, key=EXAMPLE, on_change=use_example, label_visibility="collapsed")
    query = st.text_input(
        "Question", key=QUERY, placeholder="Ask about anything in the archive, e.g. 'global warming'",
        label_visibility="collapsed",
    )

    terms = set(tokenize(query)) if query else set()
    if not query:
        empty_state("🔎", "Ask a question", "Type a few keywords or pick an example above.")
    elif not terms:
        empty_state("🧹", "Only stopwords", "Every word in that query was removed as a stopword. Add a content word.")
    else:
        bm25_hits = bm25.search(query, top_k=top_k, one_per_document=one_per_doc)
        lsa_hits = lsa.search(query, top_k=top_k, one_per_document=one_per_doc, min_score=min_similarity)
        unknown = lsa.unknown_terms(query)
        if unknown:
            st.caption(f"Not in the LSA vocabulary (never seen, or in fewer than 2 chunks): {', '.join(unknown)}")

        if method == "Compare":
            bm25_docs = {h.chunk.doc_id for h in bm25_hits}
            lsa_docs = {h.chunk.doc_id for h in lsa_hits}
            union = bm25_docs | lsa_docs
            stat_tiles(
                [
                    ("Found by both", len(bm25_docs & lsa_docs), "same article in both lists"),
                    ("Only BM25", len(bm25_docs - lsa_docs), "exact words, no topic match"),
                    ("Only LSA", len(lsa_docs - bm25_docs), "topic match"),
                    ("Agreement", f"{100 * len(bm25_docs & lsa_docs) / len(union):.0f}%" if union else "—",
                     "Jaccard overlap"),
                ]
            )
            related = lsa.related_terms(query, 12)
            if related:
                section_title("How LSA reads your query", "nearest words in topic space")
                pill_row(term for term, _ in related)

            left, right = st.columns(2, gap="large")
            with left:
                column_heading("BM25 · keyword match")
                if bm25_hits:
                    cards(bm25_hits, terms, lambda h: [] if h.chunk.doc_id in lsa_docs else [("only BM25", "beta")])
                else:
                    empty_state("🤷", "No shared words", "No chunk contains: " + ", ".join(sorted(terms)))
            with right:
                column_heading("LSA · topic match")
                if lsa_hits:
                    cards(
                        lsa_hits, terms,
                        lambda h: meaning_badge(h, terms)
                        + ([] if h.chunk.doc_id in bm25_docs else [("only LSA", "beta")]),
                    )
                else:
                    empty_state("🤷", "Nothing similar enough", "Lower the minimum cosine similarity in the sidebar.")
        else:
            hits = bm25_hits if method == "BM25" else lsa_hits
            if not hits:
                empty_state("🤷", "No results", "Try another query, or switch to Compare to see the other method.")
            else:
                best = hits[0]
                section_title("Best passage", f"{method} · extractive answer: the top chunk, quoted verbatim")
                quote(
                    highlight(best.chunk.text, terms, normalise),
                    f"[1] {best.chunk.metadata['source']} · {best.chunk.metadata['title']}",
                )
                section_title("Sources", f"{len(hits)} ranked by {'BM25 score' if method == 'BM25' else 'cosine similarity'}")
                cards(hits, terms, (lambda h: []) if method == "BM25" else (lambda h: meaning_badge(h, terms)))

with inspect_tab:
    probe = st.session_state.get(QUERY) or "climate summit"
    probe_terms = list(dict.fromkeys(tokenize(probe)))

    section_title("BM25: query terms", f"“{probe}” → {probe_terms}")
    if probe_terms:
        st.dataframe(
            pd.DataFrame(
                {
                    "term": probe_terms,
                    "chunks containing it (n_t)": [bm25.doc_freq.get(t, 0) for t in probe_terms],
                    "idf (rarity weight)": [round(bm25.idf(t), 3) for t in probe_terms],
                    "in LSA vocabulary": [t in lsa.vectorizer.vocabulary_ for t in probe_terms],
                }
            ),
            hide_index=True,
            width="stretch",
        )

    related = lsa.related_terms(probe, 15)
    if related:
        section_title("LSA: words nearest the query", "query vector projected back into word space")
        st.bar_chart(
            pd.DataFrame(related, columns=["term", "weight"]).set_index("term"),
            horizontal=True, color="#6552d0", height=420,
        )

    section_title("LSA: the topics it learned", "each SVD axis has a + and a − end")
    st.dataframe(pd.DataFrame(lsa.topics()[:25]), hide_index=True, width="stretch", height=420)

    section_title("BM25: most common terms", "high frequency = low idf = weak evidence")
    common = pd.DataFrame(bm25.doc_freq.most_common(20), columns=["term", "chunks"]).set_index("term")
    st.bar_chart(common, horizontal=True, color="#e0673a", height=420)

    section_title("See how an article is chunked")
    titles = sorted({c.metadata["title"] for c in chunks if c.metadata["title"]})
    title = st.selectbox("Article", titles, label_visibility="collapsed")
    for chunk in (c for c in chunks if c.metadata["title"] == title):
        st.code(f"[{chunk.chunk_id}] {chunk.text}", language=None, wrap_lines=True)

with how_tab:
    section_title("One interface, many retrievers", "archive_search/retriever.py")
    steps(
        [
            ("Shared front half", "documents.py → chunking.py → text.py: both retrievers index exactly the same chunks and terms."),
            ("Retriever protocol", "Anything with .search(query, top_k, one_per_document) → list[Hit] can be plugged in."),
            ("BM25 (sparse)", "One slot per word. Scores only chunks that contain a query word; rare words weigh more."),
            ("LSA (dense)", "TF-IDF matrix → SVD keeps k topics → each chunk is k numbers. Rank by cosine similarity."),
            ("Why LSA finds synonyms", "Words that co-occur in the same chunks load on the same topic, so 'warming' lands near 'climate'."),
            ("Why LSA needs a threshold", "Every chunk has some cosine score, so a dense retriever always returns something."),
        ]
    )
    section_title("What comes next")
    steps(
        [
            ("BERT embeddings", "A third Retriever: same interface, vectors from a model trained on meaning."),
            ("Hybrid search", "Blend BM25 and dense scores so you get exact matches and synonyms."),
            ("LangGraph", "retrieve → grade relevance → answer, with a conditional edge when nothing relevant is found."),
            ("Generation", "Swap the extractive answer node for an LLM that writes a grounded, cited answer."),
        ]
    )
