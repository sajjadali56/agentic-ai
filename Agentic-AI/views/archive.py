"""Ask the Archive page: keyword retrieval (BM25) over the news archive, with citations."""

import pandas as pd
import streamlit as st

from archive_search.bm25 import BM25Index
from archive_search.chunking import chunk_documents
from archive_search.documents import load_news_documents
from archive_search.text import normalise, tokenize
from news_briefing.nodes import DATABASE_PATH
from ui.components import (
    empty_state,
    hero,
    highlight,
    quote,
    search_results,
    section_title,
    sidebar_label,
    stat_tiles,
    steps,
)

QUERY = "archive.query"
EXAMPLES = ["climate change", "election results", "economy inflation", "war ceasefire", "health"]


@st.cache_resource(show_spinner="Building the index…")
def build_index(chunk_size: int, overlap: int, db_version: float) -> tuple[int, BM25Index]:
    """Rebuilt only when the settings change or news.db is modified (db_version = mtime)."""
    documents = load_news_documents(DATABASE_PATH)
    return len(documents), BM25Index(chunk_documents(documents, chunk_size, overlap))


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    sidebar_label("Chunking")
    chunk_size = st.slider("Chunk size (words)", 10, 120, 40, step=5)
    overlap = st.slider("Overlap (words)", 0, chunk_size - 5, min(10, chunk_size - 5))
    sidebar_label("Retrieval")
    top_k = st.slider("Results (top k)", 1, 15, 5)
    one_per_doc = st.toggle("One result per article", value=True)
    st.caption("Change a setting and watch the chunk count and ranking change.")

# ---------------------------------------------------------------- main

hero(
    eyebrow="Module · RAG step 1 · retrieval only",
    title="Ask the Archive",
    subtitle=(
        "Search every story the News Briefing graph has collected. Pure keyword retrieval with "
        "BM25: no AI model, every score is explainable, every answer is cited."
    ),
    chips=("Ingestion", "Chunking", "BM25", "Citations"),
)

if not DATABASE_PATH.exists():
    empty_state("🗄️", "No archive yet", "Run the News Briefing module first to collect articles.")
    st.stop()

n_documents, index = build_index(chunk_size, overlap, DATABASE_PATH.stat().st_mtime)
if not index.chunks:
    empty_state("🗄️", "The archive is empty", "Run the News Briefing module first to collect articles.")
    st.stop()

search_tab, inspect_tab, how_tab = st.tabs(
    [":material/search: Search", ":material/biotech: Inspect the index", ":material/school: How it works"]
)

with search_tab:
    stat_tiles(
        [
            ("Documents", n_documents, "articles in news.db"),
            ("Chunks", len(index.chunks), f"{chunk_size} words, {overlap} overlap"),
            ("Vocabulary", index.vocabulary_size, "unique terms after cleaning"),
            ("Avg chunk", f"{index.avg_length:.1f}", "terms per chunk"),
        ]
    )

    def use_example() -> None:
        # Runs only when a pill is clicked, so typing a custom query isn't overwritten.
        if st.session_state.get("archive.example"):
            st.session_state[QUERY] = st.session_state["archive.example"]

    st.pills("Try", EXAMPLES, key="archive.example", on_change=use_example, label_visibility="collapsed")
    query = st.text_input(
        "Question", key=QUERY, placeholder="Ask about anything in the archive, e.g. 'climate summit'",
        label_visibility="collapsed",
    )

    if not query:
        empty_state("🔎", "Ask a question", "Type a few keywords or pick an example above.")
    else:
        terms = set(tokenize(query))
        hits = index.search(query, top_k=top_k, one_per_document=one_per_doc)
        if not terms:
            empty_state("🧹", "Only stopwords", "Every word in that query was removed as a stopword. Add a content word.")
        elif not hits:
            empty_state("🤷", "No matching terms", "No chunk contains any of: " + ", ".join(sorted(terms)))
        else:
            best = hits[0]
            section_title("Best passage", "extractive answer: the top chunk, quoted verbatim")
            quote(
                highlight(best.chunk.text, terms, normalise),
                f"[1] {best.chunk.metadata['source']} · {best.chunk.metadata['title']}",
            )
            section_title("Sources", f"{len(hits)} ranked by BM25 score")
            search_results(
                {
                    "number": number,
                    "score": hit.score,
                    "max_score": best.score,
                    "title": hit.chunk.metadata["title"],
                    "source": hit.chunk.metadata["source"],
                    "published": hit.chunk.metadata["published"],
                    "link": hit.chunk.metadata["link"],
                    "chunk_label": f"chunk {hit.chunk.index} · {hit.chunk.chunk_id}",
                    "body_html": highlight(hit.chunk.text, terms, normalise),
                    "terms": hit.contributions,
                }
                for number, hit in enumerate(hits, start=1)
            )

with inspect_tab:
    section_title("Query terms", "what the engine actually searches for")
    probe = st.session_state.get(QUERY) or "climate change summit"
    probe_terms = list(dict.fromkeys(tokenize(probe)))
    st.caption(f"“{probe}” → tokens {probe_terms}")
    if probe_terms:
        st.dataframe(
            pd.DataFrame(
                {
                    "term": probe_terms,
                    "chunks containing it (n_t)": [index.doc_freq.get(t, 0) for t in probe_terms],
                    "idf (rarity weight)": [round(index.idf(t), 3) for t in probe_terms],
                }
            ),
            hide_index=True,
            width="stretch",
        )

    section_title("Most common terms", "high frequency = low idf = weak evidence")
    common = pd.DataFrame(index.doc_freq.most_common(20), columns=["term", "chunks"]).set_index("term")
    st.bar_chart(common, horizontal=True, color="#e0673a", height=420)

    section_title("See how an article is chunked")
    titles = sorted({c.metadata["title"] for c in index.chunks if c.metadata["title"]})
    title = st.selectbox("Article", titles, label_visibility="collapsed")
    for chunk in (c for c in index.chunks if c.metadata["title"] == title):
        st.code(f"[{chunk.chunk_id}] {chunk.text}", language=None, wrap_lines=True)

with how_tab:
    section_title("The retrieval pipeline", "the R in RAG")
    steps(
        [
            ("Ingest", "archive_search/documents.py turns each news.db row into a Document(text, metadata)."),
            ("Chunk", "chunking.py slides a window of N words with overlap, so each passage is small and self-contained."),
            ("Tokenize", "text.py lowercases, drops stopwords and folds plurals. Queries use the same function."),
            ("Index", "bm25.py counts term frequencies and builds an inverted index: term → chunks."),
            ("Score", "Each chunk sharing a term gets a BM25 score: rare terms weigh more, repeats saturate, long chunks are damped."),
            ("Cite", "Every chunk keeps its document's metadata, so each passage links back to its source."),
        ]
    )
    section_title("What comes next")
    steps(
        [
            ("Embeddings", "Replace keyword matching with vectors so 'car' can find 'vehicle'."),
            ("Vector store", "Persist vectors in Chroma and filter by publisher or date (metadata filtering)."),
            ("LangGraph", "retrieve → grade relevance → answer, with a conditional edge when nothing relevant is found."),
            ("Generation", "Swap the extractive answer node for an LLM that writes a grounded, cited answer."),
        ]
    )
