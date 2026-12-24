"""Ask the Archive page: six retrievers, one archive, one interface.

BM25 (keywords) · LSA (classic-ML topics) · BERT (pre-trained) · Sentence-BERT (fine-tuned)
Hybrid (BM25 + Sentence-BERT) · Reranker (cross-encoder over Hybrid)
"""

import numpy as np
import pandas as pd
import streamlit as st

from archive_search.catalog import BY_KEY, RETRIEVERS, RetrieverSpec
from archive_search.chunking import DEFAULT_OVERLAP, DEFAULT_SIZE, Chunk, chunk_documents
from archive_search.documents import load_news_documents
from archive_search.evaluate import evaluate, judged_only, load_labels
from archive_search.filters import Filters
from archive_search.hybrid import CANDIDATES
from archive_search.retriever import Hit, Retriever
from archive_search.text import DEFAULT_STEMMER, STEMMERS, STOPWORDS, WORD_RE, get_normaliser, tokenize
from news_briefing.nodes import DATABASE_PATH
from ui.components import (
    control_panel,
    empty_state,
    field_label,
    found_matrix,
    hero,
    highlight,
    model_card,
    pill_row,
    quote,
    search_results,
    section_title,
    stat_tiles,
    status_strip,
    steps,
)

QUERY, EXAMPLE, REPORT = "archive.query", "archive.example", "archive.report"
EXAMPLES = ["ceasefire talks", "global warming", "election results", "economy inflation", "holiday celebrations"]


# ---------------------------------------------------------------- cached data and indexes
# db_version (news.db mtime) invalidates everything when new articles arrive.

@st.cache_resource(show_spinner="Chunking the archive…")
def load_chunks(size: int, overlap: int, db_version: float) -> tuple[int, list[Chunk]]:
    documents = load_news_documents(DATABASE_PATH)
    return len(documents), chunk_documents(documents, size, overlap)


@st.cache_resource(show_spinner=False)
def get_retriever(key: str, size: int, overlap: int, db_version: float, options: tuple) -> Retriever:
    """``options`` holds only the settings this retriever uses (see RetrieverSpec.uses)."""
    return BY_KEY[key].build(load_chunks(size, overlap, db_version)[1], **dict(options))


def threshold_key(spec: RetrieverSpec) -> str:
    return f"archive.min.{spec.key}"


def threshold(spec: RetrieverSpec) -> float | None:
    if spec.min_score is None:
        return None
    return st.session_state.get(threshold_key(spec), spec.min_score)


def run_search(spec: RetrieverSpec, retriever: Retriever, query: str) -> list[Hit]:
    extra = {} if spec.min_score is None else {"min_score": threshold(spec)}
    return retriever.search(query, top_k=top_k, one_per_document=one_per_doc, where=where, **extra)


def model_stats(spec: RetrieverSpec, retriever) -> str:
    if spec.key == "bm25":
        return f"{retriever.vocabulary_size:,} terms"
    if spec.key == "lsa":
        return f"{retriever.n_topics} topics · {100 * retriever.variance_kept:.0f}% variance"
    if spec.key == "hybrid":
        return " + ".join(parent.name for parent in retriever.parents)
    if spec.key == "rerank":
        return f"reorders {retriever.base.name}'s top {CANDIDATES}"
    return f"{retriever.dimensions} dims · max {retriever.max_tokens} tokens"


def show_model_card(spec: RetrieverSpec, retriever=None) -> None:
    model_card(
        spec.name, spec.family, spec.kind, spec.description, spec.strength, spec.weakness,
        spec.footprint, model_stats(spec, retriever) if retriever is not None else "",
    )


def use_example() -> None:
    # Runs only when a pill is clicked, so typing a custom query isn't overwritten.
    if st.session_state.get(EXAMPLE):
        st.session_state[QUERY] = st.session_state[EXAMPLE]


# ---------------------------------------------------------------- header and inputs

hero(
    eyebrow="Module · RAG retrieval lab · six models",
    title="Ask the Archive",
    subtitle=(
        "One archive, one question, six retrievers: from a 1990s formula to hybrid search with a "
        "reranker. See what each finds, why, and how well it scores on labelled questions."
    ),
    docked=DATABASE_PATH.exists(),
)

if not DATABASE_PATH.exists():
    empty_state("🗄️", "No archive yet", "Run the News Briefing module first to collect articles.")
    st.stop()

with control_panel("archive"):
    query = st.text_input(
        "Question", key=QUERY, placeholder="Ask about anything in the archive, e.g. 'peace negotiations'",
        label_visibility="collapsed", icon=":material/search:",
    )
    st.pills("Try", EXAMPLES, key=EXAMPLE, on_change=use_example, label_visibility="collapsed")

    field_label("Models to compare")
    enabled_names = st.pills(
        "Models", [s.name for s in RETRIEVERS], selection_mode="multi",
        default=[s.name for s in RETRIEVERS], key="archive.models", label_visibility="collapsed",
    )
    publishers_column, since_column, settings_column = st.columns([5, 2.4, 2], gap="medium")
    with settings_column:
        field_label("Fine-tune")
        with st.popover("Search settings", icon=":material/tune:", width="stretch"):
            field_label("Results")
            top_k = st.slider("Results per model (top k)", 1, 15, 5)
            one_per_doc = st.toggle("One result per article", value=True)
            field_label("Chunking (all models)")
            chunk_size = st.slider("Chunk size (words)", 10, 120, DEFAULT_SIZE, step=5)
            overlap = st.slider("Overlap (words)", 0, chunk_size - 5, min(DEFAULT_OVERLAP, chunk_size - 5))
            field_label("Word-based models")
            stemmer = st.selectbox(
                "Stemmer (BM25, LSA, Hybrid)", list(STEMMERS), index=list(STEMMERS).index(DEFAULT_STEMMER)
            )
            n_topics = st.slider("LSA topics", 5, 200, 100, step=5)

    version = DATABASE_PATH.stat().st_mtime
    n_documents, chunks = load_chunks(chunk_size, overlap, version)
    with publishers_column:
        field_label("Publishers")
        chosen_sources = st.multiselect(
            "Publishers", sorted({c.metadata["source"] for c in chunks}), key="archive.sources",
            placeholder="All publishers", label_visibility="collapsed",
        )
    with since_column:
        field_label("Published since")
        since = st.date_input(
            "Published since (UTC)", value=None, key="archive.since", format="YYYY-MM-DD", label_visibility="collapsed"
        )
    where = Filters(sources=tuple(chosen_sources), since=since.isoformat() if since else "")
    status_strip([
        (n_documents, "articles"),
        (f"{sum(where.allows(c) for c in chunks)} of {len(chunks)}", "chunks searched"),
        (f"{chunk_size}/{overlap}", "words/overlap"),
        (stemmer, "stemmer"),
        (f"top {top_k}", "per model"),
    ])

settings = {"stemmer": stemmer, "n_topics": n_topics}
specs = [s for s in RETRIEVERS if s.name in (enabled_names or [])]

if len(chunks) < 3:
    empty_state("🗄️", "The archive is too small", "Run the News Briefing module first to collect articles.")
    st.stop()
if not specs:
    empty_state("🧩", "No model selected", "Pick at least one model in the panel above.")
    st.stop()

retrievers: dict[str, Retriever] = {}
for spec in specs:
    options = tuple((name, settings[name]) for name in spec.uses)
    with st.spinner(f"Preparing {spec.name}… (the first run may download the model and embed every chunk)"):
        try:
            retrievers[spec.key] = get_retriever(spec.key, chunk_size, overlap, version, options)
        except Exception as exc:  # noqa: BLE001 - e.g. no internet for the first model download
            st.warning(f"{spec.name} could not be loaded: {exc}")
specs = [s for s in specs if s.key in retrievers]

normalise = get_normaliser(stemmer)
terms = set(tokenize(query, stemmer)) if query else set()
results: dict[str, list[Hit]] = {s.key: run_search(s, retrievers[s.key], query) for s in specs} if query else {}

# Which models found each article (doc_id -> {model_key: rank})
found: dict[str, dict[str, int]] = {}
for key, hits in results.items():
    for rank, hit in enumerate(hits, start=1):
        found.setdefault(hit.chunk.doc_id, {})[key] = rank


def badges(hit: Hit, model_key: str) -> list[tuple[str, str]]:
    out = []
    if terms and not terms & set(tokenize(hit.chunk.text, stemmer)):
        out.append(("found by meaning", "planned"))
    if len(specs) > 1 and set(found.get(hit.chunk.doc_id, {})) == {model_key}:
        out.append((f"only {BY_KEY[model_key].name}", "beta"))
    return out


def show_hits(spec: RetrieverSpec, hits: list[Hit]) -> None:
    best = hits[0]
    section_title("Best passage", f"{spec.name} · the top chunk, quoted verbatim")
    quote(
        highlight(best.chunk.text, terms, normalise),
        f"[1] {best.chunk.metadata['source']} · {best.chunk.metadata['title']}",
    )
    section_title("Sources", f"{len(hits)} ranked by {spec.score_label}")
    search_results(
        {
            "number": number,
            "score": hit.score,
            "max_score": best.score,
            "title": hit.chunk.metadata["title"],
            "source": hit.chunk.metadata["source"],
            "published": hit.chunk.metadata["published"],
            "link": hit.chunk.metadata["link"],
            "chunk_label": f"{hit.chunk.metadata['published'][:10]} · {hit.chunk.chunk_id}",
            "body_html": highlight(hit.chunk.text, terms, normalise),
            "terms": hit.contributions,
            "badges": badges(hit, spec.key),
        }
        for number, hit in enumerate(hits, start=1)
    )


# ---------------------------------------------------------------- tabs

tab_labels = [":material/compare: All models"] + [s.name for s in specs] + [
    ":material/monitoring: Evaluation", ":material/biotech: Inspect", ":material/school: How it works"
]
tabs = st.tabs(tab_labels)
all_tab, model_tabs, evaluation_tab, inspect_tab, how_tab = tabs[0], tabs[1:-3], tabs[-3], tabs[-2], tabs[-1]

with all_tab:
    if query and not terms and any(s.key in ("bm25", "lsa") for s in specs):
        st.caption("Every word was a stopword, so BM25 and LSA have nothing to match; the BERT models still try.")

    if query:
        everyone = sum(1 for ranks in found.values() if len(ranks) == len(specs))
        if found:
            section_title("Which model found what", "#rank in that model's list · sorted by agreement · Hybrid and Reranker reuse the others' results")
            meta = {hit.chunk.doc_id: hit.chunk.metadata for hits in results.values() for hit in hits}
            rows = sorted(
                (
                    {"title": meta[d]["title"], "source": meta[d]["source"], "link": meta[d]["link"], "ranks": r}
                    for d, r in found.items()
                ),
                key=lambda row: (-len(row["ranks"]), sum(row["ranks"].values()) / len(row["ranks"])),
            )
            found_matrix(rows, [(s.key, s.name) for s in specs])
            section_title("At a glance", "articles found per model")
            stat_tiles(
                [(s.name, len(results[s.key]), f"{sum(1 for r in found.values() if set(r) == {s.key})} only here")
                 for s in specs]
                + [("Found by all", everyone, "strongest evidence")]
            )
        else:
            empty_state("🤷", "Nobody found anything", "Try another query, clear the filters, or lower the thresholds in the model tabs.")

    section_title("Meet the models", "open a model's tab for its own ranked results")
    for start in range(0, len(specs), 3):
        for column, spec in zip(st.columns(3, gap="small"), specs[start:start + 3]):
            with column:
                show_model_card(spec, retrievers[spec.key])

for tab, spec in zip(model_tabs, specs):
    with tab:
        show_model_card(spec, retrievers[spec.key])
        if spec.min_score is not None:
            st.slider(
                f"Minimum cosine similarity for {spec.name}", -0.2 if spec.key == "bert" else 0.0, 0.95,
                spec.min_score, step=0.05, key=threshold_key(spec),
                help="Dense retrievers score every chunk, so a threshold decides what counts as relevant.",
            )
        if not query:
            empty_state("🔎", "Ask a question", "Results from this model will appear here.")
        elif not results.get(spec.key):
            empty_state("🤷", "No results", "No shared words (BM25), nothing above the threshold, or the filters exclude everything.")
        else:
            show_hits(spec, results[spec.key])

with evaluation_tab:
    labels, labelled_up_to = load_labels()
    answerable = sum(1 for label in labels if label.relevant)
    st.caption(
        f"Scores the selected models with your current settings on {len(labels)} hand-labelled queries: {answerable} "
        f"with known answers and {len(labels) - answerable} that nothing in the archive answers. "
        "The publisher and date filters are not applied here."
    )
    signature = (chunk_size, overlap, version, stemmer, n_topics, tuple((s.key, threshold(s)) for s in specs))
    if st.button("Run evaluation", key="archive.evaluate", type="primary", icon=":material/play_arrow:"):
        judged = judged_only(chunks, labelled_up_to)
        reports = {}
        for spec in specs:
            with st.spinner(f"Scoring {spec.name}…"):
                reports[spec.name] = evaluate(retrievers[spec.key], labels, judged, threshold(spec))
        st.session_state[REPORT] = (signature, reports)

    if REPORT not in st.session_state:
        empty_state("📏", "Not measured yet", "Run the evaluation, then change one setting and run it again.")
    else:
        measured_with, reports = st.session_state[REPORT]
        if measured_with != signature:
            st.info("The settings have changed since this run. Run it again to score them.")
        section_title("Scores", "higher is better, except false answers and time")
        st.dataframe(
            pd.DataFrame([
                {
                    "model": name,
                    "recall@5": round(report.recall(), 3),
                    "nDCG@5": round(report.ndcg, 3),
                    "MRR": round(report.mrr, 3),
                    "recall: names": round(report.recall("name"), 3),
                    "recall: meaning": round(report.recall("meaning"), 3),
                    "false answers": "{}/{}".format(*report.false_answers),
                    "ms per query": round(report.ms_per_query),
                }
                for name, report in reports.items()
            ]),
            hide_index=True, width="stretch",
        )
        st.caption(
            f"With only {answerable} answerable queries, one query going from 0 to 1 moves recall@5 by "
            f"{1 / answerable:.2f}. Treat smaller differences as a tie."
        )
        section_title("recall@5 per query", "1 = every relevant article is in the top 5")
        per_query = [report.answerable() for report in reports.values()]
        st.dataframe(
            pd.DataFrame({
                "query": [r.label.query for r in per_query[0]],
                "kind": [r.label.kind for r in per_query[0]],
                **{name: [round(r.recall, 2) for r in rows] for name, rows in zip(reports, per_query)},
            }),
            hide_index=True, width="stretch",
        )

with inspect_tab:
    probe = query or "Ceasefire talks resumed as negotiators met"
    st.caption(f"Inspecting: “{probe}”")

    section_title("Stemmers side by side", "how each one reduces your words (BM25 & LSA only)")
    raw = list(dict.fromkeys(w for w in WORD_RE.findall(probe.casefold()) if w not in STOPWORDS)) or ["elections"]
    st.dataframe(
        pd.DataFrame({"word": raw, **{name: [get_normaliser(name)(w) for w in raw] for name in STEMMERS}}),
        hide_index=True, width="stretch",
    )

    neural = [s for s in specs if s.key in ("bert", "sbert")]
    if neural:
        section_title("How BERT reads it", "WordPiece sub-word tokens: no stemming, no stopword removal")
        pill_row(retrievers[neural[0].key].wordpieces(probe))

    dense = [s for s in specs if s.key in ("lsa", "bert", "sbert")]
    if dense:
        section_title("Score distributions", "cosine of the query against every chunk")
        st.caption(
            "A useful retriever spreads scores out: a few high, most low. "
            "Plain BERT bunches everything together, which is why its ranking is noisy."
        )
        bins = np.linspace(-0.2, 1.0, 25)
        distributions, summary = {}, []
        for spec in dense:
            retriever = retrievers[spec.key]
            q = retriever.embed(probe)
            if q is None:
                continue
            scores = retriever.vectors @ q
            counts, _ = np.histogram(scores, bins=bins)
            distributions[spec.name] = counts
            summary.append({"model": spec.name, "min": scores.min(), "median": np.median(scores),
                            "max": scores.max(), "spread (max − median)": scores.max() - np.median(scores)})
        if distributions:
            frame = pd.DataFrame(distributions, index=[f"{b:.2f}" for b in bins[:-1]])
            st.bar_chart(frame, stack=False, height=320)
            st.dataframe(pd.DataFrame(summary).round(3), hide_index=True, width="stretch")

    if "lsa" in retrievers:
        lsa = retrievers["lsa"]
        related = lsa.related_terms(probe, 15)
        if related:
            section_title("LSA: words nearest the query", "query vector projected back into word space")
            pill_row(term for term, _ in related)
        section_title("LSA: the topics it learned", "each SVD axis has a + and a − end")
        st.dataframe(pd.DataFrame(lsa.topics()[:25]), hide_index=True, width="stretch", height=380)

    if "bm25" in retrievers:
        bm25 = retrievers["bm25"]
        probe_terms = list(dict.fromkeys(tokenize(probe, stemmer)))
        if probe_terms:
            section_title("BM25: query terms", "rare terms get a higher idf weight")
            st.dataframe(
                pd.DataFrame({
                    "term": probe_terms,
                    "chunks containing it": [bm25.doc_freq.get(t, 0) for t in probe_terms],
                    "idf": [round(bm25.idf(t), 3) for t in probe_terms],
                }),
                hide_index=True, width="stretch",
            )

    section_title("See how an article is chunked")
    titles = sorted({c.metadata["title"] for c in chunks if c.metadata["title"]})
    title = st.selectbox("Article", titles, label_visibility="collapsed")
    for chunk in (c for c in chunks if c.metadata["title"] == title):
        st.code(f"[{chunk.chunk_id}] {chunk.text}", language=None, wrap_lines=True)

with how_tab:
    section_title("One interface, six retrievers", "archive_search/catalog.py")
    steps(
        [
            ("Shared front half", "documents.py → chunking.py: every model indexes exactly the same chunks."),
            ("Retriever protocol", "retriever.py: anything with .search(query, top_k) → list[Hit] plugs in."),
            ("BM25", "text.py tokenizes and stems; bm25.py scores chunks that share a term with the query."),
            ("LSA", "TF-IDF → SVD keeps k topics; cosine similarity in topic space finds related words."),
            ("BERT", "WordPiece tokens → 12 transformer layers → average the token vectors → cosine."),
            ("Sentence-BERT", "Same pipeline, but the model was fine-tuned so similar sentences land close together."),
            ("Vector store", "store.py keeps chunk vectors in SQLite; a sync embeds only new or changed chunks."),
            ("Filters", "filters.py limits publisher and date before ranking, the same way for every model."),
            ("Hybrid", "hybrid.py adds 1 / (60 + rank) from BM25 and Sentence-BERT."),
            ("Reranker", "A cross-encoder reads the question with each of Hybrid's top 20 and reorders them."),
            ("Evaluation", "evaluate.py scores every model on labelled_queries.json."),
        ]
    )
    section_title("What comes next")
    steps(
        [
            ("LangGraph", "retrieve → grade relevance → answer, with a conditional edge when nothing is relevant."),
            ("Generation", "An LLM writes the answer from the retrieved chunks and cites them as [n]."),
        ]
    )
