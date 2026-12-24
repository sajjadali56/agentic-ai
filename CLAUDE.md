# CLAUDE.md

Personal learning project: LangGraph agents with a Streamlit "hub" front end.
It will grow from the RSS news graph to local LLMs (Ollama), then hosted models.

## Commands

```sh
pipenv install                          # deps from Pipfile (Python 3.11)
pipenv run streamlit run app.py         # the hub UI
pipenv run python -m news_briefing.graph   # news graph in the terminal
pipenv run python tests/smoke_test.py   # render every registered page headlessly
pipenv run python tests/test_archive_search.py   # retrieval unit tests + page query test
pipenv run python -m archive_search "query" -m bm25 sbert   # any of bm25 lsa bert sbert hybrid rerank; --source, --since filter
pipenv run python -m archive_search.evaluate --misses   # recall@5, nDCG@5, MRR per retriever on labelled queries
pipenv run python tests/test_store_and_evaluation.py   # store, filters, fusion, metrics (no model loaded)
cd docs/learning && latexmk -pdf handbook.tex && latexmk -c   # rebuild handbook (MiKTeX)
```

## Architecture

- `app.py`: entry only. Page config, `apply_styles()`, logo, and `st.navigation` built from the registry.
- `ui/registry.py`: **the one place to register a page** (`Module` dataclass, `MODULES` list). Nav, home cards and the smoke test all read from it.
- `ui/styles.py`: global CSS design system (CSS variables + classes). `.streamlit/config.toml` themes native widgets, including the dark `[theme.sidebar]`.
- `ui/components.py`: HTML building blocks (`hero`, `stat_tiles`, `module_card`, `article_grid`, `steps`, `callout`, `graph_diagram`, ...).
- `views/`: one script per page. `views/_template.py` is the starter for new modules.
- `news_briefing/`: LangGraph package (state, nodes, routers, builder, RSS parser, SQLite storage). No Streamlit imports here.
- `archive_search/`: RAG retrieval lab, no LLM; reads `news.db`. Shared front half (documents -> chunking), `text.py` (tokenizer + NLTK stemmers, for word-based models only), retrievers behind the `Retriever` protocol in `retriever.py`: `bm25.py` (sparse), `lsa.py` (TF-IDF + SVD), `embeddings.py` (BERT / Sentence-BERT via sentence-transformers), `hybrid.py` (RRF over BM25 + Sentence-BERT, and a cross-encoder reranker over that). `store.py` is the SQLite vector store (`.cache/vectors.db`, key = model + chunking + chunk_id; `sync()` embeds only new or changed chunks). `filters.py`: publisher/date filters passed to every `search(where=...)`, applied before ranking. `evaluate.py` + `labelled_queries.json`: metrics on hand-labelled queries. `catalog.py` lists every retriever (info-card text, `uses` settings, `build`, default `min_score`); the page and CLI are generated from it, so a new model = one `RetrieverSpec`.
- `agent/`, `basics/`: early LangChain / Ollama experiments.
- `docs/learning/handbook.tex`: study guide to agentic AI + map of this code (parts, chapters, "Check yourself" answers in an appendix); `handbook.pdf` is the built copy.
- `docs/learning/examples/`: small runnable scripts the handbook includes via `\example{name}{caption}`, together with their saved output in `examples/output/`.

## Conventions

- Keep graph or business logic in its own package and keep `views/*.py` presentation-only.
- New module: create a package, copy `views/_template.py`, add a `Module(...)` to `ui/registry.py`, run the smoke test, and add a handbook section.
- Page inputs go on the page, in `control_panel("<key>")` right after `hero(..., docked=True)`; rarely used settings go in a popover there. The sidebar is for navigation only.
- Session-state keys are namespaced by module key (`"news.state"`), never bare names.
- Components: escape all data with `esc()`, build HTML as compact strings (no indentation or blank lines, or Markdown breaks it), and use classes from `styles.py` instead of inline styles.
- Use the current Streamlit API (`width="stretch"`, not the deprecated `use_container_width`).
- Nodes return partial state updates. List keys are overwritten unless a reducer is declared.
- Code inside `interrupt()` nodes re-runs on resume, so keep side effects after the interrupt or in another node.
- When adding or changing a component, update `docs/learning/handbook.tex` and rebuild the PDF.
- Never read or print `.env` (API keys).
- Dense-model thresholds are model-specific (`RetrieverSpec.min_score`); never share one cosine threshold across models.
- A new retriever or changed default stays only if `archive_search.evaluate` shows recall@5 or nDCG@5 improving and neither dropping. Label queries by reading articles, never from search results; raise `labelled_up_to` only after judging every newer article.
- `Filters.allows` (Python) and `Filters.sql` must stay equivalent; a test compares them. Tests must use a temporary `VectorStore`, never the default path.
- Before stating a model-behaviour claim in docs or UI text, measure it on the archive.
- Handbook examples: when adding or changing one, run it and regenerate its `examples/output/*.txt` (command in `examples/README.md`); keep example files ASCII-only (pdflatex listings).
