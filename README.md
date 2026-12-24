# Agentic AI Lab

A growing collection of LangGraph experiments with a Streamlit front end.
Each project is a self-contained module: a graph, a view, and notes on how it works.

| Module | Status | What it shows |
| --- | --- | --- |
| News Briefing | live | Multi-source RSS graph, conditional routing, human-in-the-loop `interrupt`, SQLite de-duplication |
| Ask the Archive | beta | RAG retrieval lab: BM25, LSA, BERT, Sentence-BERT, hybrid search and a reranker on the same archive, a SQLite vector store, publisher and date filters, citations, and an evaluation on hand-labelled queries |
| LLM Lab | planned | Local models with Ollama, then hosted models |

## Run

```sh
pipenv install
pipenv run streamlit run app.py          # hub UI
pipenv run python -m news_briefing.graph # news graph in the terminal
pipenv run python tests/smoke_test.py    # headless check of every page
pipenv run python -m archive_search.evaluate  # score every retriever
```

## Add a module

1. Put the logic in its own package (see `news_briefing/`).
2. Copy `views/_template.py` to `views/<name>.py`.
3. Register it in `ui/registry.py`. Navigation and the overview cards update automatically.

## Learn

`docs/learning/handbook.pdf` explains every component: LangGraph state, nodes, edges,
checkpointers, interrupts, the Streamlit architecture and the Ollama roadmap.
Rebuild it with `latexmk -pdf handbook.tex` from `docs/learning/`.
