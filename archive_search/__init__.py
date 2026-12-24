"""Ask the Archive: the *retrieval* half of RAG, built from scratch.

Pipeline:  load documents -> chunk -> index -> filter -> search -> (fuse, rerank) -> cite

No LLM and no search server: the steps are plain Python, NumPy and SQLite so
they can be read and understood. ``evaluate.py`` measures every retriever on
labelled queries. Next: a LangGraph answer node on top of the same retrievers.
"""
