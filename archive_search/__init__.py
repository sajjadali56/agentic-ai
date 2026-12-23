"""Ask the Archive: the *retrieval* half of RAG, built from scratch.

Pipeline:  load documents -> chunk -> tokenize -> BM25 index -> search -> cite

No LLM and no external search library: every step is plain Python so it can
be read and understood. Later steps swap pieces out (embeddings, a vector
store, a LangGraph answer node) without changing the overall shape.
"""
