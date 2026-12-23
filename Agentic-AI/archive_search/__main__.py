"""Search the news archive from the terminal.

    pipenv run python -m archive_search "climate summit"
"""

import io
import sys

from archive_search.bm25 import BM25Index
from archive_search.chunking import chunk_documents
from archive_search.documents import load_news_documents
from news_briefing.nodes import DATABASE_PATH


def main(query: str) -> None:
    documents = load_news_documents(DATABASE_PATH)
    index = BM25Index(chunk_documents(documents))
    print(f"{len(documents)} documents · {len(index.chunks)} chunks · {index.vocabulary_size} terms\n")

    hits = index.search(query, top_k=5)
    if not hits:
        print("No chunk shares a term with the query.")
    for number, hit in enumerate(hits, start=1):
        meta = hit.chunk.metadata
        terms = ", ".join(f"{t}={s:.2f}" for t, s in hit.contributions.items())
        print(f"[{number}] {hit.score:.2f}  {meta['source']}: {meta['title']}")
        print(f"     terms: {terms}")
        print(f"     {meta['link']}\n")


if __name__ == "__main__":
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")   # Windows consoles default to cp1252
    main(" ".join(sys.argv[1:]) or input("Query: "))
