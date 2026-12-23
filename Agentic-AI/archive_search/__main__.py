"""Search the news archive from the terminal.

    pipenv run python -m archive_search "climate summit"              # both methods
    pipenv run python -m archive_search "climate summit" --method lsa
"""

import argparse
import io
import sys

from archive_search.bm25 import BM25Index
from archive_search.chunking import chunk_documents
from archive_search.documents import load_news_documents
from archive_search.lsa import LSAIndex
from archive_search.retriever import Retriever
from news_briefing.nodes import DATABASE_PATH


def show(retriever: Retriever, query: str, top_k: int) -> None:
    print(f"\n=== {retriever.name} ===")
    hits = retriever.search(query, top_k=top_k)
    if not hits:
        print("No results.")
    for number, hit in enumerate(hits, start=1):
        meta = hit.chunk.metadata
        why = ", ".join(f"{k}={v:.2f}" for k, v in hit.contributions.items())
        print(f"[{number}] {hit.score:.3f}  {meta['source']}: {meta['title']}")
        print(f"     why: {why}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the news archive.")
    parser.add_argument("query", nargs="*")
    parser.add_argument("--method", choices=["bm25", "lsa", "both"], default="both")
    parser.add_argument("-k", "--top-k", type=int, default=5)
    parser.add_argument("--topics", type=int, default=100, help="LSA dimensions")
    args = parser.parse_args()
    query = " ".join(args.query) or input("Query: ")

    documents = load_news_documents(DATABASE_PATH)
    chunks = chunk_documents(documents)
    print(f"{len(documents)} documents · {len(chunks)} chunks")

    if args.method in ("bm25", "both"):
        show(BM25Index(chunks), query, args.top_k)
    if args.method in ("lsa", "both"):
        lsa = LSAIndex(chunks, n_topics=args.topics)
        show(lsa, query, args.top_k)
        related = ", ".join(term for term, _ in lsa.related_terms(query, 10))
        print(f"\nLSA reads the query as related to: {related}")


if __name__ == "__main__":
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")   # Windows consoles default to cp1252
    main()
