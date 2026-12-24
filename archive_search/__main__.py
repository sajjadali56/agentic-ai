"""Search the news archive from the terminal with any of the catalog's retrievers.

    pipenv run python -m archive_search "ceasefire talks"                 # every model
    pipenv run python -m archive_search "ceasefire talks" -m bm25 sbert   # pick some
    pipenv run python -m archive_search "election" -m lsa --topics 20 --stemmer porter
    pipenv run python -m archive_search "talks" --source "BBC News" --since 2026-12-22
"""

import argparse
import io
import sys

from archive_search.catalog import BY_KEY, RETRIEVERS
from archive_search.chunking import chunk_documents
from archive_search.documents import load_news_documents
from archive_search.filters import Filters
from archive_search.text import DEFAULT_STEMMER, STEMMERS
from news_briefing.nodes import DATABASE_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the news archive.")
    parser.add_argument("query", nargs="*")
    parser.add_argument("-m", "--models", nargs="+", choices=list(BY_KEY), default=list(BY_KEY))
    parser.add_argument("-k", "--top-k", type=int, default=5)
    parser.add_argument("--topics", type=int, default=100, help="LSA dimensions")
    parser.add_argument("--stemmer", choices=list(STEMMERS), default=DEFAULT_STEMMER)
    parser.add_argument("--source", nargs="+", default=[], help="only these publishers")
    parser.add_argument("--since", default="", help="only articles from this ISO date on, e.g. 2026-12-22")
    args = parser.parse_args()
    where = Filters(sources=tuple(args.source), since=args.since)
    query = " ".join(args.query) or input("Query: ")
    settings = {"stemmer": args.stemmer, "n_topics": args.topics}

    documents = load_news_documents(DATABASE_PATH)
    chunks = chunk_documents(documents)
    print(f"{len(documents)} documents · {len(chunks)} chunks")

    for spec in (s for s in RETRIEVERS if s.key in args.models):
        retriever = spec.build(chunks, **{name: settings[name] for name in spec.uses})
        print(f"\n=== {spec.name}  ({spec.family}) ===")
        threshold = {} if spec.min_score is None else {"min_score": spec.min_score}   # same defaults as the page
        hits = retriever.search(query, top_k=args.top_k, where=where, **threshold)
        if not hits:
            print("No results.")
        for number, hit in enumerate(hits, start=1):
            meta = hit.chunk.metadata
            print(f"[{number}] {hit.score:.3f}  {meta['published'][:10]}  {meta['source']}: {meta['title']}")
            if hit.contributions:
                print("     why: " + ", ".join(f"{k}={v:.3g}" for k, v in hit.contributions.items()))


if __name__ == "__main__":
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")   # Windows consoles default to cp1252
    main()
