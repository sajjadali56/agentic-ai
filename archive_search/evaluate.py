"""Measure retrievers on hand-labelled queries instead of judging by eye.

    pipenv run python -m archive_search.evaluate                          # every model
    pipenv run python -m archive_search.evaluate -m sbert hybrid --misses # and what each one missed
    pipenv run python -m archive_search.evaluate --size 60 --overlap 15   # try other chunk settings

recall@5   share of the relevant articles that reach the top 5 (for RAG the most important one)
nDCG@5     the same idea, but a relevant article counts more the higher it is
MRR        1 / rank of the first relevant article
false      no-answer queries that still got a result (lower is better)
"""

import argparse
import io
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from archive_search.catalog import BY_KEY, RETRIEVERS
from archive_search.chunking import DEFAULT_OVERLAP, DEFAULT_SIZE, chunk_documents
from archive_search.documents import load_news_documents
from archive_search.filters import Filters
from archive_search.retriever import Retriever
from archive_search.text import DEFAULT_STEMMER, STEMMERS
from news_briefing.nodes import DATABASE_PATH

LABELS_PATH = Path(__file__).with_name("labelled_queries.json")


# ---------------------------------------------------------------- metrics

def recall_at(k: int, ranked: Sequence[str], relevant: frozenset[str]) -> float:
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def reciprocal_rank(ranked: Sequence[str], relevant: frozenset[str]) -> float:
    return next((1 / rank for rank, doc in enumerate(ranked, start=1) if doc in relevant), 0.0)


def ndcg_at(k: int, ranked: Sequence[str], relevant: frozenset[str]) -> float:
    dcg = sum(1 / math.log2(rank + 1) for rank, doc in enumerate(ranked[:k], start=1) if doc in relevant)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal


# ---------------------------------------------------------------- data

@dataclass(frozen=True)
class LabelledQuery:
    query: str
    kind: str                     # "name", "meaning" or "none" (no answer in the archive)
    relevant: frozenset[str]


@dataclass(frozen=True)
class QueryResult:
    label: LabelledQuery
    ranked: tuple[str, ...]       # doc ids, best first

    @property
    def recall(self) -> float:
        return recall_at(5, self.ranked, self.label.relevant)


@dataclass(frozen=True)
class Report:
    results: tuple[QueryResult, ...]
    ms_per_query: float

    def answerable(self, kind: str | None = None) -> list[QueryResult]:
        return [r for r in self.results if r.label.relevant and kind in (None, r.label.kind)]

    def recall(self, kind: str | None = None) -> float:
        return _mean([r.recall for r in self.answerable(kind)])

    @property
    def ndcg(self) -> float:
        return _mean([ndcg_at(5, r.ranked, r.label.relevant) for r in self.answerable()])

    @property
    def mrr(self) -> float:
        return _mean([reciprocal_rank(r.ranked, r.label.relevant) for r in self.answerable()])

    @property
    def false_answers(self) -> tuple[int, int]:
        """(no-answer queries that got a result, all no-answer queries)"""
        nothing = [r for r in self.results if not r.label.relevant]
        return sum(1 for r in nothing if r.ranked), len(nothing)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def load_labels(path: Path = LABELS_PATH) -> tuple[list[LabelledQuery], int]:
    """The labelled queries, and the highest article id that was judged."""
    data = json.loads(path.read_text(encoding="utf-8"))
    labels = [
        LabelledQuery(q["query"], q["kind"], frozenset(f"news-{i}" for i in q["relevant"])) for q in data["queries"]
    ]
    return labels, data["labelled_up_to"]


def judged_only(chunks: Sequence, labelled_up_to: int) -> Filters:
    """Newer articles were never judged; counting them as wrong would be unfair."""
    return Filters(doc_ids=frozenset(c.doc_id for c in chunks if int(c.doc_id.split("-")[1]) <= labelled_up_to))


# ---------------------------------------------------------------- evaluation

def evaluate(retriever: Retriever, labels: list[LabelledQuery], where: Filters, min_score: float | None = None) -> Report:
    extra = {} if min_score is None else {"min_score": min_score}
    retriever.search("warm up", where=where, **extra)         # don't time one-off loading
    started = time.perf_counter()
    results = tuple(
        QueryResult(label, tuple(h.chunk.doc_id for h in retriever.search(label.query, top_k=5, where=where, **extra)))
        for label in labels
    )
    return Report(results, 1000 * (time.perf_counter() - started) / len(labels))


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the retrievers on labelled queries.")
    parser.add_argument("-m", "--models", nargs="+", choices=list(BY_KEY), default=list(BY_KEY))
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE, help="chunk size in words")
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--topics", type=int, default=100, help="LSA dimensions")
    parser.add_argument("--stemmer", choices=list(STEMMERS), default=DEFAULT_STEMMER)
    parser.add_argument("--misses", action="store_true", help="list the relevant articles each model missed")
    args = parser.parse_args()
    settings = {"stemmer": args.stemmer, "n_topics": args.topics}

    chunks = chunk_documents(load_news_documents(DATABASE_PATH), args.size, args.overlap)
    titles = {c.doc_id: c.metadata["title"] for c in chunks}
    labels, labelled_up_to = load_labels()
    where = judged_only(chunks, labelled_up_to)
    print(f"{len(labels)} queries · {len(where.doc_ids)} judged articles · {len(chunks)} chunks ({args.size}/{args.overlap})")
    print(f"\n{'model':<15}{'recall@5':>9}{'nDCG@5':>8}{'MRR':>7}{'names':>8}{'meaning':>9}{'false':>7}{'ms':>7}")
    reports = {}
    for spec in (s for s in RETRIEVERS if s.key in args.models):
        retriever = spec.build(chunks, **{name: settings[name] for name in spec.uses})
        report = reports[spec.name] = evaluate(retriever, labels, where, spec.min_score)
        wrong, total = report.false_answers
        print(
            f"{spec.name:<15}{report.recall():>9.3f}{report.ndcg:>8.3f}{report.mrr:>7.3f}{report.recall('name'):>8.3f}"
            f"{report.recall('meaning'):>9.3f}{f'{wrong}/{total}':>7}{report.ms_per_query:>7.0f}"
        )
    if args.misses:
        for name, report in reports.items():
            print(f"\n=== {name} missed ===")
            for result in report.answerable():
                for doc_id in sorted(result.label.relevant.difference(result.ranked)):
                    print(f"  {result.label.query!r}: {doc_id} {titles.get(doc_id, '(not in the archive)')[:70]}")


if __name__ == "__main__":
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
