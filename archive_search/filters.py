"""Metadata filters: limit a search by facts, before anything is ranked.

Ranking first and filtering afterwards can throw away the whole top k, so every
retriever applies the filter *first*. The same rule exists in two forms: Python
for the in-memory indexes (BM25, LSA) and SQL for the vector store. A test
checks that both forms always agree.
"""

import json
from dataclasses import dataclass

from archive_search.chunking import Chunk


@dataclass(frozen=True)
class Filters:
    """Every field that is set must match; the default allows everything."""

    sources: tuple[str, ...] = ()               # publisher names; empty = all
    since: str = ""                             # ISO date, inclusive
    doc_ids: frozenset[str] | None = None       # evaluation: only the labelled articles

    def allows(self, chunk: Chunk) -> bool:
        meta = chunk.metadata
        return (
            (not self.sources or meta.get("source", "") in self.sources)
            and meta.get("published", "") >= self.since     # ISO text sorts by time; "" (no date) sorts first
            and (self.doc_ids is None or chunk.doc_id in self.doc_ids)
        )

    def sql(self) -> tuple[str, dict]:
        """A WHERE condition and its parameters. Values are bound, never pasted into the SQL."""
        conditions, params = ["published >= :since"], {"since": self.since}
        if self.sources:
            conditions.append("source IN (SELECT value FROM json_each(:sources))")
            params["sources"] = json.dumps(self.sources)
        if self.doc_ids is not None:
            conditions.append("doc_id IN (SELECT value FROM json_each(:doc_ids))")
            params["doc_ids"] = json.dumps(sorted(self.doc_ids))
        return " AND ".join(conditions), params
