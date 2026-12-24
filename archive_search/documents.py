"""Step 1 of RAG: ingestion. Turn raw data into uniform Document objects."""

from dataclasses import dataclass, field
from datetime import timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from news_briefing.storage import read_articles


@dataclass(frozen=True)
class Document:
    """One source item. ``metadata`` travels with every chunk so we can cite it."""

    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)


def iso_utc(rss_date: str) -> str:
    """'Tue, 22 Dec 2026 08:52:41 -0500' -> '2026-12-22T13:52:41+00:00'; '' if it can't be read.

    One format and one time zone, so comparing the text compares the time.
    """
    try:
        return parsedate_to_datetime(rss_date).astimezone(timezone.utc).isoformat()
    except (TypeError, ValueError):
        return ""


def load_news_documents(database_path: Path) -> list[Document]:
    """Read the news archive and make one Document per article.

    The title is part of the text because it is the most informative part
    of a news item; the summary adds detail.
    """
    documents = []
    for row in read_articles(database_path):
        title = (row.get("title") or "").strip()
        summary = (row.get("summary") or "").strip()
        documents.append(
            Document(
                doc_id=f"news-{row['id']}",
                text=f"{title}. {summary}" if summary else title,
                metadata={
                    "title": title,
                    "source": row.get("source") or "",
                    "link": row.get("link") or "",
                    "published": iso_utc(row.get("published") or ""),
                },
            )
        )
    return documents
