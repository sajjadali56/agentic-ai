"""Step 1 of RAG: ingestion. Turn raw data into uniform Document objects."""

from dataclasses import dataclass, field
from pathlib import Path

from news_briefing.storage import read_articles


@dataclass(frozen=True)
class Document:
    """One source item. ``metadata`` travels with every chunk so we can cite it."""

    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)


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
                    "published": row.get("published") or "",
                },
            )
        )
    return documents
