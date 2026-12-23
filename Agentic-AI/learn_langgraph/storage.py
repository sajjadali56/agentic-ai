import csv
import sqlite3
from pathlib import Path
from typing import Any

from learn_langgraph.state import Article


def init_database(database_path: Path) -> None:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS articles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                title TEXT NOT NULL,
                link TEXT NOT NULL,
                published TEXT,
                summary TEXT,
                fetched_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(source, link)
            )
            """
        )


def save_articles(database_path: Path, articles: list[Article]) -> int:
    if not articles:
        return 0

    with sqlite3.connect(database_path) as connection:
        before = connection.total_changes
        connection.executemany(
            """
            INSERT OR IGNORE INTO articles
            (source, title, link, published, summary)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    article["source"],
                    article["title"],
                    article["link"],
                    article["published"],
                    article["summary"],
                )
                for article in articles
            ],
        )
        return connection.total_changes - before


def export_csv(database_path: Path, csv_path: Path) -> int:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT source, title, link, published, summary, fetched_at
            FROM articles
            ORDER BY source, id
            """
        ).fetchall()

    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["source", "title", "link", "published", "summary", "fetched_at"])
        writer.writerows(rows)

    return len(rows)


def read_articles(database_path: Path) -> list[dict[str, Any]]:
    init_database(database_path)
    with sqlite3.connect(database_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT id, source, title, link, published, summary, fetched_at
            FROM articles
            ORDER BY fetched_at DESC, id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]
