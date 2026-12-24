"""Module registry: the single place where hub pages are declared.

To add a new component to the app:
    1. Create a page script in ``views/`` (copy ``views/_template.py``).
    2. Add a ``Module`` entry to ``MODULES`` below.
That's it. Navigation, the home page cards and the sidebar all read from here.
"""

from dataclasses import dataclass, field
from typing import Literal

Status = Literal["live", "beta", "planned"]


@dataclass(frozen=True)
class Module:
    key: str                      # unique id, also used as the URL path
    title: str                    # shown in navigation and on cards
    emoji: str                    # card icon
    icon: str                     # Material icon for the sidebar nav
    script: str                   # path to the page script, relative to the project root
    summary: str                  # one or two sentences for the home card
    section: str = "Projects"     # navigation group heading
    status: Status = "live"
    tags: tuple[str, ...] = field(default_factory=tuple)


MODULES: list[Module] = [
    Module(
        key="news",
        title="News Briefing",
        emoji="📰",
        icon=":material/newspaper:",
        script="views/news.py",
        summary=(
            "A LangGraph workflow that walks RSS feeds source by source, pauses for a "
            "human decision when a feed fails, and archives unique stories in SQLite."
        ),
        section="Projects",
        status="live",
        tags=("LangGraph", "Human-in-the-loop", "SQLite", "RSS"),
    ),
    Module(
        key="archive",
        title="Ask the Archive",
        emoji="🔎",
        icon=":material/manage_search:",
        script="views/archive.py",
        summary=(
            "The retrieval half of RAG: six retrievers on one news archive, from a hand-written "
            "BM25 to hybrid search with a reranker, with filters, citations and a measured score for each."
        ),
        section="Projects",
        status="beta",
        tags=("RAG", "Embeddings", "Vector store", "Hybrid search", "Evaluation"),
    ),
    Module(
        key="llm-lab",
        title="LLM Lab",
        emoji="🧪",
        icon=":material/science:",
        script="views/llm_lab.py",
        summary=(
            "Local models first: chat with Ollama, compare prompts, then plug the same "
            "graph into hosted models when you need more power."
        ),
        section="Labs",
        status="planned",
        tags=("Ollama", "LangChain", "Agents"),
    ),
]


def sections() -> dict[str, list[Module]]:
    """Group modules by navigation section, preserving declaration order."""
    grouped: dict[str, list[Module]] = {}
    for module in MODULES:
        grouped.setdefault(module.section, []).append(module)
    return grouped
