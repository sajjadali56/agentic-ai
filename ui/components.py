"""Reusable presentation building blocks shared by every page.

Rules of thumb:
* Every value that comes from data is passed through ``esc`` before it
  goes into HTML.
* HTML is built without leading indentation or blank lines; Markdown
  would otherwise turn indented HTML into a code block.
* Styling lives in ``ui/styles.py``; components only reference classes.
"""

import html
import re
from collections.abc import Iterable, Mapping

import streamlit as st

from ui.registry import Module


def esc(value) -> str:
    return html.escape("" if value is None else str(value))


def _render(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


# ---------------------------------------------------------------- layout

def field_label(text: str) -> None:
    """Small caption above a widget whose own label is hidden."""
    _render(f'<div class="field-label">{esc(text)}</div>')


def control_panel(module_key: str):
    """The card that holds a page's inputs. Call it right after ``hero(..., docked=True)``:
    the panel overlaps the hero's lower edge, so header and inputs read as one block.
    Use as ``with control_panel("archive"): ...``; the sidebar is for navigation only."""
    return st.container(key=f"panel-{module_key}")


def status_strip(items: Iterable[tuple[object, str]]) -> None:
    """One quiet line of facts, e.g. (141, "articles"), to close a control panel."""
    facts = "".join(f"<span><b>{esc(value)}</b> {esc(label)}</span>" for value, label in items)
    _render(f'<div class="status-strip">{facts}</div>')


def hero(eyebrow: str, title: str, subtitle: str, chips: Iterable[str] = (), docked: bool = False) -> None:
    """Page header. ``docked`` leaves room for a control panel on its lower edge."""
    chip_html = "".join(f"<span>{esc(c)}</span>" for c in chips)
    _render(
        f'<div class="hero{" docked" if docked else ""}"><div class="eyebrow">{esc(eyebrow)}</div>'
        f"<h1>{esc(title)}</h1><p>{esc(subtitle)}</p>"
        + (f'<div class="chips">{chip_html}</div>' if chip_html else "")
        + "</div>"
    )


def section_title(title: str, note: str = "") -> None:
    _render(f'<div class="section-title"><h2>{esc(title)}</h2><span>{esc(note)}</span></div>')


def stat_tiles(stats: Iterable[tuple[str, object, str]]) -> None:
    """Render a responsive row of (label, value, hint) tiles."""
    tiles = "".join(
        f'<div class="stat"><div class="label">{esc(label)}</div>'
        f'<div class="value">{esc(value)}</div><div class="hint">{esc(hint)}</div></div>'
        for label, value, hint in stats
    )
    _render(f'<div class="stats">{tiles}</div>')


def empty_state(emoji: str, title: str, message: str) -> None:
    _render(
        f'<div class="empty"><div class="big">{esc(emoji)}</div>'
        f"<h3>{esc(title)}</h3><p>{esc(message)}</p></div>"
    )


def steps(items: Iterable[tuple[str, str]]) -> None:
    """Numbered roadmap/explainer list of (title, description)."""
    body = "".join(f'<div class="step"><b>{esc(t)}</b><span>{esc(d)}</span></div>' for t, d in items)
    _render(f'<div class="steps">{body}</div>')


def pill(text: str, kind: str = "") -> str:
    return f'<span class="pill {esc(kind)}">{esc(text)}</span>'


# ---------------------------------------------------------------- home

def module_card(module: Module) -> None:
    """A real Streamlit container (not just HTML) so the title and button can navigate.

    The container key becomes the CSS class ``st-key-modcard-<key>``, which
    styles.py uses to turn it into a card.
    """
    with st.container(key=f"modcard-{module.key}"):
        _render(
            f'<div class="modcard-top"><div class="icon">{esc(module.emoji)}</div>'
            f"{pill(module.status, module.status)}</div>"
        )
        st.page_link(module.script, label=module.title)          # the title itself is the link
        tags = "".join(pill(t, "tag") for t in module.tags)
        _render(f'<p class="modcard-summary">{esc(module.summary)}</p><div class="tags">{tags}</div>')
        if st.button("Open project", key=f"open-{module.key}", type="primary",
                     icon=":material/arrow_forward:", width="stretch"):
            st.switch_page(module.script)


# ---------------------------------------------------------------- news

def article_grid(rows: Iterable[Mapping], lead_first: bool = True, summary_chars: int = 260) -> None:
    """Render articles as one responsive CSS grid (fast: a single element)."""
    cards = []
    for position, row in enumerate(rows):
        summary = str(row.get("summary") or "").strip()
        if len(summary) > summary_chars:
            summary = summary[:summary_chars].rsplit(" ", 1)[0] + "…"
        lead = " lead" if lead_first and position == 0 else ""
        cards.append(
            f'<article class="article{lead}">'
            f'<div class="meta">{pill(row.get("source", ""))}'
            f'<span class="date">{esc(row.get("published") or "Date unavailable")}</span></div>'
            f'<h4>{esc(row.get("title"))}</h4>'
            f'<p class="summary">{esc(summary or "No summary was provided by this feed.")}</p>'
            f'<a class="read" href="{esc(row.get("link"))}" target="_blank" rel="noopener">Read full story →</a>'
            "</article>"
        )
    _render(f'<div class="article-grid">{"".join(cards)}</div>')


def highlight(text: str, terms: set[str], normalise) -> str:
    """Escape ``text`` and wrap words whose normalised form is in ``terms`` in <mark>."""
    pieces = re.split(r"([A-Za-z0-9']+)", text)
    out = []
    for piece in pieces:
        if piece and normalise(piece.casefold()) in terms:
            out.append(f"<mark>{esc(piece)}</mark>")
        else:
            out.append(esc(piece))
    return "".join(out)


def search_results(hits: Iterable[dict]) -> None:
    """Ranked, cited result cards. Each hit dict: number, score, max_score,
    title, source, published, link, chunk_label, body_html (already escaped), terms."""
    cards = []
    for hit in hits:
        width = 100 * hit["score"] / (hit["max_score"] or 1)
        terms = "".join(pill(f"{t} +{s:.3g}", "tag") for t, s in hit["terms"].items())
        badges = "".join(pill(text, kind) for text, kind in hit.get("badges", ()))
        cards.append(
            '<article class="article result">'
            f'<div class="meta"><span class="cite">[{hit["number"]}]</span>{pill(hit["source"])}{badges}'
            f'<span class="date">{esc(hit["chunk_label"])}</span></div>'
            f'<h4>{esc(hit["title"])}</h4>'
            f'<p class="summary">{hit["body_html"]}</p>'
            f'<div class="score"><div class="bar"><span style="width:{width:.0f}%"></span></div>'
            f'<b>{hit["score"]:.3g}</b></div>'
            f'<div class="tags">{terms}</div>'
            f'<a class="read" href="{esc(hit["link"])}" target="_blank" rel="noopener">Open source →</a>'
            "</article>"
        )
    _render(f'<div class="result-list">{"".join(cards)}</div>')


def model_card(name: str, family: str, kind: str, description: str, strength: str,
               weakness: str, footprint: str, stats: str = "") -> None:
    """Short explainer card for one retrieval model."""
    _render(
        f'<div class="model-card {esc(kind) or "ember"}">'
        f'<div class="mc-head"><h4>{esc(name)}</h4>{pill(family, kind)}</div>'
        f"<p>{esc(description)}</p>"
        f'<div class="mc-row"><b>+</b>{esc(strength)}</div>'
        f'<div class="mc-row minus"><b>−</b>{esc(weakness)}</div>'
        f'<div class="mc-foot">{esc(footprint)}{" · " + esc(stats) if stats else ""}</div>'
        "</div>"
    )


def found_matrix(rows: list[dict], models: list[tuple[str, str]]) -> None:
    """Which model found which article. rows: {title, source, link, ranks: {model_key: rank|None}}.
    models: [(key, display name)]."""
    head = "".join(f"<th>{esc(name)}</th>" for _, name in models)
    body = []
    for row in rows:
        cells = "".join(
            f'<td class="hit">#{row["ranks"][key]}</td>' if row["ranks"].get(key) else '<td class="miss">·</td>'
            for key, _ in models
        )
        found = sum(1 for key, _ in models if row["ranks"].get(key))
        body.append(
            f'<tr><td class="title"><a href="{esc(row["link"])}" target="_blank" rel="noopener">{esc(row["title"])}</a>'
            f'<span>{esc(row["source"])}</span></td>{cells}<td class="count">{found}/{len(models)}</td></tr>'
        )
    _render(
        f'<div class="matrix-wrap"><table class="matrix"><thead><tr><th>Article</th>{head}<th>Found by</th></tr>'
        f'</thead><tbody>{"".join(body)}</tbody></table></div>'
    )


def column_heading(text: str) -> None:
    _render(f'<div class="col-head">{esc(text)}</div>')


def pill_row(items: Iterable[str], kind: str = "tag") -> None:
    _render(f'<div class="pill-row">{"".join(pill(i, kind) for i in items)}</div>')


def quote(body_html: str, citation: str) -> None:
    """Highlighted passage with a citation footer. ``body_html`` must already be escaped."""
    _render(f'<blockquote class="answer">{body_html}<footer>{esc(citation)}</footer></blockquote>')


def timeline(items: Iterable[str]) -> None:
    body = "".join(f"<div>{esc(item)}</div>" for item in items)
    _render(f'<div class="timeline">{body}</div>')


def callout(title: str, message: str) -> None:
    _render(f'<div class="callout"><b>{esc(title)}</b><div>{esc(message)}</div></div>')


def graph_diagram(compiled_graph) -> None:
    """Draw any compiled LangGraph as a Graphviz chart (no extra packages)."""
    drawable = compiled_graph.get_graph()
    lines = [
        "digraph G {",
        'rankdir=TB; bgcolor="transparent";',
        'node [shape=box, style="rounded,filled", fillcolor="#ffffff", color="#e6e2d9", '
        'fontname="Inter", fontsize=11, margin="0.18,0.08"];',
        'edge [color="#9aa0ad", fontname="Inter", fontsize=9];',
    ]
    for node_id in drawable.nodes:
        if node_id in ("__start__", "__end__"):
            label = "START" if node_id == "__start__" else "END"
            lines.append(f'"{node_id}" [label="{label}", shape=circle, fillcolor="#14161c", fontcolor="#ffffff", width=0.6];')
        else:
            lines.append(f'"{node_id}" [label="{node_id}"];')
    for edge in drawable.edges:
        style = ', style=dashed, color="#e0673a"' if edge.conditional else ""
        lines.append(f'"{edge.source}" -> "{edge.target}" [{style.lstrip(", ")}];')
    lines.append("}")
    st.graphviz_chart("\n".join(lines), width="stretch")
