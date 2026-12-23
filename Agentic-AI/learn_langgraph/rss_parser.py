import html
import re
import xml.etree.ElementTree as ET

from learn_langgraph.state import Article


TAG_RE = re.compile(r"<[^>]+>")


def clean_text(value: str | None) -> str:
    if not value:
        return ""
    without_tags = TAG_RE.sub(" ", value)
    return " ".join(html.unescape(without_tags).split())


def parse_feed(feed_xml: str, source_name: str) -> list[Article]:
    root = ET.fromstring(feed_xml)
    articles: list[Article] = []

    for item in root.findall(".//item"):
        title = clean_text(item.findtext("title"))
        link = clean_text(item.findtext("link"))
        published = clean_text(item.findtext("pubDate"))
        summary = clean_text(item.findtext("description"))
        if title and link:
            articles.append(
                {
                    "source": source_name,
                    "title": title,
                    "link": link,
                    "published": published,
                    "summary": summary,
                }
            )

    return articles
