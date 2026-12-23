from typing import Literal, TypedDict


class Article(TypedDict):
    source: str
    title: str
    link: str
    published: str
    summary: str


class NewsState(TypedDict, total=False):
    source_index: int
    stage: Literal["next", "previous", "resolve", "finish"]
    feed_xml: str
    articles: list[Article]
    issues: list[str]
    history: list[str]
