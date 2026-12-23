NEWS_SOURCES = [
    {
        "name": "BBC News",
        "url": "https://feeds.bbci.co.uk/news/rss.xml",
    },
    {
        "name": "The Guardian",
        "url": "https://www.theguardian.com/world/rss",
    },
    {
        "name": "NPR",
        "url": "https://feeds.npr.org/1001/rss.xml",
    },
]


def get_source(index: int) -> dict[str, str]:
    return NEWS_SOURCES[index]
