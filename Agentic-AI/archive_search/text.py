"""Step 3 of RAG (keyword flavour): tokenization and normalisation.

Search engines compare *terms*, not raw strings. Both documents and queries
go through the exact same function, otherwise "Elections" in a query would
never match "election" in an article.
"""

import re

WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

# Very common words carry almost no meaning for ranking.
STOPWORDS = frozenset(
    """
    a about after again all also an and any are as at be been before being but by can could
    did do does for from had has have he her his how i if in into is it its just more most
    new no not of on or our out over said says she so than that the their them then there
    these they this those to under up was we were what when where which while who why will
    with would you your
    """.split()
)


def normalise(word: str) -> str:
    """A deliberately tiny 'stemmer': fold simple plurals so 'talks' == 'talk'."""
    word = word.replace("'s", "")
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    # Not every final 's' is a plural: class, virus, crisis, christmas.
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is", "as")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    return [
        normalise(word)
        for word in WORD_RE.findall(text.casefold())
        if word not in STOPWORDS and len(word) > 1
    ]
