"""Tokenization and normalisation, shared by every *word-based* retriever.

Search engines compare *terms*, not raw strings. Documents and queries must
go through the exact same function, otherwise "Elections" in a query would
never match "election" in an article.

Normalisation options (pick one in the UI):
    simple     our own tiny rule: fold plural endings      elections -> election
    porter     Porter (1980), the classic suffix stripper  connection -> connect
    snowball   Porter2: Porter's own improved version      generously -> generous
    lancaster  very aggressive, merges more words          maximum -> maxim

A stem does not have to be a real word ("christmas" -> "christma",
"policies" -> "polici"). That is fine: matching only needs the query and the
documents to be reduced *the same way*.

The neural retrievers (BERT, Sentence-BERT) do NOT use this file; they have
their own sub-word tokenizer (WordPiece) and see the raw text.
"""

import re
from collections.abc import Callable
from functools import lru_cache

from nltk.stem import LancasterStemmer, PorterStemmer, SnowballStemmer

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


def simple_stem(word: str) -> str:
    """Our hand-written rule: fold simple plurals so 'talks' == 'talk'."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    # Not every final 's' is a plural: class, virus, crisis, christmas.
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is", "as")):
        return word[:-1]
    return word


STEMMERS: dict[str, Callable[[str], str]] = {
    "simple": simple_stem,
    "porter": PorterStemmer().stem,
    "snowball": SnowballStemmer("english").stem,
    "lancaster": LancasterStemmer().stem,
}
DEFAULT_STEMMER = "snowball"


def get_normaliser(stemmer: str = DEFAULT_STEMMER) -> Callable[[str], str]:
    """Word -> term. Also used by the UI to highlight matches in result text."""
    stem = STEMMERS[stemmer]

    @lru_cache(maxsize=50_000)          # the same words repeat a lot; stemming is the slow part
    def normalise(word: str) -> str:
        return stem(word.casefold().replace("'s", "").replace("'", ""))

    return normalise


@lru_cache(maxsize=None)
def _cached_normaliser(stemmer: str) -> Callable[[str], str]:
    return get_normaliser(stemmer)


def tokenize(text: str, stemmer: str = DEFAULT_STEMMER) -> list[str]:
    normalise = _cached_normaliser(stemmer)
    return [
        normalise(word)
        for word in WORD_RE.findall(text.casefold())
        if word not in STOPWORDS and len(word) > 1
    ]


class Tokenizer:
    """``tokenize`` with the stemmer baked in. A class (not a lambda) so
    scikit-learn can pickle it inside a fitted TfidfVectorizer."""

    def __init__(self, stemmer: str = DEFAULT_STEMMER):
        self.stemmer = stemmer

    def __call__(self, text: str) -> list[str]:
        return tokenize(text, self.stemmer)
