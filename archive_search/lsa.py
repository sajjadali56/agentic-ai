"""Latent Semantic Analysis (LSA): the classic-ML way to get embeddings.

Recipe
    1. TF-IDF:  every chunk becomes a long, sparse vector with one slot per
                vocabulary word (~3,000 slots, almost all zero).
    2. SVD:     factorise that chunk x term matrix and keep only the top k
                directions ("topics"):   X  ~  U_k  S_k  V_k^T
                Each chunk is now a short, dense vector of k numbers.
    3. Cosine:  embed the query the same way and rank chunks by the angle
                between vectors:  cos(q, d) = q . d / (|q| |d|)

Why it can find synonyms
    SVD groups words that keep appearing *in the same chunks*. If "climate"
    and "emissions" co-occur a lot, they load on the same topic, so a query
    containing one is close to chunks containing the other, even when the
    chunk never uses the query's exact word.

Limits (worth seeing for yourself)
    * Bag of words: word order is ignored ("dog bites man" == "man bites dog").
    * A query word that never appears in the archive has no vector at all.
    * Topics are learned from *this* small archive, so they can be fuzzy.
    * Every chunk gets some score, so a dense retriever always returns
      *something*. You need a threshold to say "nothing relevant".
"""

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from archive_search.chunking import Chunk
from archive_search.filters import Filters
from archive_search.retriever import Hit, finalise
from archive_search.text import DEFAULT_STEMMER, Tokenizer


class LSAIndex:
    """Dense 'semantic' retriever. Implements the ``Retriever`` protocol."""

    name = "LSA"

    def __init__(
        self, chunks: list[Chunk], n_topics: int = 100, min_df: int = 2, min_score: float = 0.1,
        stemmer: str = DEFAULT_STEMMER,
    ):
        self.tokenize = Tokenizer(stemmer)
        self.chunks = chunks
        self.min_score = min_score

        # 1. TF-IDF using *our* tokenizer, so BM25 and LSA see identical terms.
        self.vectorizer = TfidfVectorizer(
            tokenizer=self.tokenize, lowercase=False, token_pattern=None, sublinear_tf=True, min_df=min_df
        )
        tfidf = self.vectorizer.fit_transform(chunk.text for chunk in chunks)
        self.terms = self.vectorizer.get_feature_names_out()

        # 2. SVD: n_components must be smaller than both matrix dimensions.
        k = max(1, min(n_topics, tfidf.shape[0] - 1, tfidf.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=0)
        # 3. Unit-length rows: a dot product is now exactly the cosine similarity.
        self.vectors = normalize(self.svd.fit_transform(tfidf))

    # ------------------------------------------------------------ facts

    @property
    def n_topics(self) -> int:
        return self.svd.n_components

    @property
    def vocabulary_size(self) -> int:
        return len(self.terms)

    @property
    def variance_kept(self) -> float:
        """Share of the TF-IDF matrix's variance the k topics preserve."""
        return float(self.svd.explained_variance_ratio_.sum())

    # ------------------------------------------------------------ embedding

    def embed(self, text: str) -> np.ndarray | None:
        """Query -> unit vector in topic space, or None if no word is in the vocabulary."""
        sparse = self.vectorizer.transform([text])
        if sparse.nnz == 0:
            return None
        dense = self.svd.transform(sparse)[0]
        norm = np.linalg.norm(dense)
        return dense / norm if norm else None

    def unknown_terms(self, text: str) -> list[str]:
        vocabulary = self.vectorizer.vocabulary_
        return [term for term in dict.fromkeys(self.tokenize(text)) if term not in vocabulary]

    # ------------------------------------------------------------ search

    def search(
        self, query: str, top_k: int = 5, one_per_document: bool = True, min_score: float | None = None,
        where: Filters | None = None,
    ) -> list[Hit]:
        q = self.embed(query)
        if q is None:
            return []
        threshold = self.min_score if min_score is None else min_score
        similarities = self.vectors @ q                   # cosine, because both sides are unit length
        order = np.argsort(-similarities)

        hits = []
        for position in order:
            score = float(similarities[position])
            if score < threshold:
                break                                     # sorted, so everything after is lower
            if where and not where.allows(self.chunks[position]):
                continue
            hits.append(Hit(self.chunks[position], score, self._explain(q, self.vectors[position])))
            if len(hits) >= top_k * 10:                   # enough candidates even after de-duplication
                break
        return finalise(hits, top_k, one_per_document)

    def _explain(self, q: np.ndarray, d: np.ndarray, n: int = 3) -> dict[str, float]:
        """cos(q, d) = sum_i q_i * d_i, so each topic's share is just q_i * d_i."""
        shares = q * d
        best = np.argsort(-shares)[:n]
        return {self.topic_label(i, positive=q[i] >= 0): float(shares[i]) for i in best if shares[i] > 0}

    # ------------------------------------------------------------ inspection

    def topic_terms(self, topic: int, n: int = 5, positive: bool = True) -> list[str]:
        """Words with the strongest weight on one side of a topic axis.

        SVD axes have two ends (signs are arbitrary), so each topic has a
        '+' side and a '-' side, often two different themes.
        """
        weights = self.svd.components_[topic]
        order = np.argsort(-weights if positive else weights)[:n]
        return [str(self.terms[i]) for i in order]

    def topic_label(self, topic: int, positive: bool = True) -> str:
        return f"T{topic}{'+' if positive else '-'} " + "·".join(self.topic_terms(topic, 3, positive))

    def topics(self, n_terms: int = 6) -> list[dict]:
        return [
            {
                "topic": f"T{i}",
                "variance %": round(100 * float(self.svd.explained_variance_ratio_[i]), 2),
                "+ side": ", ".join(self.topic_terms(i, n_terms, True)),
                "- side": ", ".join(self.topic_terms(i, n_terms, False)),
            }
            for i in range(self.n_topics)
        ]

    def related_terms(self, query: str, n: int = 12) -> list[tuple[str, float]]:
        """Project the query back into word space: the words LSA thinks the query 'means'."""
        sparse = self.vectorizer.transform([query])
        if sparse.nnz == 0:
            return []
        weights = self.svd.transform(sparse)[0] @ self.svd.components_
        own = set(self.tokenize(query))
        order = np.argsort(-weights)
        return [(str(self.terms[i]), float(weights[i])) for i in order if self.terms[i] not in own][:n]
