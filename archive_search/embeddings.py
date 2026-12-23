"""Neural embeddings: BERT-family models turn text into meaning vectors.

One class, two very different results:

    EmbeddingIndex(chunks, "bert-base-uncased")                       plain BERT
    EmbeddingIndex(chunks, "sentence-transformers/all-MiniLM-L6-v2")  Sentence-BERT

Both are transformer encoders. The code path is *identical*:
    text -> WordPiece tokens -> transformer -> one vector per token
         -> mean pooling (average the token vectors) -> unit-length vector

The difference is training:
* bert-base-uncased learned to fill in masked words. Nobody ever asked it to
  put similar *sentences* close together, so its averaged vectors all point
  in roughly the same direction. Measured on the news archive: two random
  chunks have an average cosine of 0.73 (Sentence-BERT: 0.13), and the
  nonsense query "purple giraffe" scores *higher* (max 0.55) than the real
  query "peace negotiations" (max 0.35).
* all-MiniLM-L6-v2 is a small BERT fine-tuned on ~1 billion sentence pairs
  with a *contrastive* objective: pull matching pairs together, push the
  rest apart. Same architecture, now the geometry means something.

Embeddings are computed once per (model, chunk set) and cached in
``.cache/embeddings/*.npy``: embed the archive once, embed only the query
at search time. A vector database (next step) does the same job at scale.
"""

import hashlib
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from archive_search.chunking import Chunk
from archive_search.retriever import Hit, finalise

CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "embeddings"


@lru_cache(maxsize=4)
def load_model(model_name: str):
    """Download (first time only, into ~/.cache/huggingface) and load a model.

    For a plain transformer checkpoint like bert-base-uncased,
    sentence-transformers automatically adds a mean-pooling layer.
    """
    # Quiet the Hugging Face libraries: Windows symlink notices, progress bars,
    # and BERT's "unexpected keys" report (its pre-training heads aren't needed).
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    from huggingface_hub.utils import logging as hub_logging
    from sentence_transformers import SentenceTransformer   # heavy import (PyTorch): only when needed
    from transformers.utils import logging as transformers_logging

    hub_logging.set_verbosity_error()
    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
    return SentenceTransformer(model_name, device="cpu")


class EmbeddingIndex:
    """Dense neural retriever. Implements the ``Retriever`` protocol."""

    def __init__(self, chunks: list[Chunk], model_name: str, name: str, min_score: float = 0.0):
        self.chunks = chunks
        self.model_name = model_name
        self.name = name
        self.min_score = min_score
        self.model = load_model(model_name)
        self.vectors = self._embed_chunks()

    # ------------------------------------------------------------ facts

    @property
    def dimensions(self) -> int:
        return int(self.vectors.shape[1])

    @property
    def max_tokens(self) -> int:
        return int(self.model.max_seq_length)

    # ------------------------------------------------------------ embedding

    def _cache_path(self) -> Path:
        digest = hashlib.sha1(self.model_name.encode())
        for chunk in self.chunks:
            digest.update(chunk.chunk_id.encode())
            digest.update(chunk.text.encode())
        safe = re.sub(r"[^A-Za-z0-9]+", "-", self.model_name)
        return CACHE_DIR / f"{safe}-{digest.hexdigest()[:16]}.npy"

    def _embed_chunks(self) -> np.ndarray:
        path = self._cache_path()
        if path.exists():
            return np.load(path)
        vectors = self.model.encode(
            [chunk.text for chunk in self.chunks],
            batch_size=32,
            normalize_embeddings=True,      # unit length: dot product == cosine
            show_progress_bar=False,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
        return vectors

    def embed(self, text: str) -> np.ndarray:
        return self.model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]

    def wordpieces(self, text: str) -> list[str]:
        """How the model's own tokenizer splits text, e.g. 'ceasefire' -> ['cease', '##fire']."""
        return self.model.tokenizer.tokenize(text)

    # ------------------------------------------------------------ search

    def search(
        self, query: str, top_k: int = 5, one_per_document: bool = True, min_score: float | None = None
    ) -> list[Hit]:
        if not query.strip():
            return []
        threshold = self.min_score if min_score is None else min_score
        similarities = self.vectors @ self.embed(query)
        hits = []
        for position in np.argsort(-similarities):
            score = float(similarities[position])
            if score < threshold:
                break
            # Neural vectors have no human-readable axes, so there is no
            # per-word or per-topic breakdown, only the overall cosine.
            hits.append(Hit(self.chunks[position], score, {}))
            if len(hits) >= top_k * 10:
                break
        return finalise(hits, top_k, one_per_document)
