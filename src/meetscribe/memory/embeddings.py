"""Deterministic feature-hashing embedding provider using stdlib only."""

from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
import hashlib
import math
import re
from typing import Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]+")

DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for",
        "from", "has", "have", "in", "is", "it", "its", "of", "on", "or",
        "that", "the", "this", "to", "was", "were", "will", "with", "we",
    }
)


def tokenize_for_embedding(
    text: str,
    stopwords: frozenset[str] = DEFAULT_STOPWORDS,
    min_length: int = 2,
) -> list[str]:
    """Lowercase and extract alphanumeric tokens, removing stopwords."""
    raw = _TOKEN_RE.findall(text.lower())
    return [tok for tok in raw if len(tok) >= min_length and tok not in stopwords]


def _hash_feature(feature: str, seed: bytes) -> tuple[int, float]:
    """Map a string feature deterministically to `(bucket_hash, sign)`."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8, person=seed).digest()
    raw = int.from_bytes(digest, "big")
    sign = 1.0 if (raw & 1) == 0 else -1.0
    return (raw >> 1), sign


def l2_normalize(vector: list[float]) -> list[float]:
    """Normalize a vector to unit L2 norm; leave zero vectors unchanged."""
    norm_sq = sum(v * v for v in vector)
    if norm_sq == 0.0:
        return vector
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return [v * inv_norm for v in vector]


@dataclass(frozen=True, slots=True)
class HashingEmbeddingConfig:
    """Configuration for signed feature-hashing embeddings."""

    dimension: int = 384
    use_bigrams: bool = True
    use_char_ngrams: bool = True
    char_ngram_size: int = 4
    sublinear_tf: bool = True
    normalize: bool = True
    seed: str = "meetscribe-v1"
    unigram_weight: float = 1.0
    bigram_weight: float = 0.7
    char_ngram_weight: float = 0.35

    def __post_init__(self) -> None:
        if self.dimension <= 0:
            raise ValueError("dimension must be positive")
        if self.char_ngram_size < 2:
            raise ValueError("char_ngram_size must be at least 2")


class HashingEmbeddingProvider:
    """Fast, deterministic embedding provider based on the hashing trick."""

    def __init__(
        self,
        config: HashingEmbeddingConfig | None = None,
        stopwords: frozenset[str] = DEFAULT_STOPWORDS,
    ) -> None:
        self.config = config or HashingEmbeddingConfig()
        self._stopwords = stopwords
        seed_bytes = self.config.seed.encode("utf-8")[:16].ljust(16, b"\x00")
        self._seed = seed_bytes

    @property
    def dimension(self) -> int:
        """Dimensionality of output vectors."""
        return self.config.dimension

    def extract_features(self, text: str) -> Counter[tuple[str, float]]:
        """Extract weighted lexical and subword features from text."""
        tokens = tokenize_for_embedding(text, stopwords=self._stopwords)
        counts: Counter[tuple[str, float]] = Counter()
        for tok in tokens:
            counts[(f"u:{tok}", self.config.unigram_weight)] += 1
            if self.config.use_char_ngrams and len(tok) >= self.config.char_ngram_size:
                padded = f"<{tok}>"
                size = self.config.char_ngram_size
                for idx in range(len(padded) - size + 1):
                    gram = padded[idx : idx + size]
                    counts[(f"c:{gram}", self.config.char_ngram_weight)] += 1

        if self.config.use_bigrams and len(tokens) >= 2:
            for left, right in zip(tokens, tokens[1:]):
                counts[(f"b:{left}_{right}", self.config.bigram_weight)] += 1
        return counts

    def embed(self, text: str) -> list[float]:
        """Compute a fixed-length vector representation of `text`."""
        dim = self.config.dimension
        vector = [0.0] * dim
        features = self.extract_features(text)
        if not features:
            return vector

        for (feature, base_weight), raw_count in features.items():
            tf = (1.0 + math.log(raw_count)) if self.config.sublinear_tf else float(raw_count)
            bucket_hash, sign = _hash_feature(feature, self._seed)
            vector[bucket_hash % dim] += sign * base_weight * tf

        if self.config.normalize:
            return l2_normalize(vector)
        return vector

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of texts sequentially."""
        return [self.embed(text) for text in texts]


class CachedEmbeddingProvider:
    """LRU-cached wrapper around any `EmbeddingProvider` implementation."""

    def __init__(
        self,
        provider: HashingEmbeddingProvider,
        max_entries: int = 2048,
    ) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self._provider = provider
        self._max_entries = max_entries
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @property
    def dimension(self) -> int:
        """Dimensionality of output vectors."""
        return self._provider.dimension

    @property
    def cache_size(self) -> int:
        """Current number of cached embeddings."""
        return len(self._cache)

    def embed(self, text: str) -> list[float]:
        """Return a cached embedding or compute and store it."""
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            self.hits += 1
            return list(cached)
        self.misses += 1
        vec = self._provider.embed(text)
        self._cache[key] = list(vec)
        if len(self._cache) > self._max_entries:
            self._cache.popitem(last=False)
        return vec

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts utilizing the LRU cache."""
        return [self.embed(text) for text in texts]

    def clear_cache(self) -> None:
        """Evict all cached vectors and reset counters."""
        self._cache.clear()
        self.hits = 0
        self.misses = 0
