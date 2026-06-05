from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from vecdb.metrics import score_many


@dataclass
class SearchResult:
    """One ranked result returned by the flat index."""

    item_id: str
    score: float
    metadata: dict[str, Any]


class FlatIndex:
    """A tiny from-scratch vector database using brute-force search.

    What is an index?
    In normal books, an index helps you jump to the right page instead of
    reading the whole book. In databases, an index is also a helper structure
    that makes lookup faster.

    This class is intentionally the simplest possible "index": it stores every
    vector in one NumPy array, then compares a query vector to every stored
    vector. That is called brute-force or flat search. It is exact and easy to
    understand, but it gets slower as the collection grows.
    """

    def __init__(self, metric: str = "cosine") -> None:
        if metric not in {"cosine", "dot", "l2"}:
            raise ValueError("metric must be one of: cosine, dot, l2")

        self.metric = metric
        self.item_ids: list[str] = []
        self.metadata: list[dict[str, Any]] = []
        self.vectors: np.ndarray | None = None

    def add(
        self,
        item_ids: list[str],
        vectors: np.ndarray,
        metadata: list[dict[str, Any]] | None = None,
    ) -> None:
        """Store vectors and the product information we want back later."""
        if len(item_ids) != len(vectors):
            raise ValueError("item_ids and vectors must have the same length")

        if metadata is None:
            metadata = [{} for _ in item_ids]

        if len(metadata) != len(item_ids):
            raise ValueError("metadata and item_ids must have the same length")

        new_vectors = np.asarray(vectors, dtype=np.float32)
        if self.vectors is None:
            self.vectors = new_vectors
        else:
            self.vectors = np.vstack([self.vectors, new_vectors])

        self.item_ids.extend(item_ids)
        self.metadata.extend(metadata)

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        """Return the top matches for a query vector.

        Brute-force vs approximate search:
        Brute force is like checking every shelf in a shop to find the item most
        similar to a photo. It is thorough, and it gives the exact best answer,
        but it wastes time when the shop becomes huge.

        Approximate nearest neighbor search is like using signs, aisles, and
        shortcuts to check the most promising shelves first. It may occasionally
        miss the perfect item, but it is much faster at large scale.
        """
        if self.vectors is None or not self.item_ids:
            return []

        scores = score_many(np.asarray(query_vector, dtype=np.float32), self.vectors, self.metric)

        if self.metric == "l2":
            ranked_indexes = np.argsort(scores)[:top_k]
        else:
            ranked_indexes = np.argsort(scores)[::-1][:top_k]

        return [
            SearchResult(
                item_id=self.item_ids[index],
                score=float(scores[index]),
                metadata=self.metadata[index],
            )
            for index in ranked_indexes
        ]
