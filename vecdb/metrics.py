from __future__ import annotations

import numpy as np


def normalize(vector: np.ndarray) -> np.ndarray:
    """Return a vector with length 1, without changing its direction.

    Why normalize?
    Imagine two arrows pointing in the same direction. One arrow is short and
    one arrow is very long. If we compare them with dot product, the long arrow
    can look "more similar" just because it is bigger. That is not always what
    we want.

    Normalization scales the arrow so its length becomes exactly 1. The arrow
    still points in the same direction, so it keeps the meaning, but it removes
    size as a source of unfair comparison. Cosine similarity is really just dot
    product after this kind of length correction.
    """
    vector_length = np.linalg.norm(vector)
    if vector_length == 0:
        return vector
    return vector / vector_length


def normalize_matrix(vectors: np.ndarray) -> np.ndarray:
    """Normalize every row in a 2D matrix of vectors."""
    vector_lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_lengths = np.where(vector_lengths == 0, 1, vector_lengths)
    return vectors / safe_lengths


def dot_product(left_vector: np.ndarray, right_vector: np.ndarray) -> float:
    """Measure how much two vectors point in the same direction.

    Dot product is a simple "multiply matching positions, then add" operation.
    If two vectors point in a similar direction, the score is high. If they
    point in opposite directions, the score can be negative.

    Dot product is common when vectors have already been normalized or when the
    vector length itself is meaningful. If vectors are not normalized, a larger
    vector can win even when the direction is not the best match.
    """
    return float(np.dot(left_vector, right_vector))


def cosine_similarity(left_vector: np.ndarray, right_vector: np.ndarray) -> float:
    """Compare vector direction while ignoring vector length.

    Cosine similarity asks: "Are these arrows pointing in the same direction?"
    It does not care very much whether one arrow is longer than the other. This
    is useful for text embeddings because the meaning of the text is usually in
    the direction of the vector, not in its size.

    The score is usually read like this:
    1.0 means very similar direction, 0.0 means unrelated direction, and lower
    values mean the vectors point away from each other.
    """
    return dot_product(normalize(left_vector), normalize(right_vector))


def euclidean_distance(left_vector: np.ndarray, right_vector: np.ndarray) -> float:
    """Measure straight-line distance between two vector points.

    Euclidean distance, also called L2 distance, treats vectors like points on a
    map. If the points are close together, the distance is small. If they are
    far apart, the distance is large.

    This is intuitive because it matches physical distance. The important
    difference from cosine is that L2 cares about location and length, while
    cosine mostly cares about direction. In many embedding systems, normalized
    vectors make cosine and L2 rankings behave similarly.
    """
    return float(np.linalg.norm(left_vector - right_vector))


def score_many(query_vector: np.ndarray, stored_vectors: np.ndarray, metric: str) -> np.ndarray:
    """Score one query vector against many stored vectors."""
    if metric == "cosine":
        normalized_query = normalize(query_vector)
        normalized_stored = normalize_matrix(stored_vectors)
        return normalized_stored @ normalized_query

    if metric == "dot":
        return stored_vectors @ query_vector

    if metric == "l2":
        return np.linalg.norm(stored_vectors - query_vector, axis=1)

    raise ValueError("metric must be one of: cosine, dot, l2")

