from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from vecdb.metrics import cosine_similarity, dot_product, euclidean_distance, normalize


def embed_texts(texts: list[str]) -> np.ndarray:
    """Turn text into vectors with Chroma's local default embedding model."""
    embedding_function = DefaultEmbeddingFunction()
    return np.asarray(embedding_function(texts), dtype=np.float32)


def main() -> None:
    """
    What is a vector / embedding?
    A computer cannot directly compare the meaning of sentences like a person
    does. An embedding model turns each piece of text into a long list of
    numbers called a vector. You can picture that vector as a point on a huge
    map of meaning.

    On that map, phrases with similar meanings should land near each other.
    "leave request" and "time off" do not share the same words, but they should
    point toward a similar region. "battery life" should land somewhere else.

    Chroma's default embedding function runs locally. The first run downloads a
    small ONNX MiniLM model, then later runs use the cached local copy.
    """
    phrases = [
        "leave request",
        "time off from work",
        "battery life on a laptop",
    ]
    vectors = embed_texts(phrases)

    print("Phrases:")
    for phrase in phrases:
        print(f"- {phrase}")

    print("\nPairwise metric comparison:")
    print("Higher cosine and dot scores mean more similar. Lower L2 means closer.")
    print()

    for left_index, left_phrase in enumerate(phrases):
        for right_index, right_phrase in enumerate(phrases):
            if right_index <= left_index:
                continue

            left_vector = vectors[left_index]
            right_vector = vectors[right_index]
            print(f"{left_phrase!r} vs {right_phrase!r}")
            print(f"  cosine similarity: {cosine_similarity(left_vector, right_vector):.4f}")
            print(f"  euclidean / L2:    {euclidean_distance(left_vector, right_vector):.4f}")
            print(f"  dot product:       {dot_product(left_vector, right_vector):.4f}")
            print()

    """
    Cosine vs L2 vs dot product, in one practical rule of thumb:
    - Cosine is the usual first choice for text embeddings because it compares
      direction. Direction often captures meaning.
    - L2 distance is useful when physical closeness in vector space matters.
      It is easiest to visualize as distance between points.
    - Dot product is fast and common in production systems, especially when
      vectors are already normalized or when vector length is meaningful.

    The line below shows normalization directly. After normalization, the vector
    still points the same way, but its length becomes 1.
    """
    original_length = np.linalg.norm(vectors[0])
    normalized_length = np.linalg.norm(normalize(vectors[0]))
    print("Normalization demo:")
    print(f"  original vector length:   {original_length:.4f}")
    print(f"  normalized vector length: {normalized_length:.4f}")


if __name__ == "__main__":
    main()
