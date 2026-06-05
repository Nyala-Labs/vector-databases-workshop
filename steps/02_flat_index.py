from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from vecdb.data import load_products, product_document, product_metadata
from vecdb.flat_index import FlatIndex


def main() -> None:
    """
    What is a vector database doing?
    At the center, it is doing one simple job: store vectors, then find the
    stored vectors closest to a query vector. The "database" part means it also
    remembers IDs and metadata so we can turn a math result back into a useful
    product result.

    This file builds that idea from scratch. There is no Chroma collection yet.
    We embed the product text, put the vectors into our FlatIndex, embed a user
    query, and ask the index for the closest products.
    """
    products = load_products()
    documents = [product_document(product) for product in products]
    ids = [str(product["id"]) for product in products]
    metadata = [product_metadata(product) for product in products]

    embedding_function = DefaultEmbeddingFunction()
    vectors = np.asarray(embedding_function(documents), dtype=np.float32)

    index = FlatIndex(metric="cosine")
    index.add(ids, vectors, metadata)

    query = "something to keep my coffee hot on a hike"
    query_vector = np.asarray(embedding_function([query])[0], dtype=np.float32)
    results = index.search(query_vector, top_k=5)

    print(f"Query: {query!r}")
    print("\nTop matches from our from-scratch flat index:")
    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. {result.metadata['name']} "
            f"({result.metadata['category']}, ${result.metadata['price']:.2f}) "
            f"score={result.score:.4f}"
        )

    print("\nNotice the query did not say the product name. The match comes from meaning.")


if __name__ == "__main__":
    main()
