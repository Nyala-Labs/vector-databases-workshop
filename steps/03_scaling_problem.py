from __future__ import annotations

import sys
import time
from pathlib import Path
from statistics import median

import numpy as np
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from vecdb.data import load_products, product_document, product_metadata
from vecdb.flat_index import FlatIndex


def build_synthetic_catalog(size: int) -> tuple[list[str], list[str], list[dict[str, object]]]:
    products = load_products()
    ids: list[str] = []
    documents: list[str] = []
    metadata: list[dict[str, object]] = []

    for synthetic_index in range(size):
        product = products[synthetic_index % len(products)]
        ids.append(f"{product['id']}-{synthetic_index}")
        documents.append(product_document(product))
        copied_metadata = product_metadata(product)
        copied_metadata["synthetic_row"] = synthetic_index
        metadata.append(copied_metadata)

    return ids, documents, metadata


def main() -> None:
    """
    Why brute force stops scaling:
    Flat search checks every stored vector for every query. With 40 products,
    that is delightful. With 50,000 products, one query compares 50,000 vectors.
    With 50 million products, exact scanning becomes expensive.

    The search quality is excellent because it checks everything. The problem is
    cost. More rows means more comparisons, more memory movement, and more time.
    This timing demo duplicates our small catalog so you can see the direction
    of growth without needing a huge real dataset.
    """
    embedding_function = DefaultEmbeddingFunction()
    base_products = load_products()
    base_documents = [product_document(product) for product in base_products]
    base_vectors = np.asarray(embedding_function(base_documents), dtype=np.float32)

    query = "comfortable headphones for a noisy flight"
    query_vector = np.asarray(embedding_function([query])[0], dtype=np.float32)

    sizes = [40, 1_000, 5_000, 10_000, 25_000, 50_000]

    print(f"Query: {query!r}")
    print("\nBrute-force timing table")
    print("Each row does exactly one vector comparison per stored product.")
    print("rows     comparisons   median_search_ms   best_match")
    print("-------  -----------   ----------------   ----------")

    for size in sizes:
        ids, _documents, metadata = build_synthetic_catalog(size)
        repeat_count = int(np.ceil(size / len(base_vectors)))
        vectors = np.tile(base_vectors, (repeat_count, 1))[:size]

        index = FlatIndex(metric="cosine")
        index.add(ids, vectors, metadata)

        elapsed_times_ms: list[float] = []
        results = index.search(query_vector, top_k=1)
        for _ in range(5):
            started_at = time.perf_counter()
            results = index.search(query_vector, top_k=1)
            elapsed_times_ms.append((time.perf_counter() - started_at) * 1000)

        print(
            f"{size:<7}  {size:>11}   "
            f"{median(elapsed_times_ms):>16.2f}   {results[0].metadata['name']}"
        )

    """
    ANN and HNSW intuition:
    ANN means Approximate Nearest Neighbor. Instead of guaranteeing the exact
    best vector by checking every row, ANN tries to find a very good neighbor
    much faster.

    HNSW is a popular ANN index. Picture a city map where every house connects
    to nearby houses, but there are also express roads between important areas.
    A search starts on the express roads to get close quickly, then uses local
    streets to refine the answer. Another useful analogy is a skip list: higher
    layers let you make big jumps, lower layers give fine detail.

    The trade-off is speed versus recall. Recall means "did we find the true
    best neighbors?" HNSW can be much faster than brute force, while usually
    returning almost the same answers when tuned well.
    """
    print("\nANN/HNSW takeaway: use shortcuts to avoid scanning every vector.")


if __name__ == "__main__":
    main()
