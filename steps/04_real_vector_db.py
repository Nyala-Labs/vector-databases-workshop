from __future__ import annotations

import sys
from pathlib import Path

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from vecdb.data import load_products, product_document, product_metadata


def main() -> None:
    """
    Now we use a real vector database.
    Chroma stores the documents, embeds them, builds an index, and gives us a
    query API. We are using PersistentClient, so the data is written into the
    local ./chroma_store folder instead of disappearing when Python exits.

    Chroma uses HNSW under the hood for vector indexing. That means it can use
    graph shortcuts instead of comparing the query to every vector one by one.
    We still get the same mental model: query text becomes a vector, stored
    product texts become vectors, and the closest vectors become search results.
    """
    products = load_products()
    documents = [product_document(product) for product in products]
    ids = [str(product["id"]) for product in products]
    metadata = [product_metadata(product) for product in products]

    client = chromadb.PersistentClient(path="./chroma_store")
    collection = client.get_or_create_collection(name="workshop_products")

    existing_ids = set(collection.get(ids=ids, include=[])["ids"])
    missing_indexes = [index for index, product_id in enumerate(ids) if product_id not in existing_ids]

    if missing_indexes:
        collection.add(
            ids=[ids[index] for index in missing_indexes],
            documents=[documents[index] for index in missing_indexes],
            metadatas=[metadata[index] for index in missing_indexes],
        )
        print(f"Added {len(missing_indexes)} products to Chroma.")
    else:
        print("Collection already has these stable product IDs; no duplicates added.")

    query = "something to keep my coffee hot on a hike"
    results = collection.query(query_texts=[query], n_results=5)

    print(f"\nQuery: {query!r}")
    print("Top matches from Chroma:")
    for rank, (document, item_metadata, distance) in enumerate(
        zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ),
        start=1,
    ):
        print(
            f"{rank}. {item_metadata['name']} "
            f"({item_metadata['category']}, ${item_metadata['price']:.2f}) "
            f"distance={distance:.4f}"
        )
        print(f"   {document}")


if __name__ == "__main__":
    main()
