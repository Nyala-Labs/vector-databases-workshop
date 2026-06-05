from __future__ import annotations

import sys
from pathlib import Path

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from vecdb.data import load_products, product_document, product_metadata


def seed_collection(collection: chromadb.Collection) -> None:
    products = load_products()
    ids = [str(product["id"]) for product in products]
    existing_ids = set(collection.get(ids=ids, include=[])["ids"])
    missing_products = [product for product in products if str(product["id"]) not in existing_ids]

    if missing_products:
        collection.add(
            ids=[str(product["id"]) for product in missing_products],
            documents=[product_document(product) for product in missing_products],
            metadatas=[product_metadata(product) for product in missing_products],
        )


def print_results(title: str, results: dict[str, object]) -> None:
    print(f"\n{title}")
    for rank, metadata in enumerate(results["metadatas"][0], start=1):
        print(
            f"{rank}. {metadata['name']} "
            f"({metadata['category']}, ${metadata['price']:.2f}, rating={metadata['rating']:.1f})"
        )


def main() -> None:
    """
    Metadata filtering:
    A vector search finds things by meaning. Metadata filters narrow the search
    with ordinary structured facts. Think of shopping: "warm drink container"
    is the semantic idea, while "category must be Outdoor" and "price under
    $40" are exact filters.

    A vector database is useful because it can combine both styles. Plain text
    search struggles with meaning. A plain NumPy array knows nothing about
    categories, prices, updates, deletes, or durable storage.
    """
    client = chromadb.PersistentClient(path="./chroma_store")
    collection = client.get_or_create_collection(name="workshop_products")
    seed_collection(collection)

    filtered_results = collection.query(
        query_texts=["gear for carrying hot coffee outside"],
        n_results=3,
        where={
            "$and": [
                {"category": {"$eq": "Outdoor"}},
                {"price": {"$lte": 40.0}},
            ]
        },
    )
    print_results("Filtered query: Outdoor products at or below $40", filtered_results)

    """
    Update and delete:
    Real collections change. Products get renamed, descriptions improve, prices
    move, and old items disappear. A vector DB gives us operations for those
    lifecycle changes.

    Updating a document matters because Chroma stores both the text and the
    vector derived from that text. When we update the text, Chroma can update
    the vector representation too.
    """
    collection.update(
        ids=["p001"],
        documents=[
            "Trail Mug Pro. Insulated hiking mug for hot coffee, tea, and cocoa on cold outdoor mornings."
        ],
        metadatas=[
            {
                "name": "Trail Mug Pro",
                "category": "Outdoor",
                "price": 27.0,
                "rating": 4.9,
            }
        ],
    )
    updated = collection.get(ids=["p001"], include=["metadatas", "documents"])
    print("\nUpdated p001:")
    print(f"  metadata: {updated['metadatas'][0]}")
    print(f"  document: {updated['documents'][0]}")

    collection.delete(ids=["p036"])
    deleted = collection.get(ids=["p036"], include=[])
    print(f"\nDeleted p036. Lookup now returns {len(deleted['ids'])} rows.")

    """
    Persistence:
    Persistence means the database survives after this Python process ends.
    Here we prove it by making a fresh client object that points to the same
    ./chroma_store folder, then reading the updated product again.

    The folder is gitignored because it is generated local database state, not
    source code. Delete ./chroma_store any time you want a clean workshop reset.
    """
    fresh_client = chromadb.PersistentClient(path="./chroma_store")
    fresh_collection = fresh_client.get_or_create_collection(name="workshop_products")
    persisted = fresh_collection.get(ids=["p001"], include=["metadatas"])
    print("\nPersistence check from a fresh client:")
    print(f"  p001 price={persisted['metadatas'][0]['price']} rating={persisted['metadatas'][0]['rating']}")


if __name__ == "__main__":
    main()
