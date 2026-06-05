from __future__ import annotations

import chromadb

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


def build_where_filter(category: str, max_price_text: str) -> dict[str, object] | None:
    filters: list[dict[str, object]] = []

    if category:
        filters.append({"category": {"$eq": category}})

    if max_price_text:
        try:
            max_price = float(max_price_text)
        except ValueError:
            print("Max price was not a number, so that filter was ignored.")
        else:
            filters.append({"price": {"$lte": max_price}})

    if not filters:
        return None

    if len(filters) == 1:
        return filters[0]

    return {"$and": filters}


def main() -> None:
    """
    Interactive vector search:
    This tiny app is the same pipeline as the lesson scripts, but in a loop.
    You type ordinary language. Chroma embeds that text locally, searches the
    stored product vectors, applies optional metadata filters, and returns the
    closest matches.

    Type "quit" when you are done. The collection is persistent, so the product
    data lives in ./chroma_store after the app exits.
    """
    client = chromadb.PersistentClient(path="./chroma_store")
    collection = client.get_or_create_collection(name="workshop_products")
    seed_collection(collection)

    print("Vector product search")
    print('Type a natural-language query, or "quit" to exit.')

    while True:
        query = input("\nQuery: ").strip()
        if query.lower() in {"quit", "exit"}:
            print("Goodbye.")
            break

        if not query:
            print("Please enter a query or type quit.")
            continue

        category = input("Optional category filter (blank for any): ").strip()
        max_price_text = input("Optional max price (blank for any): ").strip()
        where_filter = build_where_filter(category, max_price_text)

        query_arguments: dict[str, object] = {
            "query_texts": [query],
            "n_results": 5,
        }
        if where_filter is not None:
            query_arguments["where"] = where_filter

        results = collection.query(**query_arguments)

        if not results["ids"][0]:
            print("No matches found with those filters.")
            continue

        print("\nResults:")
        for rank, metadata in enumerate(results["metadatas"][0], start=1):
            print(
                f"{rank}. {metadata['name']} "
                f"({metadata['category']}, ${metadata['price']:.2f}, rating={metadata['rating']:.1f})"
            )


if __name__ == "__main__":
    main()
