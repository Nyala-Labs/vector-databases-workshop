from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRODUCTS_PATH = PROJECT_ROOT / "data" / "products.json"


def load_products(path: Path = PRODUCTS_PATH) -> list[dict[str, Any]]:
    """Load the fictional product catalog used throughout the workshop."""
    with path.open("r", encoding="utf-8") as product_file:
        products = json.load(product_file)

    if not isinstance(products, list):
        raise ValueError("products.json must contain a list of product objects")

    return products


def product_document(product: dict[str, Any]) -> str:
    """Build the text we embed for one product.

    A vector database does not understand a Python dictionary by itself. It
    understands vectors, and those vectors come from text. For this workshop we
    keep the text simple: the product name plus the description. Metadata like
    category and price stays separate so Chroma can filter on it later.
    """
    return f"{product['name']}. {product['description']}"


def product_metadata(product: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Return Chroma-safe metadata for one product."""
    return {
        "name": str(product["name"]),
        "category": str(product["category"]),
        "price": float(product["price"]),
        "rating": float(product["rating"]),
    }

