from __future__ import annotations

import json
import pickle
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

CATALOG_PATH = Path("data/catalog.json")
INDEX_PATH = Path("data/catalog.faiss")
META_PATH = Path("data/catalog_meta.pkl")
MODEL_NAME = "all-MiniLM-L6-v2"


def _load_products(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return payload.get("products", [])
    return payload


def _document(product: dict) -> str:
    return " ".join(
        str(value)
        for value in [
            product.get("name"),
            product.get("description"),
            product.get("test_type"),
            " ".join(product.get("job_levels") or []),
            product.get("duration_minutes"),
        ]
        if value is not None
    )


def build_index(
    catalog_path: Path = CATALOG_PATH,
    index_path: Path = INDEX_PATH,
    meta_path: Path = META_PATH,
) -> None:
    products = _load_products(catalog_path)
    if not products:
        raise RuntimeError(f"No products found in {catalog_path}")

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode([_document(product) for product in products], convert_to_numpy=True)
    embeddings = embeddings.astype("float32")
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    with meta_path.open("wb") as handle:
        pickle.dump(products, handle)
    print(f"Wrote {len(products)} vectors to {index_path} and metadata to {meta_path}")


if __name__ == "__main__":
    build_index()
