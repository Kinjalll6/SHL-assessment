from __future__ import annotations

import json
import logging
import os
import pickle
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

if os.getenv("CATALOG_DISABLE_VECTOR") == "1":
    faiss = None
    np = None
else:
    try:
        import faiss
        import numpy as np
    except Exception:  # pragma: no cover - exercised only in minimal local envs
        faiss = None
        np = None

MODEL_NAME = "all-MiniLM-L6-v2"


class CatalogStore:
    def __init__(self, catalog_path: str, index_path: str, meta_path: str):
        self.catalog_path = Path(catalog_path)
        self.index_path = Path(index_path)
        self.meta_path = Path(meta_path)
        self.products = self._load_catalog(self.catalog_path)
        self.index = None
        self.index_products: list[dict[str, Any]] = self.products
        self.model = None
        self._load_index()

    def _load_catalog(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            logging.warning("Catalog file missing at %s; using empty catalog", path)
            return []
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return payload
        return payload.get("products", [])

    def _load_index(self) -> None:
        if not self.index_path.exists() or not self.meta_path.exists():
            logging.warning("FAISS index or metadata missing; lexical search fallback enabled")
            return
        if faiss is None:
            logging.warning("FAISS unavailable; lexical search fallback enabled")
            return
        self.index = faiss.read_index(str(self.index_path))
        with self.meta_path.open("rb") as handle:
            self.index_products = pickle.load(handle)

    def search(self, query: str, top_k: int = 15) -> list[dict]:
        """Embed query, search FAISS, return top_k product dicts."""
        if not query.strip():
            return self.products[:top_k]
        if self.index is not None and self.model is not None and np is not None:
            return self._vector_search(query, top_k)
        if self.index is not None and np is not None:
            try:
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(MODEL_NAME)
                return self._vector_search(query, top_k)
            except Exception:
                logging.exception("Vector search unavailable; falling back to lexical search")
                self.index = None
                self.model = None
        return self._lexical_search(query, top_k)

    def _vector_search(self, query: str, top_k: int) -> list[dict]:
        query_vector = self.model.encode([query], convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(query_vector)
        scores, positions = self.index.search(query_vector, top_k)
        results = []
        for score, position in zip(scores[0], positions[0], strict=False):
            if position < 0:
                continue
            product = dict(self.index_products[int(position)])
            product["_score"] = float(score)
            results.append(product)
        return results

    def _lexical_search(self, query: str, top_k: int) -> list[dict]:
        terms = set(re.findall(r"[a-z0-9]+", query.lower()))
        scored = []
        for product in self.products:
            text = " ".join(
                str(value)
                for value in [
                    product.get("name"),
                    product.get("description"),
                    product.get("test_type"),
                    " ".join(product.get("job_levels") or []),
                    product.get("duration_minutes"),
                ]
                if value is not None
            ).lower()
            product_terms = set(re.findall(r"[a-z0-9]+", text))
            overlap = len(terms & product_terms)
            name_bonus = 2 if any(term in (product.get("name") or "").lower() for term in terms) else 0
            score = overlap + name_bonus
            item = dict(product)
            item["_score"] = float(score)
            scored.append(item)
        scored.sort(key=lambda item: item["_score"], reverse=True)
        return scored[:top_k]

    def get_by_name(self, name: str) -> dict | None:
        """Exact or fuzzy name lookup for comparison queries."""
        normalized = self._normalize_name(name)
        for product in self.products:
            if self._normalize_name(product.get("name", "")) == normalized:
                return product
        best_product = None
        best_score = 0.0
        for product in self.products:
            product_name = product.get("name", "")
            candidate = self._normalize_name(product_name)
            contains_score = 0.9 if normalized and normalized in candidate else 0.0
            fuzzy_score = SequenceMatcher(None, normalized, candidate).ratio()
            acronym_score = 0.85 if normalized and normalized == self._acronym(product_name) else 0.0
            score = max(contains_score, fuzzy_score, acronym_score)
            if score > best_score:
                best_product = product
                best_score = score
        return best_product if best_score >= 0.55 else None

    def get_all(self) -> list[dict]:
        """Return full catalog for prompt context injection."""
        return list(self.products)

    @staticmethod
    def _normalize_name(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()

    @staticmethod
    def _acronym(value: str) -> str:
        return "".join(word[0] for word in re.findall(r"[A-Za-z0-9]+", value)).lower()
