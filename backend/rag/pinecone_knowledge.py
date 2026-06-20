"""Pinecone index access using hosted embeddings (llama-text-embed-v2), no langchain-pinecone."""

from __future__ import annotations

import os
import uuid
from typing import Any

from pinecone import Pinecone

EMBED_MODEL = "llama-text-embed-v2"
# LangChain JS PineconeStore typically stores page text under this metadata key
TEXT_METADATA_KEY = "text"


def _require_env(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        raise ValueError(f"Missing {name}")
    return v


def _pinecone() -> Pinecone:
    return Pinecone(api_key=_require_env("PINECONE_API_KEY"))


def _index():
    return _pinecone().Index(_require_env("PINECONE_INDEX"))


def _embedding_vectors(response: Any) -> list[list[float]]:
    """Normalize Pinecone inference embed responses across SDK versions."""
    data = getattr(response, "data", None)
    if data is None and isinstance(response, dict):
        data = response.get("data") or response.get("embeddings")
    if data is None:
        raise ValueError("Unexpected embed response shape from Pinecone")

    vectors: list[list[float]] = []
    for item in data:
        values = getattr(item, "values", None)
        if values is None and isinstance(item, dict):
            values = item.get("values")
        if values is None:
            continue
        vectors.append(list(values))
    return vectors


def embed_texts(texts: list[str], *, input_type: str) -> list[list[float]]:
    if not texts:
        return []
    pc = _pinecone()
    response = pc.inference.embed(
        model=EMBED_MODEL,
        inputs=texts,
        parameters={"input_type": input_type, "truncate": "END"},
    )
    return _embedding_vectors(response)


def upsert_document_chunks(texts: list[str], batch_size: int = 96) -> None:
    index = _index()
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        vectors = embed_texts(batch, input_type="passage")
        if len(vectors) != len(batch):
            raise RuntimeError("Embedding batch size mismatch")

        upsert_rows = []
        for vec, text in zip(vectors, batch, strict=True):
            upsert_rows.append(
                {
                    "id": str(uuid.uuid4()),
                    "values": vec,
                    "metadata": {TEXT_METADATA_KEY: text[:40000]},
                }
            )
        index.upsert(vectors=upsert_rows)


def similarity_search(query: str, k: int = 10) -> list[str]:
    index = _index()
    qv = embed_texts([query], input_type="query")[0]
    result = index.query(vector=qv, top_k=k, include_metadata=True)

    matches = getattr(result, "matches", None)
    if matches is None and isinstance(result, dict):
        matches = result.get("matches", [])

    chunks: list[str] = []
    for m in matches or []:
        meta = getattr(m, "metadata", None) or {}
        if isinstance(m, dict):
            meta = m.get("metadata") or {}
        text = meta.get(TEXT_METADATA_KEY) or meta.get("text") or ""
        if text:
            chunks.append(str(text))
    return chunks
