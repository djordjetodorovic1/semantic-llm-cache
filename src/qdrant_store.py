"""Local Qdrant vector store module for semantic cache storage and search"""

from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, ScoredPoint, VectorParams
from src.config import (
    EMBEDDING_DIMENSION,
    QDRANT_COLLECTION_NAME,
    QDRANT_PATH,
)


def get_qdrant_client(path: str = QDRANT_PATH) -> QdrantClient:
    """Create and return a QdrantClient running in local persistence mode."""
    return QdrantClient(path=path)


def ensure_collection(
    client: QdrantClient,
    collection_name: str = QDRANT_COLLECTION_NAME,
    vector_size: int = EMBEDDING_DIMENSION,
) -> None:
    """Create the Qdrant collection with COSINE distance if it does not already exist"""
    if not client.collection_exists(collection_name=collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            ),
        )


def insert_entry(
    client: QdrantClient,
    question: str,
    answer: str,
    embedding: list[float],
    collection_name: str = QDRANT_COLLECTION_NAME,
    ttl_seconds: int = 86400,
    point_id: str | None = None,
) -> str:
    """Insert a question, answer, and embedding vector into Qdrant using PointStruct"""
    if len(embedding) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected embedding dimension {EMBEDDING_DIMENSION}, got {len(embedding)}."
        )

    ensure_collection(client=client, collection_name=collection_name)

    now = datetime.now(timezone.utc)
    expires = now + timedelta(seconds=ttl_seconds)
    record_id = point_id or str(uuid4())

    payload: dict[str, Any] = {
        "question": question,
        "answer": answer,
        "created_at": now.isoformat(),
        "expires_at": expires.isoformat(),
    }

    point = PointStruct(
        id=record_id,
        vector=embedding,
        payload=payload,
    )

    client.upsert(
        collection_name=collection_name,
        points=[point],
    )
    return record_id


def search_similar(
    client: QdrantClient,
    query_embedding: list[float],
    limit: int = 1,
    collection_name: str = QDRANT_COLLECTION_NAME,
) -> list[ScoredPoint]:
    """Search Qdrant for the most similar stored vectors using cosine similarity."""
    if len(query_embedding) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected query embedding dimension {EMBEDDING_DIMENSION}, got {len(query_embedding)}."
        )

    ensure_collection(client=client, collection_name=collection_name)

    response = client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=limit,
        with_payload=True,
    )
    return response.points
