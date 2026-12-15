"""Local Qdrant vector store module for semantic cache storage and search"""

from datetime import datetime, timezone
from typing import Any
from uuid import NAMESPACE_DNS, UUID, uuid4, uuid5
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    PointStruct,
    Range,
    ScoredPoint,
    VectorParams,
)
from src.config import (
    DEFAULT_TTL_SECONDS,
    EMBEDDING_DIMENSION,
    QDRANT_COLLECTION_NAME,
    QDRANT_PATH,
)


def _validate_dimension(vector: list[float]) -> None:
    """Validate that the vector matches the configured embedding dimension"""
    if len(vector) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected embedding dimension {EMBEDDING_DIMENSION}, got {len(vector)}."
        )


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


def get_qdrant_client(
    path: str = QDRANT_PATH,
    collection_name: str = QDRANT_COLLECTION_NAME,
) -> QdrantClient:
    """Create a local QdrantClient and ensure the target collection exists"""
    client = QdrantClient(path=path)
    try:
        ensure_collection(client=client, collection_name=collection_name)
    except Exception:
        client.close()
        raise
    return client


def _resolve_point_id(point_id: str | None, question_id: str | None) -> str:
    """Return a valid UUID string for PointStruct.id from point_id or question_id"""
    if point_id is not None:
        return point_id
    if question_id is not None:
        try:
            return str(UUID(question_id))
        except ValueError:
            return str(uuid5(NAMESPACE_DNS, f"question:{question_id}"))
    return str(uuid4())


def insert_entry(
    client: QdrantClient,
    question: str,
    answer: str,
    embedding: list[float],
    collection_name: str = QDRANT_COLLECTION_NAME,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    point_id: str | None = None,
    created_at: float | None = None,
    expires_at: float | None = None,
    question_id: str | None = None,
) -> str:
    """Insert a question, answer, and embedding vector into Qdrant using PointStruct"""
    _validate_dimension(embedding)
    if ttl_seconds <= 0 and expires_at is None:
        raise ValueError("ttl_seconds must be greater than 0.")

    now_ts = created_at if created_at is not None else datetime.now(timezone.utc).timestamp()
    expires_ts = expires_at if expires_at is not None else now_ts + float(ttl_seconds)
    record_id = _resolve_point_id(point_id, question_id)

    payload: dict[str, Any] = {
        "question": question,
        "answer": answer,
        "created_at": float(now_ts),
        "expires_at": float(expires_ts),
    }
    if question_id is not None:
        payload["question_id"] = question_id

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
    exclude_expired: bool = True,
    now_timestamp: float | None = None,
) -> list[ScoredPoint]:
    """Search Qdrant for the most similar stored vectors using cosine similarity."""
    _validate_dimension(query_embedding)

    query_filter: Filter | None = None
    if exclude_expired:
        current_ts = (
            now_timestamp if now_timestamp is not None else datetime.now(timezone.utc).timestamp()
        )
        query_filter = Filter(
            must=[
                FieldCondition(
                    key="expires_at",
                    range=Range(gt=current_ts),
                )
            ]
        )

    response = client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
    )
    return response.points
