"""Semantic Cache coordinator module implementing HIT/MISS logic, thresholds, TTL, and stats"""

import logging
from typing import Any
from google import genai
from qdrant_client import QdrantClient
from src.config import (
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TTL_SECONDS,
    QDRANT_COLLECTION_NAME,
)
from src.embeddings import generate_embedding
from src.llm import generate_answer
from src.qdrant_store import (
    get_qdrant_client,
    insert_entry,
    search_similar,
)

logger = logging.getLogger(__name__)

_cache_stats: dict[str, int] = {
    "hits": 0,
    "misses": 0,
}


def get_cache_stats() -> dict[str, int]:
    """Return a copy of the in-memory cache statistics"""
    return dict(_cache_stats)


def reset_cache_stats() -> None:
    """Reset the in-memory cache statistics counters to zero"""
    _cache_stats["hits"] = 0
    _cache_stats["misses"] = 0


def validate_threshold(threshold: float | None) -> float:
    """Validate and return the similarity threshold within [0.0, 1.0]"""
    raw = DEFAULT_SIMILARITY_THRESHOLD if threshold is None else threshold
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError("Similarity threshold must be a numeric value between 0.0 and 1.0.")
    value = float(raw)
    if not (0.0 <= value <= 1.0):
        raise ValueError(
            f"Similarity threshold must be between 0.0 and 1.0, got {value}."
        )
    return value


def get_answer(
    question: str,
    threshold: float | None = None,
    client: QdrantClient | None = None,
    collection_name: str = QDRANT_COLLECTION_NAME,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    gemini_client: genai.Client | None = None,
    question_id: str | None = None,
) -> dict[str, Any]:
    """Retrieve a cached answer on semantic HIT or generate and store one on MISS"""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    cleaned_question = question.strip()
    effective_threshold = validate_threshold(threshold)

    query_embedding = (
        generate_embedding(cleaned_question, client=gemini_client)
        if gemini_client is not None
        else generate_embedding(cleaned_question)
    )

    owns_client = client is None
    active_client = get_qdrant_client(collection_name=collection_name) if owns_client else client

    try:
        try:
            candidates = search_similar(
                client=active_client,
                query_embedding=query_embedding,
                limit=1,
                collection_name=collection_name,
            )
        except Exception as exc:
            raise RuntimeError(f"Qdrant search failed: {exc}") from exc

        best_score: float | None = None
        best_question: str | None = None
        best_candidate_id: str | None = None

        if candidates:
            best_match = candidates[0]
            payload = best_match.payload or {}
            best_score = float(best_match.score)
            best_question = payload.get("question")
            best_candidate_id = payload.get("question_id")
            cached_answer = payload.get("answer")

            if cached_answer and best_score >= effective_threshold:
                _cache_stats["hits"] += 1
                return {
                    "answer": cached_answer,
                    "cache_status": "HIT",
                    "similarity_score": best_score,
                    "matched_question_id": best_candidate_id,
                    "best_candidate_id": best_candidate_id,
                    "matched_question": best_question,
                    "embedding_called": True,
                    "llm_called": False,
                    "threshold": effective_threshold,
                }

        answer = (
            generate_answer(cleaned_question, client=gemini_client)
            if gemini_client is not None
            else generate_answer(cleaned_question)
        )
        _cache_stats["misses"] += 1

        if answer and answer.strip():
            try:
                insert_entry(
                    client=active_client,
                    question=cleaned_question,
                    answer=answer,
                    embedding=query_embedding,
                    collection_name=collection_name,
                    ttl_seconds=ttl_seconds,
                    question_id=question_id,
                )
            except Exception:
                logger.exception("Failed to store cache entry in Qdrant")

        return {
            "answer": answer,
            "cache_status": "MISS",
            "similarity_score": best_score,
            "matched_question_id": None,
            "best_candidate_id": best_candidate_id,
            "matched_question": best_question,
            "embedding_called": True,
            "llm_called": True,
            "threshold": effective_threshold,
        }
    finally:
        if owns_client:
            active_client.close()
