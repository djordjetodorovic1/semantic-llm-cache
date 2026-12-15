"""Pytest tests for matched_question_id and best_candidate_id in get_answer()"""

import math
from typing import Any
from qdrant_client import QdrantClient
from src.config import EMBEDDING_DIMENSION
from src.qdrant_store import ensure_collection
from src.semantic_cache import get_answer


def _make_unit_vector(cosine_with_axis0: float) -> list[float]:
    """Create a 3072-D unit vector with exact cosine similarity to [1, 0, ..., 0]"""
    vector = [0.0] * EMBEDDING_DIMENSION
    vector[0] = cosine_with_axis0
    vector[1] = math.sqrt(max(0.0, 1.0 - cosine_with_axis0 * cosine_with_axis0))
    return vector


def _patch_gemini(monkeypatch: Any, vector_map: dict[str, list[float]]) -> None:
    """Monkeypatch embedding and LLM calls in src.semantic_cache with deterministic fakes"""

    def fake_generate_embedding(text: str, client: Any = None) -> list[float]:
        return vector_map[text]

    def fake_generate_answer(question: str, client: Any = None) -> str:
        return f"answer to: {question}"

    monkeypatch.setattr("src.semantic_cache.generate_embedding", fake_generate_embedding)
    monkeypatch.setattr("src.semantic_cache.generate_answer", fake_generate_answer)


def test_matched_question_id_hit_and_miss(monkeypatch: Any) -> None:
    """Verify Q01 MISS, Q21 MISS, and Q31 HIT match against Q01 at threshold 0.90"""
    q01 = "What is a primary key?"
    q21 = "How does TCP congestion control work?"
    q31 = "Can you explain what a primary key is?"

    vector_map = {
        q01: _make_unit_vector(1.0),
        q21: _make_unit_vector(0.0),
        q31: _make_unit_vector(0.96),
    }
    _patch_gemini(monkeypatch, vector_map)

    client = QdrantClient(":memory:")
    collection_name = "test_case_1"
    ensure_collection(client=client, collection_name=collection_name)

    try:
        res_q01 = get_answer(
            q01,
            threshold=0.90,
            client=client,
            collection_name=collection_name,
            question_id="Q01",
        )
        assert res_q01["cache_status"] == "MISS"
        assert res_q01["matched_question_id"] is None

        res_q21 = get_answer(
            q21,
            threshold=0.90,
            client=client,
            collection_name=collection_name,
            question_id="Q21",
        )
        assert res_q21["cache_status"] == "MISS"
        assert res_q21["matched_question_id"] is None

        res_q31 = get_answer(
            q31,
            threshold=0.90,
            client=client,
            collection_name=collection_name,
            question_id="Q31",
        )
        assert res_q31["cache_status"] == "HIT"
        assert res_q31["matched_question_id"] == "Q01"
        assert res_q31["best_candidate_id"] == "Q01"
    finally:
        client.close()


def test_paraphrase_below_threshold_records_best_candidate_id(monkeypatch: Any) -> None:
    """Verify MISS below threshold keeps matched_question_id None and sets best_candidate_id"""
    q01 = "What is a primary key?"
    q31 = "Can you explain what a primary key is?"

    vector_map = {
        q01: _make_unit_vector(1.0),
        q31: _make_unit_vector(0.85),
    }
    _patch_gemini(monkeypatch, vector_map)

    client = QdrantClient(":memory:")
    collection_name = "test_case_2"
    ensure_collection(client=client, collection_name=collection_name)

    try:
        res_q01 = get_answer(
            q01,
            threshold=0.90,
            client=client,
            collection_name=collection_name,
            question_id="Q01",
        )
        assert res_q01["cache_status"] == "MISS"

        res_q31 = get_answer(
            q31,
            threshold=0.90,
            client=client,
            collection_name=collection_name,
            question_id="Q31",
        )
        assert res_q31["cache_status"] == "MISS"
        assert res_q31["matched_question_id"] is None
        assert res_q31["best_candidate_id"] == "Q01"
        assert res_q31["similarity_score"] is not None
    finally:
        client.close()
