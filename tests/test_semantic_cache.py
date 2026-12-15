"""Offline unit tests for the Semantic Cache module using temporary Qdrant storage"""

import math
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from src.config import EMBEDDING_DIMENSION
from src.qdrant_store import get_qdrant_client, insert_entry, search_similar
from src.semantic_cache import get_answer, get_cache_stats, reset_cache_stats


def make_unit_vector(cosine_with_axis0: float = 1.0) -> list[float]:
    """Create a 3072-D unit vector with exact cosine similarity to [1, 0, ..., 0]"""
    if not (-1.0 <= cosine_with_axis0 <= 1.0):
        raise ValueError("cosine_with_axis0 must be in [-1.0, 1.0].")
    vector = [0.0] * EMBEDDING_DIMENSION
    vector[0] = cosine_with_axis0
    vector[1] = math.sqrt(max(0.0, 1.0 - cosine_with_axis0 * cosine_with_axis0))
    return vector


class TestSemanticCache(unittest.TestCase):
    """Tests covering HIT/MISS logic, thresholds, TTL expiration, validation, and stats"""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.client = get_qdrant_client(path=self.temp_dir.name)
        reset_cache_stats()

    def tearDown(self) -> None:
        self.client.close()
        self.temp_dir.cleanup()

    @patch("src.semantic_cache.generate_answer")
    @patch("src.semantic_cache.generate_embedding")
    def test_1_cache_miss_stores_entry_and_calls_llm(
        self, mock_embed: MagicMock, mock_llm: MagicMock
    ) -> None:
        vec = make_unit_vector(1.0)
        mock_embed.return_value = vec
        mock_llm.return_value = "Semantic caching reuses answers for similar questions."

        result = get_answer("What is semantic caching?", client=self.client)

        self.assertEqual(result["cache_status"], "MISS")
        self.assertTrue(result["llm_called"])
        self.assertEqual(
            result["answer"], "Semantic caching reuses answers for similar questions."
        )
        mock_llm.assert_called_once_with("What is semantic caching?")

        stored = search_similar(self.client, query_embedding=vec, limit=1)
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0].payload["question"], "What is semantic caching?")
        self.assertEqual(
            stored[0].payload["answer"],
            "Semantic caching reuses answers for similar questions.",
        )

    @patch("src.semantic_cache.generate_answer")
    @patch("src.semantic_cache.generate_embedding")
    def test_2_cache_hit_returns_cached_answer_without_llm_call(
        self, mock_embed: MagicMock, mock_llm: MagicMock
    ) -> None:
        vec = make_unit_vector(1.0)
        insert_entry(
            client=self.client,
            question="What is Qdrant?",
            answer="Qdrant is a vector database.",
            embedding=vec,
        )
        mock_embed.return_value = vec

        result = get_answer("What is Qdrant?", client=self.client)

        self.assertEqual(result["cache_status"], "HIT")
        self.assertFalse(result["llm_called"])
        self.assertEqual(result["answer"], "Qdrant is a vector database.")
        self.assertEqual(result["matched_question"], "What is Qdrant?")
        self.assertAlmostEqual(result["similarity_score"], 1.0, places=5)
        mock_llm.assert_not_called()

    @patch("src.semantic_cache.generate_answer")
    @patch("src.semantic_cache.generate_embedding")
    def test_3_paraphrased_question_hits_when_above_threshold(
        self, mock_embed: MagicMock, mock_llm: MagicMock
    ) -> None:
        insert_entry(
            client=self.client,
            question="How does semantic caching work?",
            answer="It matches incoming queries against stored embeddings.",
            embedding=make_unit_vector(1.0),
        )
        mock_embed.return_value = make_unit_vector(0.95)

        result = get_answer(
            "Can you explain how semantic caching works?",
            threshold=0.90,
            client=self.client,
        )

        self.assertEqual(result["cache_status"], "HIT")
        self.assertFalse(result["llm_called"])
        self.assertEqual(
            result["answer"], "It matches incoming queries against stored embeddings."
        )
        self.assertEqual(result["matched_question"], "How does semantic caching work?")
        self.assertGreaterEqual(result["similarity_score"], 0.90)
        mock_llm.assert_not_called()

    @patch("src.semantic_cache.generate_answer")
    @patch("src.semantic_cache.generate_embedding")
    def test_4_similarity_below_threshold_causes_miss(
        self, mock_embed: MagicMock, mock_llm: MagicMock
    ) -> None:
        insert_entry(
            client=self.client,
            question="What is Python?",
            answer="Python is a programming language.",
            embedding=make_unit_vector(1.0),
        )
        mock_embed.return_value = make_unit_vector(0.75)
        mock_llm.return_value = "Qdrant is a vector search engine."

        result = get_answer(
            "What is Qdrant?",
            threshold=0.90,
            client=self.client,
        )

        self.assertEqual(result["cache_status"], "MISS")
        self.assertTrue(result["llm_called"])
        self.assertEqual(result["answer"], "Qdrant is a vector search engine.")
        self.assertAlmostEqual(result["similarity_score"], 0.75, places=4)
        mock_llm.assert_called_once()

    @patch("src.semantic_cache.generate_answer")
    @patch("src.semantic_cache.generate_embedding")
    def test_5_different_thresholds_change_hit_miss_decision(
        self, mock_embed: MagicMock, mock_llm: MagicMock
    ) -> None:
        insert_entry(
            client=self.client,
            question="Original question",
            answer="Cached answer",
            embedding=make_unit_vector(1.0),
        )
        mock_embed.return_value = make_unit_vector(0.92)
        mock_llm.return_value = "Fresh answer"

        hit_80 = get_answer("Paraphrase", threshold=0.80, client=self.client)
        self.assertEqual(hit_80["cache_status"], "HIT")
        self.assertFalse(hit_80["llm_called"])

        hit_90 = get_answer("Paraphrase", threshold=0.90, client=self.client)
        self.assertEqual(hit_90["cache_status"], "HIT")
        self.assertFalse(hit_90["llm_called"])
        mock_llm.assert_not_called()

        miss_95 = get_answer("Paraphrase", threshold=0.95, client=self.client)
        self.assertEqual(miss_95["cache_status"], "MISS")
        self.assertTrue(miss_95["llm_called"])
        self.assertEqual(miss_95["answer"], "Fresh answer")
        mock_llm.assert_called_once()

    @patch("src.semantic_cache.generate_answer")
    @patch("src.semantic_cache.generate_embedding")
    def test_6_expired_entry_never_produces_cache_hit(
        self, mock_embed: MagicMock, mock_llm: MagicMock
    ) -> None:
        vec = make_unit_vector(1.0)
        past_ts = datetime.now(timezone.utc).timestamp() - 3600.0
        insert_entry(
            client=self.client,
            question="What is TTL?",
            answer="Old expired answer",
            embedding=vec,
            created_at=past_ts - 86400.0,
            expires_at=past_ts,
        )
        mock_embed.return_value = vec
        mock_llm.return_value = "Fresh TTL answer"

        result = get_answer("What is TTL?", client=self.client)

        self.assertEqual(result["cache_status"], "MISS")
        self.assertTrue(result["llm_called"])
        self.assertEqual(result["answer"], "Fresh TTL answer")
        mock_llm.assert_called_once_with("What is TTL?")

    @patch("src.semantic_cache.generate_answer")
    @patch("src.semantic_cache.generate_embedding")
    def test_expired_nearest_entry_does_not_hide_valid_alternative(
        self, mock_embed: MagicMock, mock_llm: MagicMock
    ) -> None:
        now_ts = datetime.now(timezone.utc).timestamp()
        insert_entry(
            client=self.client,
            question="Expired exact match",
            answer="Stale answer",
            embedding=make_unit_vector(1.0),
            created_at=now_ts - 7200.0,
            expires_at=now_ts - 60.0,
        )
        insert_entry(
            client=self.client,
            question="Valid near match",
            answer="Valid cached answer",
            embedding=make_unit_vector(0.95),
            created_at=now_ts,
            expires_at=now_ts + 3600.0,
        )
        mock_embed.return_value = make_unit_vector(1.0)

        result = get_answer("Expired exact match", threshold=0.90, client=self.client)

        self.assertEqual(result["cache_status"], "HIT")
        self.assertFalse(result["llm_called"])
        self.assertEqual(result["answer"], "Valid cached answer")
        mock_llm.assert_not_called()

    @patch("src.semantic_cache.generate_answer")
    @patch("src.semantic_cache.generate_embedding")
    def test_7_valid_ttl_produces_cache_hit(
        self, mock_embed: MagicMock, mock_llm: MagicMock
    ) -> None:
        vec = make_unit_vector(1.0)
        now_ts = datetime.now(timezone.utc).timestamp()
        insert_entry(
            client=self.client,
            question="What is cosine similarity?",
            answer="A measure of angle between two vectors.",
            embedding=vec,
            created_at=now_ts,
            expires_at=now_ts + 3600.0,
        )
        mock_embed.return_value = vec

        result = get_answer("What is cosine similarity?", client=self.client)

        self.assertEqual(result["cache_status"], "HIT")
        self.assertFalse(result["llm_called"])
        self.assertEqual(result["answer"], "A measure of angle between two vectors.")
        mock_llm.assert_not_called()

    def test_8_invalid_input_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            get_answer("", client=self.client)
        with self.assertRaises(ValueError):
            get_answer("   \n\t  ", client=self.client)

    def test_9_invalid_threshold_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            get_answer("Valid question", threshold=-0.1, client=self.client)
        with self.assertRaises(ValueError):
            get_answer("Valid question", threshold=1.01, client=self.client)
        with self.assertRaises(ValueError):
            get_answer("Valid question", threshold=True, client=self.client)  # type: ignore[arg-type]

    @patch("src.semantic_cache.generate_answer")
    @patch("src.semantic_cache.generate_embedding")
    def test_10_cache_statistics_track_hits_misses_and_llm_calls(
        self, mock_embed: MagicMock, mock_llm: MagicMock
    ) -> None:
        vec_a = make_unit_vector(1.0)
        mock_embed.return_value = vec_a
        mock_llm.return_value = "Answer A"

        # 1st call -> MISS (LLM called)
        get_answer("Question A", client=self.client)
        stats = get_cache_stats()
        self.assertEqual(stats, {"hits": 0, "misses": 1})

        # 2nd call -> HIT (LLM not called)
        get_answer("Question A", client=self.client)
        stats = get_cache_stats()
        self.assertEqual(stats, {"hits": 1, "misses": 1})

        # 3rd call -> HIT (LLM not called)
        get_answer("Question A", client=self.client)
        stats = get_cache_stats()
        self.assertEqual(stats, {"hits": 2, "misses": 1})


if __name__ == "__main__":
    unittest.main()
