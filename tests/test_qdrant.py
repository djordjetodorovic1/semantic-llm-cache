"""Unit tests for the local Qdrant vector store module (no Gemini API calls)"""

import tempfile
import unittest
from qdrant_client.models import Distance
from src.config import EMBEDDING_DIMENSION, QDRANT_COLLECTION_NAME
from src.qdrant_store import (
    ensure_collection,
    get_qdrant_client,
    insert_entry,
    search_similar,
)


def make_test_vector(fill_value: float = 0.0, index_one: int = 0) -> list[float]:
    """Create a 3072-dimensional test vector without calling the Gemini API"""
    vector = [fill_value] * EMBEDDING_DIMENSION
    vector[index_one] = 1.0
    return vector


class TestQdrantStore(unittest.TestCase):
    """Tests for local Qdrant collection creation, insertion, and similarity search"""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.client = get_qdrant_client(path=self.temp_dir.name)

    def tearDown(self) -> None:
        self.client.close()
        self.temp_dir.cleanup()

    def test_ensure_collection_creates_with_correct_config_and_is_idempotent(self) -> None:
        ensure_collection(self.client)
        self.assertTrue(self.client.collection_exists(QDRANT_COLLECTION_NAME))

        # Calling ensure_collection again should not fail or recreate unnecessarily
        ensure_collection(self.client)

        info = self.client.get_collection(QDRANT_COLLECTION_NAME)
        vectors_config = info.config.params.vectors
        self.assertEqual(vectors_config.size, EMBEDDING_DIMENSION)
        self.assertEqual(vectors_config.distance, Distance.COSINE)

    def test_insert_and_search_similar(self) -> None:
        vec_a = make_test_vector(index_one=0)
        vec_b = make_test_vector(index_one=1)

        point_id = insert_entry(
            client=self.client,
            question="What is Qdrant?",
            answer="Qdrant is a vector database.",
            embedding=vec_a,
        )
        insert_entry(
            client=self.client,
            question="What is Python?",
            answer="Python is a programming language.",
            embedding=vec_b,
        )

        results = search_similar(client=self.client, query_embedding=vec_a, limit=1)
        self.assertEqual(len(results), 1)

        top = results[0]
        self.assertEqual(str(top.id), point_id)
        self.assertAlmostEqual(top.score, 1.0, places=5)
        self.assertIsNotNone(top.payload)
        self.assertEqual(top.payload["question"], "What is Qdrant?")
        self.assertEqual(top.payload["answer"], "Qdrant is a vector database.")
        self.assertIn("created_at", top.payload)
        self.assertIn("expires_at", top.payload)

    def test_invalid_vector_dimension_raises_value_error(self) -> None:
        bad_vector = [0.1] * 10
        with self.assertRaises(ValueError):
            insert_entry(
                client=self.client,
                question="Invalid",
                answer="Invalid",
                embedding=bad_vector,
            )
        with self.assertRaises(ValueError):
            search_similar(client=self.client, query_embedding=bad_vector)


if __name__ == "__main__":
    unittest.main()
