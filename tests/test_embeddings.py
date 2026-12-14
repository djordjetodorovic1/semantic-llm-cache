"""Unit and integration tests for the embeddings module"""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from src.config import EMBEDDING_DIMENSION
from src.embeddings import generate_embedding


class TestEmbeddingsUnit(unittest.TestCase):
    """Unit tests for generate_embedding without calling the live Gemini API"""

    def test_empty_text_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            generate_embedding("")
        with self.assertRaises(ValueError):
            generate_embedding("   ")

    @patch("src.embeddings.get_gemini_client")
    def test_generate_embedding_returns_float_list(self, mock_get_client: MagicMock) -> None:
        fake_values = [0.1] * EMBEDDING_DIMENSION
        mock_response = SimpleNamespace(
            embeddings=[SimpleNamespace(values=fake_values)]
        )
        mock_client = MagicMock()
        mock_client.models.embed_content.return_value = mock_response
        mock_get_client.return_value = mock_client

        result = generate_embedding("What is semantic caching?")

        self.assertIsInstance(result, list)
        self.assertEqual(len(result), EMBEDDING_DIMENSION)
        self.assertTrue(all(isinstance(x, float) for x in result))
        mock_client.models.embed_content.assert_called_once()

    @patch("src.embeddings.get_gemini_client")
    def test_empty_api_response_raises_runtime_error(self, mock_get_client: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.models.embed_content.return_value = SimpleNamespace(embeddings=[])
        mock_get_client.return_value = mock_client

        with self.assertRaises(RuntimeError):
            generate_embedding("Hello world")


class TestEmbeddingsIntegration(unittest.TestCase):
    """Integration tests that call the live Gemini Embedding API"""

    @unittest.skipUnless(
        os.getenv("RUN_INTEGRATION_TESTS") == "1",
        "Integration test skipped. Set RUN_INTEGRATION_TESTS=1 to run.",
    )
    def test_live_embedding_generation(self) -> None:
        vector = generate_embedding("What is a vector database?")
        self.assertIsInstance(vector, list)
        self.assertEqual(len(vector), EMBEDDING_DIMENSION)
        self.assertTrue(all(isinstance(v, float) for v in vector))


if __name__ == "__main__":
    unittest.main()
