"""Unit and integration tests for the LLM module."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from src.llm import generate_answer


class TestLLMUnit(unittest.TestCase):
    """Unit tests for generate_answer without calling the live Gemini API"""

    def test_empty_question_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            generate_answer("")
        with self.assertRaises(ValueError):
            generate_answer("   ")

    @patch("src.llm.get_gemini_client")
    def test_generate_answer_returns_text(self, mock_get_client: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(
            text="  Semantic caching stores answers by meaning.  "
        )
        mock_get_client.return_value = mock_client

        answer = generate_answer("What is semantic caching?")

        self.assertEqual(answer, "Semantic caching stores answers by meaning.")
        mock_client.models.generate_content.assert_called_once()

    @patch("src.llm.get_gemini_client")
    def test_empty_llm_response_raises_runtime_error(self, mock_get_client: MagicMock) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(text="")
        mock_get_client.return_value = mock_client

        with self.assertRaises(RuntimeError):
            generate_answer("What is semantic caching?")


class TestLLMIntegration(unittest.TestCase):
    """Integration tests that call the live Gemini LLM API"""

    @unittest.skipUnless(
        os.getenv("RUN_INTEGRATION_TESTS") == "1",
        "Integration test skipped. Set RUN_INTEGRATION_TESTS=1 to run.",
    )
    def test_live_answer_generation(self) -> None:
        answer = generate_answer("Reply with one short sentence: what is caching?")
        self.assertIsInstance(answer, str)
        self.assertTrue(len(answer) > 0)


if __name__ == "__main__":
    unittest.main()
