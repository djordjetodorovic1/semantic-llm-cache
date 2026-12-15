"""Offline unit tests for -test (Semantic Cache) and --no-cache experiment modes"""

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import pandas as pd
from src.config import EMBEDDING_DIMENSION, QDRANT_COLLECTION_NAME
from src.experiment_runner import (
    CSV_COLUMNS,
    load_questions,
    run_no_cache_experiment,
    run_semantic_cache_experiment,
)
from src.main import parse_args
from src.qdrant_store import get_qdrant_client, search_similar


def make_unit_vector(cosine_with_axis0: float = 1.0) -> list[float]:
    """Create a 3072-D unit vector with exact cosine similarity to [1, 0, ..., 0]"""
    vector = [0.0] * EMBEDDING_DIMENSION
    vector[0] = cosine_with_axis0
    vector[1] = math.sqrt(max(0.0, 1.0 - cosine_with_axis0 * cosine_with_axis0))
    return vector


class TestExperimentRunner(unittest.TestCase):
    """Tests for JSON loading, client reuse, both execution modes, stats, and file outputs"""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.results_dir = self.root / "results"
        self.qdrant_dir = self.root / "qdrant_test"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_questions_file(self, payload: dict) -> Path:
        path = self.root / "questions.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_1_2_load_questions_extracts_only_id_and_question(self) -> None:
        q_file = self._write_questions_file(
            {
                "questions": [
                    {
                        "id": "Q01",
                        "question": "What is a primary key?",
                        "role": "original",
                        "expected_cache_hit": False,
                        "note": "ignore me",
                    },
                    {
                        "id": "Q02",
                        "question": "Explain primary keys.",
                        "paraphrase_of": "Q01",
                        "expected_cache_hit": True,
                    },
                ]
            }
        )

        loaded = load_questions(q_file)
        self.assertEqual(
            loaded,
            [
                {"id": "Q01", "question": "What is a primary key?"},
                {"id": "Q02", "question": "Explain primary keys."},
            ],
        )

    def test_load_questions_validation_errors(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_questions(self.root / "missing.json")

        bad_json = self.root / "bad.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_questions(bad_json)

        empty_q = self._write_questions_file({"questions": [{"id": "Q01", "question": "   "}]})
        with self.assertRaises(ValueError):
            load_questions(empty_q)

    @patch("src.experiment_runner.get_qdrant_client", wraps=get_qdrant_client)
    @patch("src.experiment_runner.get_gemini_client")
    @patch("src.semantic_cache.generate_answer")
    @patch("src.semantic_cache.generate_embedding")
    def test_3_4_5_9_10_11_12_semantic_cache_mode_reuses_clients_and_records_results(
        self,
        mock_embed: MagicMock,
        mock_llm: MagicMock,
        mock_get_gemini: MagicMock,
        mock_get_qdrant: MagicMock,
    ) -> None:
        fake_gemini_client = MagicMock()
        mock_get_gemini.return_value = fake_gemini_client

        # Q01 -> MISS, Q02 -> HIT (paraphrase), Q03 -> MISS
        vec_a = make_unit_vector(1.0)
        vec_a_para = make_unit_vector(0.96)
        vec_b = make_unit_vector(0.0)
        mock_embed.side_effect = [vec_a, vec_a_para, vec_b]
        mock_llm.side_effect = ["Answer for Q01", "Answer for Q03"]

        q_file = self._write_questions_file(
            {
                "questions": [
                    {"id": "Q01", "question": "What is a primary key?", "role": "original"},
                    {"id": "Q02", "question": "Define primary key.", "paraphrase_of": "Q01"},
                    {"id": "Q03", "question": "What is a foreign key?", "role": "original"},
                ]
            }
        )

        outcome = run_semantic_cache_experiment(
            questions_file=q_file,
            threshold=0.90,
            results_dir=self.results_dir,
            qdrant_path=str(self.qdrant_dir),
        )

        # Clients initialized once and closed once
        mock_get_gemini.assert_called_once()
        fake_gemini_client.close.assert_called_once()
        mock_get_qdrant.assert_called_once()

        # Passed the reused Gemini client to embeddings & LLM
        for call in mock_embed.call_args_list:
            self.assertIs(call.kwargs["client"], fake_gemini_client)
        for call in mock_llm.call_args_list:
            self.assertIs(call.kwargs["client"], fake_gemini_client)

        summary = outcome["summary"]
        self.assertEqual(summary["mode"], "semantic_cache")
        self.assertNotEqual(summary["collection_name"], QDRANT_COLLECTION_NAME)
        self.assertEqual(summary["total_questions"], 3)
        self.assertEqual(summary["successful_requests"], 3)
        self.assertEqual(summary["failed_requests"], 0)
        self.assertEqual(summary["cache_hits"], 1)
        self.assertEqual(summary["cache_misses"], 2)
        self.assertAlmostEqual(summary["cache_hit_rate"], 1 / 3, places=5)
        self.assertAlmostEqual(summary["cache_miss_rate"], 2 / 3, places=5)
        self.assertEqual(summary["embedding_api_calls"], 3)
        self.assertEqual(summary["llm_api_calls"], 2)
        self.assertGreaterEqual(summary["total_execution_time_seconds"], 0.0)
        self.assertGreaterEqual(summary["average_response_time_seconds"], 0.0)

        # Verify order, statuses, and CSV/JSON files
        csv_path = Path(outcome["csv_path"])
        json_path = Path(outcome["json_path"])
        self.assertTrue(csv_path.is_file())
        self.assertTrue(json_path.is_file())

        df = pd.read_csv(csv_path)
        self.assertEqual(list(df.columns), CSV_COLUMNS)
        self.assertEqual(list(df["question_id"]), ["Q01", "Q02", "Q03"])
        self.assertEqual(list(df["cache_status"]), ["MISS", "HIT", "MISS"])
        self.assertEqual(list(df["embedding_called"]), [True, True, True])
        self.assertEqual(list(df["llm_called"]), [True, False, True])
        self.assertTrue((df["response_time_seconds"] >= 0).all())

        # Verify question_id is stored in Qdrant payload inside the experiment collection
        verify_client = get_qdrant_client(
            path=str(self.qdrant_dir),
            collection_name=summary["collection_name"],
        )
        try:
            hits = search_similar(
                verify_client,
                query_embedding=vec_a,
                limit=1,
                collection_name=summary["collection_name"],
            )
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].payload["question_id"], "Q01")
        finally:
            verify_client.close()

    @patch("src.experiment_runner.get_qdrant_client")
    @patch("src.semantic_cache.generate_embedding")
    @patch("src.experiment_runner.get_gemini_client")
    @patch("src.experiment_runner.generate_answer")
    def test_6_7_8_no_cache_mode_skips_embeddings_and_qdrant(
        self,
        mock_llm: MagicMock,
        mock_get_gemini: MagicMock,
        mock_embed: MagicMock,
        mock_get_qdrant: MagicMock,
    ) -> None:
        fake_gemini_client = MagicMock()
        mock_get_gemini.return_value = fake_gemini_client
        mock_llm.side_effect = ["Direct 1", "Direct 2"]

        q_file = self._write_questions_file(
            {
                "questions": [
                    {"id": "Q01", "question": "First question?"},
                    {"id": "Q02", "question": "Second question?"},
                ]
            }
        )

        outcome = run_no_cache_experiment(
            questions_file=q_file,
            results_dir=self.results_dir,
        )

        mock_get_gemini.assert_called_once()
        fake_gemini_client.close.assert_called_once()
        mock_embed.assert_not_called()
        mock_get_qdrant.assert_not_called()
        self.assertEqual(mock_llm.call_count, 2)
        for call in mock_llm.call_args_list:
            self.assertIs(call.kwargs["client"], fake_gemini_client)

        summary = outcome["summary"]
        self.assertEqual(summary["mode"], "no_cache")
        self.assertEqual(summary["total_questions"], 2)
        self.assertEqual(summary["successful_requests"], 2)
        self.assertEqual(summary["failed_requests"], 0)
        self.assertEqual(summary["embedding_api_calls"], 0)
        self.assertEqual(summary["llm_api_calls"], 2)

        df = pd.read_csv(outcome["csv_path"], keep_default_na=False)
        self.assertEqual(list(df["question_id"]), ["Q01", "Q02"])
        self.assertEqual(list(df["cache_status"]), ["N/A", "N/A"])
        self.assertEqual(list(df["embedding_called"]), [False, False])
        self.assertEqual(list(df["llm_called"]), [True, True])

    @patch("src.experiment_runner.get_gemini_client")
    @patch("src.experiment_runner.generate_answer")
    def test_13_previous_results_are_not_overwritten(
        self, mock_llm: MagicMock, mock_get_gemini: MagicMock
    ) -> None:
        mock_get_gemini.return_value = MagicMock()
        mock_llm.return_value = "Answer"

        q_file = self._write_questions_file(
            {"questions": [{"id": "Q01", "question": "Hello?"}]}
        )

        first = run_no_cache_experiment(q_file, results_dir=self.results_dir)
        second = run_no_cache_experiment(q_file, results_dir=self.results_dir)

        self.assertNotEqual(first["csv_path"], second["csv_path"])
        self.assertNotEqual(first["json_path"], second["json_path"])
        self.assertTrue(Path(first["csv_path"]).is_file())
        self.assertTrue(Path(second["csv_path"]).is_file())

    @patch("src.experiment_runner.get_gemini_client")
    @patch("src.semantic_cache.generate_answer")
    @patch("src.semantic_cache.generate_embedding")
    def test_14_errors_are_recorded_without_counting_as_hit_or_miss(
        self,
        mock_embed: MagicMock,
        mock_llm: MagicMock,
        mock_get_gemini: MagicMock,
    ) -> None:
        mock_get_gemini.return_value = MagicMock()
        mock_embed.side_effect = [
            make_unit_vector(1.0),
            RuntimeError("Gemini Embedding API error: quota exceeded"),
        ]
        mock_llm.return_value = "Answer 1"

        q_file = self._write_questions_file(
            {
                "questions": [
                    {"id": "Q01", "question": "Good question"},
                    {"id": "Q02", "question": "Failing question"},
                ]
            }
        )

        outcome = run_semantic_cache_experiment(
            questions_file=q_file,
            threshold=0.90,
            results_dir=self.results_dir,
            qdrant_path=str(self.qdrant_dir),
        )

        summary = outcome["summary"]
        self.assertEqual(summary["total_questions"], 2)
        self.assertEqual(summary["successful_requests"], 1)
        self.assertEqual(summary["failed_requests"], 1)
        self.assertEqual(summary["cache_hits"], 0)
        self.assertEqual(summary["cache_misses"], 1)

        df = pd.read_csv(outcome["csv_path"], keep_default_na=False)
        self.assertEqual(df.loc[1, "cache_status"], "N/A")
        self.assertIn("quota exceeded", str(df.loc[1, "error"]))
        self.assertTrue(Path(outcome["csv_path"]).is_file())
        self.assertTrue(Path(outcome["json_path"]).is_file())

    def test_15_cli_argument_parsing_supports_all_modes(self) -> None:
        with patch.object(sys, "argv", ["main.py", "-test", "test_questions.json", "--threshold", "0.80"]):
            args = parse_args()
            self.assertEqual(args.test_file, "test_questions.json")
            self.assertIsNone(args.no_cache_file)
            self.assertAlmostEqual(args.threshold, 0.80)

        with patch.object(sys, "argv", ["main.py", "--no-cache", "test_questions.json"]):
            args = parse_args()
            self.assertEqual(args.no_cache_file, "test_questions.json")
            self.assertIsNone(args.test_file)

        with patch.object(sys, "argv", ["main.py", "What is a database?"]):
            args = parse_args()
            self.assertIsNone(args.test_file)
            self.assertIsNone(args.no_cache_file)
            self.assertEqual(args.question, ["What is a database?"])


if __name__ == "__main__":
    unittest.main()
