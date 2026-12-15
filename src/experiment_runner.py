"""Experiment runner for Semantic Cache (-test) and baseline (--no-cache) modes"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import pandas as pd
from src.config import (
    EMBEDDING_MODEL,
    EXPERIMENT_COLLECTION_PREFIX,
    LLM_MODEL,
    QDRANT_PATH,
    RESULTS_DIR,
    get_gemini_client,
)
from src.llm import generate_answer
from src.qdrant_store import get_qdrant_client
from src.semantic_cache import get_answer, validate_threshold

CSV_COLUMNS: list[str] = [
    "question_id",
    "question",
    "mode",
    "threshold",
    "cache_status",
    "similarity_score",
    "matched_question_id",
    "best_candidate_id",
    "matched_question",
    "response_time_seconds",
    "embedding_called",
    "llm_called",
    "response",
    "error",
]


def load_questions(file_path: str | Path) -> list[dict[str, str]]:
    """Load and validate questions from JSON, extracting only 'id' and 'question'"""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Questions file not found: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in questions file '{path}': {exc}") from exc

    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        raise ValueError(
            f"Questions file '{path}' must be a JSON object containing a 'questions' list."
        )

    extracted: list[dict[str, str]] = []
    for index, item in enumerate(data["questions"]):
        if not isinstance(item, dict):
            raise ValueError(f"Question entry at index {index} must be a JSON object.")
        if "id" not in item or "question" not in item:
            raise ValueError(
                f"Question entry at index {index} must contain 'id' and 'question' fields."
            )

        raw_id = item["id"]
        raw_question = item["question"]
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ValueError(f"Question entry at index {index} has an empty or invalid 'id'.")
        if not isinstance(raw_question, str) or not raw_question.strip():
            raise ValueError(
                f"Question entry '{raw_id}' has an empty or invalid 'question' text."
            )

        extracted.append(
            {
                "id": raw_id.strip(),
                "question": raw_question.strip(),
            }
        )

    if not extracted:
        raise ValueError(f"Questions list in '{path}' is empty.")

    return extracted


def _close_gemini_client(client: Any) -> None:
    """Close the Gemini client if supported and clear the singleton cache"""
    if client is not None and hasattr(client, "close"):
        client.close()
    get_gemini_client.cache_clear()


def _build_unique_result_paths(
    results_dir: Path,
    tag: str,
) -> tuple[Path, Path]:
    """Generate non-overwriting CSV and JSON output paths inside results_dir"""
    results_dir.mkdir(parents=True, exist_ok=True)
    counter = 1
    while True:
        csv_path = results_dir / f"questions_{tag}_{counter}.csv"
        json_path = results_dir / f"summary_{tag}_{counter}.json"
        if not csv_path.exists() and not json_path.exists():
            return csv_path, json_path
        counter += 1


def _save_results(
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    results_dir: str | Path,
    tag: str,
) -> tuple[Path, Path]:
    """Write per-question CSV and aggregate JSON summary to disk"""
    csv_path, json_path = _build_unique_result_paths(
        results_dir=Path(results_dir),
        tag=tag,
    )
    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    df.to_csv(csv_path, index=False, encoding="utf-8")
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return csv_path, json_path


def run_semantic_cache_experiment(
    questions_file: str | Path,
    threshold: float | None = None,
    results_dir: str | Path = RESULTS_DIR,
    qdrant_path: str = QDRANT_PATH,
    collection_name: str | None = None,
) -> dict[str, Any]:
    """Run all questions sequentially through the Semantic Cache and save results"""
    effective_threshold = validate_threshold(threshold)
    questions = load_questions(questions_file)

    now_utc = datetime.now(timezone.utc)
    run_ts = now_utc.strftime("%Y%m%d_%H%M%S")
    threshold_label = f"{effective_threshold:.2f}"
    target_collection = (
        collection_name
        if collection_name is not None
        else f"{EXPERIMENT_COLLECTION_PREFIX}_{threshold_label}_{run_ts}"
    )

    gemini_client = None
    qdrant_client = None
    rows: list[dict[str, Any]] = []
    hits = 0
    misses = 0
    embedding_calls = 0
    llm_calls = 0
    successful_requests = 0
    failed_requests = 0

    total_start = time.perf_counter()
    try:
        gemini_client = get_gemini_client()
        qdrant_client = get_qdrant_client(
            path=qdrant_path,
            collection_name=target_collection,
        )

        for item in questions:
            q_id = item["id"]
            q_text = item["question"]
            q_start = time.perf_counter()

            try:
                result = get_answer(
                    question=q_text,
                    threshold=effective_threshold,
                    client=qdrant_client,
                    collection_name=target_collection,
                    gemini_client=gemini_client,
                    question_id=q_id,
                )
                elapsed = time.perf_counter() - q_start
                successful_requests += 1

                emb_called = bool(result.get("embedding_called", True))
                llm_called = bool(result["llm_called"])
                if emb_called:
                    embedding_calls += 1
                if llm_called:
                    llm_calls += 1

                status = result["cache_status"]
                if status == "HIT":
                    hits += 1
                elif status == "MISS":
                    misses += 1

                rows.append(
                    {
                        "question_id": q_id,
                        "question": q_text,
                        "mode": "semantic_cache",
                        "threshold": effective_threshold,
                        "cache_status": status,
                        "similarity_score": result["similarity_score"],
                        "matched_question_id": result.get("matched_question_id"),
                        "best_candidate_id": result.get("best_candidate_id"),
                        "matched_question": result.get("matched_question"),
                        "response_time_seconds": elapsed,
                        "embedding_called": emb_called,
                        "llm_called": llm_called,
                        "response": result["answer"],
                        "error": None,
                    }
                )
            except Exception as exc:
                elapsed = time.perf_counter() - q_start
                failed_requests += 1
                err_msg = str(exc)
                llm_attempted = "Gemini LLM API error" in err_msg or (
                    "Unexpected error while generating answer" in err_msg
                )
                emb_attempted = True
                embedding_calls += 1
                if llm_attempted:
                    llm_calls += 1

                rows.append(
                    {
                        "question_id": q_id,
                        "question": q_text,
                        "mode": "semantic_cache",
                        "threshold": effective_threshold,
                        "cache_status": "N/A",
                        "similarity_score": None,
                        "matched_question_id": None,
                        "best_candidate_id": None,
                        "matched_question": None,
                        "response_time_seconds": elapsed,
                        "embedding_called": emb_attempted,
                        "llm_called": llm_attempted,
                        "response": None,
                        "error": err_msg,
                    }
                )
    finally:
        total_time = time.perf_counter() - total_start
        if qdrant_client is not None:
            qdrant_client.close()
        _close_gemini_client(gemini_client)

        avg_time = (
            sum(r["response_time_seconds"] for r in rows) / len(rows) if rows else 0.0
        )
        hit_rate = hits / successful_requests if successful_requests > 0 else 0.0
        miss_rate = misses / successful_requests if successful_requests > 0 else 0.0

        summary: dict[str, Any] = {
            "mode": "semantic_cache",
            "timestamp": now_utc.isoformat(),
            "input_file": str(questions_file),
            "collection_name": target_collection,
            "similarity_threshold": effective_threshold,
            "embedding_model": EMBEDDING_MODEL,
            "llm_model": LLM_MODEL,
            "total_questions": len(questions),
            "successful_requests": successful_requests,
            "failed_requests": failed_requests,
            "cache_hits": hits,
            "cache_misses": misses,
            "cache_hit_rate": hit_rate,
            "cache_miss_rate": miss_rate,
            "embedding_api_calls": embedding_calls,
            "llm_api_calls": llm_calls,
            "total_execution_time_seconds": total_time,
            "average_response_time_seconds": avg_time,
        }
        csv_path, json_path = _save_results(
            rows=rows,
            summary=summary,
            results_dir=results_dir,
            tag=threshold_label,
        )

    return {
        "summary": summary,
        "rows": rows,
        "csv_path": str(csv_path),
        "json_path": str(json_path),
    }


def run_no_cache_experiment(
    questions_file: str | Path,
    results_dir: str | Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Run all questions sequentially directly against the LLM without embeddings or Qdrant"""
    questions = load_questions(questions_file)

    now_utc = datetime.now(timezone.utc)

    gemini_client = None
    rows: list[dict[str, Any]] = []
    llm_calls = 0
    successful_requests = 0
    failed_requests = 0

    total_start = time.perf_counter()
    try:
        gemini_client = get_gemini_client()

        for item in questions:
            q_id = item["id"]
            q_text = item["question"]
            q_start = time.perf_counter()

            try:
                llm_calls += 1
                answer = generate_answer(q_text, client=gemini_client)
                elapsed = time.perf_counter() - q_start
                successful_requests += 1

                rows.append(
                    {
                        "question_id": q_id,
                        "question": q_text,
                        "mode": "no_cache",
                        "threshold": None,
                        "cache_status": "N/A",
                        "similarity_score": None,
                        "matched_question_id": None,
                        "best_candidate_id": None,
                        "matched_question": None,
                        "response_time_seconds": elapsed,
                        "embedding_called": False,
                        "llm_called": True,
                        "response": answer,
                        "error": None,
                    }
                )
            except Exception as exc:
                elapsed = time.perf_counter() - q_start
                failed_requests += 1
                rows.append(
                    {
                        "question_id": q_id,
                        "question": q_text,
                        "mode": "no_cache",
                        "threshold": None,
                        "cache_status": "N/A",
                        "similarity_score": None,
                        "matched_question_id": None,
                        "best_candidate_id": None,
                        "matched_question": None,
                        "response_time_seconds": elapsed,
                        "embedding_called": False,
                        "llm_called": True,
                        "response": None,
                        "error": str(exc),
                    }
                )
    finally:
        total_time = time.perf_counter() - total_start
        _close_gemini_client(gemini_client)

        avg_time = (
            sum(r["response_time_seconds"] for r in rows) / len(rows) if rows else 0.0
        )

        summary: dict[str, Any] = {
            "mode": "no_cache",
            "timestamp": now_utc.isoformat(),
            "input_file": str(questions_file),
            "similarity_threshold": None,
            "embedding_model": None,
            "llm_model": LLM_MODEL,
            "total_questions": len(questions),
            "successful_requests": successful_requests,
            "failed_requests": failed_requests,
            "embedding_api_calls": 0,
            "llm_api_calls": llm_calls,
            "total_execution_time_seconds": total_time,
            "average_response_time_seconds": avg_time,
        }
        csv_path, json_path = _save_results(
            rows=rows,
            summary=summary,
            results_dir=results_dir,
            tag="no_cache",
        )

    return {
        "summary": summary,
        "rows": rows,
        "csv_path": str(csv_path),
        "json_path": str(json_path),
    }
