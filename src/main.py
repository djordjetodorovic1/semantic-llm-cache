"""CLI entry point for querying the Semantic Cache and running experiments"""

import argparse
from src.config import DEFAULT_SIMILARITY_THRESHOLD
from src.experiment_runner import (
    run_no_cache_experiment,
    run_semantic_cache_experiment,
)
from src.semantic_cache import get_answer, get_cache_stats


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for single-question, -test, and --no-cache modes"""
    parser = argparse.ArgumentParser(
        description="Query the Semantic Cache or run batch experiments from JSON."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "-test",
        "--test",
        dest="test_file",
        metavar="JSON_FILE",
        help="Run Semantic Cache experiment mode using questions from JSON_FILE.",
    )
    mode_group.add_argument(
        "--no-cache",
        dest="no_cache_file",
        metavar="JSON_FILE",
        help="Run baseline mode (direct LLM calls, no embeddings/Qdrant) using JSON_FILE.",
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="Question to ask in single-question mode. If omitted, prompts interactively.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_SIMILARITY_THRESHOLD,
        help=f"Cosine similarity threshold in [0.0, 1.0] (default: {DEFAULT_SIMILARITY_THRESHOLD}).",
    )
    return parser.parse_args()


def main() -> None:
    """Dispatch CLI execution to test mode, no-cache mode, or single-question mode"""
    args = parse_args()

    if args.test_file:
        outcome = run_semantic_cache_experiment(
            questions_file=args.test_file,
            threshold=args.threshold,
        )
        summary = outcome["summary"]
        print("\n=== Semantic Cache Experiment Complete ===")
        print(f"Collection: {summary['collection_name']}")
        print(f"Threshold: {summary['similarity_threshold']:.2f}")
        print(
            f"Processed: {summary['total_questions']} "
            f"(Success: {summary['successful_requests']}, Failed: {summary['failed_requests']})"
        )
        print(
            f"Hits: {summary['cache_hits']} ({summary['cache_hit_rate']:.2%}), "
            f"Misses: {summary['cache_misses']} ({summary['cache_miss_rate']:.2%})"
        )
        print(
            f"API Calls -> Embeddings: {summary['embedding_api_calls']}, "
            f"LLM: {summary['llm_api_calls']}"
        )
        print(
            f"Total Time: {summary['total_execution_time_seconds']:.4f}s, "
            f"Avg Time: {summary['average_response_time_seconds']:.4f}s"
        )
        print(f"CSV Saved: {outcome['csv_path']}")
        print(f"Summary Saved: {outcome['json_path']}")
        return

    if args.no_cache_file:
        outcome = run_no_cache_experiment(questions_file=args.no_cache_file)
        summary = outcome["summary"]
        print("\n=== No-Cache Baseline Complete ===")
        print(
            f"Processed: {summary['total_questions']} "
            f"(Success: {summary['successful_requests']}, Failed: {summary['failed_requests']})"
        )
        print(
            f"API Calls -> Embeddings: {summary['embedding_api_calls']}, "
            f"LLM: {summary['llm_api_calls']}"
        )
        print(
            f"Total Time: {summary['total_execution_time_seconds']:.4f}s, "
            f"Avg Time: {summary['average_response_time_seconds']:.4f}s"
        )
        print(f"CSV Saved: {outcome['csv_path']}")
        print(f"Summary Saved: {outcome['json_path']}")
        return

    question = " ".join(args.question).strip()
    if not question:
        question = input("Enter your question: ").strip()

    result = get_answer(question=question, threshold=args.threshold)
    stats = get_cache_stats()

    print(f"\nCache Status: CACHE {result['cache_status']}")
    print(f"Threshold: {result['threshold']:.2f}")
    if result["similarity_score"] is not None:
        print(f"Similarity Score: {result['similarity_score']:.4f}")
    if result["matched_question"] is not None:
        print(f"Matched Question: {result['matched_question']}")
    print(f"LLM Called: {result['llm_called']}")
    print(f"\nAnswer:\n{result['answer']}")
    print(
        f"\nCache Statistics -> Hits: {stats['hits']}, "
        f"Misses: {stats['misses']}"
    )


if __name__ == "__main__":
    main()
