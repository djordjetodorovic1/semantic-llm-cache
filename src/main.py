"""CLI entry point for querying the Semantic Cache"""

import argparse
from src.config import DEFAULT_SIMILARITY_THRESHOLD
from src.semantic_cache import get_answer, get_cache_stats


def parse_args() -> argparse.Namespace:
    """Parse optional CLI question and similarity threshold arguments"""
    parser = argparse.ArgumentParser(
        description="Query the Semantic Cache for LLM answers."
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="Question to ask. If omitted, you will be prompted interactively.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_SIMILARITY_THRESHOLD,
        help=f"Cosine similarity threshold in [0.0, 1.0] (default: {DEFAULT_SIMILARITY_THRESHOLD}).",
    )
    return parser.parse_args()


def main() -> None:
    """Run a Semantic Cache query and display status, match info, answer, and stats"""
    args = parse_args()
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
