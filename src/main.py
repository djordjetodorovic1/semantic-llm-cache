"""Demonstration script for the initial Semantic Cache infrastructure"""

import sys
from src.embeddings import generate_embedding
from src.llm import generate_answer
from src.qdrant_store import ensure_collection, get_qdrant_client, insert_entry, search_similar


def get_question_from_user() -> str:
    """Read a question from CLI arguments or interactive prompt."""
    if len(sys.argv) > 1:
        return " ".join(sys.argv[1:]).strip()

    question = input("Enter your question: ").strip()
    if not question:
        raise ValueError("Question cannot be empty.")
    return question


def main() -> None:
    """Run an end-to-end demonstration: embed, answer, store, and query Qdrant"""
    question = get_question_from_user()
    print(f"\nQuestion: {question}")

    print("Generating embedding...")
    embedding = generate_embedding(question)
    print(f"Embedding generated (dimension: {len(embedding)}).")

    print("Generating answer from Gemini LLM...")
    answer = generate_answer(question)
    print(f"Answer: {answer}")

    client = get_qdrant_client()
    try:
        ensure_collection(client)

        print("Performing similarity search with the same embedding...")
        results = search_similar(client=client, query_embedding=embedding, limit=1)

        point_id = insert_entry(
                    client=client,
                    question=question,
                    answer=answer,
                    embedding=embedding,
                )
        print(f"\nStored entry in Qdrant with ID: {point_id}")
        
        if not results:
            print("No matching entries found in Qdrant.")
            return

        top_match = results[0]
        payload = top_match.payload or {}
        print("\n--- Retrieved Match ---")
        print(f"Score: {top_match.score:.4f}")
        print(f"Question: {payload.get('question')}")
        print(f"Answer: {payload.get('answer')}")
        print(f"Created at: {payload.get('created_at')}")
        print(f"Expires at: {payload.get('expires_at')}")

        
    finally:
        client.close()


if __name__ == "__main__":
    main()
