"""Print the first entries stored in the semantic cache"""

from datetime import datetime, timezone
from src.config import QDRANT_COLLECTION_NAME
from src.qdrant_store import get_qdrant_client

COLLECTION_NAME = QDRANT_COLLECTION_NAME

def format_ts(ts: float | None) -> str | None:
    """Convert a Unix timestamp to a readable UTC ISO string"""
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


def main() -> None:
    client = get_qdrant_client()
    try:
        total = client.count(collection_name=COLLECTION_NAME).count
        print(f"Total entries: {total}\n")

        records, _ = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=10,
            with_payload=True,
        )
        for record in records:
            payload = record.payload or {}
            print("ID:      ", record.id)
            print("Question:", payload.get("question"))
            print("QuestionID:  ", payload.get("question_id"))
            # print("Answer:  ", payload.get("answer"))
            print("Created: ", format_ts(payload.get("created_at")))
            print("Expires: ", format_ts(payload.get("expires_at")))
            print("-" * 50)
    finally:
        client.close()


if __name__ == "__main__":
    main()