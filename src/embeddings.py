"""Embedding generation module using the Google Gemini API"""

from google import genai
from google.genai import errors
from src.config import EMBEDDING_MODEL, get_gemini_client


def generate_embedding(text: str, client: genai.Client | None = None) -> list[float]:
    """Generate an embedding vector for the given non-empty text string."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text for embedding generation must be a non-empty string.")

    active_client = client if client is not None else get_gemini_client()

    try:
        response = active_client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text,
        )
    except errors.APIError as exc:
        raise RuntimeError(f"Gemini Embedding API error: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"Unexpected error while generating embedding: {exc}") from exc

    if not response.embeddings or not response.embeddings[0].values:
        raise RuntimeError("Gemini Embedding API returned an empty embedding response.")

    return [float(value) for value in response.embeddings[0].values]
