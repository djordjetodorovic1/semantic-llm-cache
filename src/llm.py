"""LLM response generation module using the Google Gemini API"""

from google.genai import errors
from src.config import LLM_MODEL, get_gemini_client


def generate_answer(question: str) -> str:
    """Generate a text answer for the given non-empty question using Gemini LLM"""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    client = get_gemini_client()

    try:
        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=question,
        )
    except errors.APIError as exc:
        raise RuntimeError(f"Gemini LLM API error: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"Unexpected error while generating answer: {exc}") from exc

    text = getattr(response, "text", None)
    if not text or not text.strip():
        raise RuntimeError("Gemini LLM API returned an empty response.")

    return text.strip()
