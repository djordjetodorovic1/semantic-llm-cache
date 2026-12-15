"""Centralized configuration"""

import os
from functools import lru_cache
from dotenv import load_dotenv
from google import genai

load_dotenv()

EMBEDDING_MODEL: str = "gemini-embedding-2"
LLM_MODEL: str = "gemini-3.5-flash-lite"
# LLM_MODEL: str = "gemini-3.8-flash"
EMBEDDING_DIMENSION: int = 3072
QDRANT_PATH: str = "./qdrant_data"
QDRANT_COLLECTION_NAME: str = "semantic_cache"
EXPERIMENT_COLLECTION_PREFIX: str = "semantic_cache_experiment"
RESULTS_DIR: str = "results"
DEFAULT_SIMILARITY_THRESHOLD: float = 0.90
SUPPORTED_SIMILARITY_THRESHOLDS: tuple[float, ...] = (0.80, 0.90, 0.95)
DEFAULT_TTL_SECONDS: int = 86400  # 24 hours in seconds


def get_gemini_api_key() -> str:
    """Return the Gemini API key from environment variables or raise a error"""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing or empty. "
            "Please set GEMINI_API_KEY in your .env file before running."
        )
    return api_key


@lru_cache(maxsize=1)
def get_gemini_client() -> genai.Client:
    """Create and return a cached Google Gemini API client."""
    api_key = get_gemini_api_key()
    return genai.Client(api_key=api_key)
