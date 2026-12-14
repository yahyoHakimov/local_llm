"""Settings from .env. Imported first, so LangSmith finds its own in the environment."""

import os
import sys

from dotenv import load_dotenv

load_dotenv()


def setting(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value or "SPARK_IP" in value:
        sys.exit(f"{name} is not set: fill it in .env")
    return value


LLM_BASE_URL = setting("LLM_BASE_URL")
LLM_MODEL = setting("LLM_MODEL")
LLM_API_KEY = os.getenv("LLM_API_KEY") or "local"
STT_BASE_URL = setting("STT_BASE_URL").rstrip("/")
# The speech server was started with the chat model's key.
STT_API_KEY = os.getenv("STT_API_KEY") or LLM_API_KEY
