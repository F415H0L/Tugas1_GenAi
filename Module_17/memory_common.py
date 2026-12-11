from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable


@dataclass(frozen=True)
class MemoryMessage:
    role: str
    content: str
    created_at: str

    @classmethod
    def create(cls, role: str, content: str) -> "MemoryMessage":
        return cls(
            role=role,
            content=content,
            created_at=datetime.now(timezone.utc).isoformat(),
        )


def get_sumopod_client() -> tuple[Any, str]:
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies with: pip install python-dotenv"
        ) from exc

    load_dotenv()
    api_key = os.getenv("SUMOPOD_API_KEY")
    if not api_key:
        raise RuntimeError("Set SUMOPOD_API_KEY in the environment or .env file.")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install dependencies with: pip install openai") from exc

    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1"),
    )
    model = os.getenv("SUMOPOD_LLM_MODEL", "deepseek-v4-flash")
    return client, model


def get_sumopod_embedder() -> Callable[[str], list[float]]:
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies with: pip install python-dotenv"
        ) from exc

    load_dotenv()
    api_key = os.getenv("SUMOPOD_API_KEY")
    if not api_key:
        raise RuntimeError("Set SUMOPOD_API_KEY in the environment or .env file.")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install dependencies with: pip install openai") from exc

    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1"),
    )
    model = os.getenv("SUMOPOD_EMBED_MODEL", "text-embedding-3-small")

    def embed(text: str) -> list[float]:
        response = client.embeddings.create(model=model, input=[text])
        if not response.data or not response.data[0].embedding:
            raise RuntimeError("The embedding service returned an empty vector.")
        return list(response.data[0].embedding)

    return embed


def parse_json_object(content: Any) -> dict[str, Any]:
    if isinstance(content, list):
        content = "".join(
            item.get("text", "")
            if isinstance(item, dict)
            else getattr(item, "text", "")
            for item in content
        )
    if not isinstance(content, str) or not content.strip():
        raise ValueError("The model returned an empty response.")
    try:
        value = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError("The model returned invalid JSON.") from exc
    if not isinstance(value, dict):
        raise ValueError("The model response must be a JSON object.")
    return value
