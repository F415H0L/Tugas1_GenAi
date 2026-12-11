from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from memory_common import get_sumopod_client, parse_json_object


class EntityMemory:
    """Extract and retain concise, user-provided facts about named entities."""

    def __init__(self, client: Any | None = None, model: str | None = None) -> None:
        self.client = client
        self.model = model
        self.entities: dict[str, dict[str, str]] = {}

    def extract(self, text: str) -> dict[str, dict[str, str]]:
        if not text.strip():
            raise ValueError("text must not be empty.")
        client, model = self._client_and_model()
        messages = [
            {
                "role": "system",
                "content": (
                    "Extract explicit facts from the user's text. Return only a JSON "
                    'object like {"entities":{"Person":{"preference":"..."} }}. '
                    "Use short entity names and attribute/value strings. Return "
                    '{"entities": {}} when there are no facts. Do not infer.'
                ),
            },
            {"role": "user", "content": text},
        ]
        payload = None
        last_error: ValueError | RuntimeError | None = None
        finish_reason = "unknown"
        for attempt in range(2):
            response = client.chat.completions.create(
                model=model,
                max_tokens=512 * (attempt + 1),
                temperature=0,
                response_format={"type": "json_object"},
                messages=messages,
            )
            if not response.choices:
                last_error = RuntimeError("The entity extractor returned no choices.")
                continue
            choice = response.choices[0]
            message = choice.message
            refusal = getattr(message, "refusal", None)
            if refusal:
                raise RuntimeError(f"The entity extractor refused the request: {refusal}")
            finish_reason = getattr(choice, "finish_reason", "unknown")
            try:
                payload = parse_json_object(message.content)
                break
            except ValueError as exc:
                last_error = exc

        if payload is None:
            raise ValueError(
                "The entity extractor returned no valid JSON after 2 attempts "
                f"(finish_reason={finish_reason!r})."
            ) from last_error

        raw_entities = payload.get("entities")
        if not isinstance(raw_entities, dict):
            raise ValueError("The extractor response must contain an entities object.")

        extracted: dict[str, dict[str, str]] = {}
        for entity, attributes in raw_entities.items():
            if not isinstance(entity, str) or not entity.strip():
                continue
            if not isinstance(attributes, dict):
                raise ValueError(f"Attributes for {entity!r} must be an object.")
            facts = {
                key.strip(): value.strip()
                for key, value in attributes.items()
                if isinstance(key, str)
                and key.strip()
                and isinstance(value, str)
                and value.strip()
            }
            if facts:
                extracted[entity.strip()] = facts
        self._merge(extracted)
        return extracted

    def _client_and_model(self) -> tuple[Any, str]:
        if self.client is None:
            self.client, configured_model = get_sumopod_client()
            self.model = self.model or configured_model
        model = self.model or "deepseek-v4-flash"
        return self.client, model

    def _merge(self, extracted: dict[str, dict[str, str]]) -> None:
        for entity, facts in extracted.items():
            self.entities.setdefault(entity, {}).update(facts)

    def get_context(self) -> str:
        return "\n".join(
            f"- {entity}: "
            + "; ".join(f"{key} = {value}" for key, value in facts.items())
            for entity, facts in sorted(self.entities.items())
        )

    def clear(self) -> None:
        self.entities.clear()


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract facts into entity memory.")
    parser.add_argument(
        "text",
        nargs="?",
        help="Text to extract facts from; prompted interactively when omitted.",
    )
    args = parser.parse_args()
    text = args.text or input("Enter a message: ").strip()
    if not text:
        parser.error("text must not be empty.")
    memory = EntityMemory()
    try:
        memory.extract(text)
    except (RuntimeError, ValueError) as exc:
        parser.exit(1, f"Entity extraction failed: {exc}\n")
    print(memory.get_context() or "No explicit entity facts found.")


if __name__ == "__main__":
    main()
