from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any

MODULE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MODULE_ROOT))


def _load_entity_memory() -> Any:
    path = MODULE_ROOT / "17.3" / "1.Entity Memory.py"
    spec = importlib.util.spec_from_file_location("module_17_entity", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.EntityMemory


EntityMemory = _load_entity_memory()


class EntityExtractionChat:
    """Update entity facts from each user message before generating a reply."""

    def __init__(self, client: Any | None = None, model: str | None = None) -> None:
        self.memory = EntityMemory(client=client, model=model)
        self.client = client
        self.model = model
        self.messages: list[dict[str, str]] = []

    def respond(self, user_message: str) -> str:
        if not user_message.strip():
            raise ValueError("user_message must not be empty.")
        self.memory.extract(user_message)
        self.messages.append({"role": "user", "content": user_message})
        client, model = self._client_and_model()
        response = client.chat.completions.create(
            model=model,
            max_tokens=512,
            temperature=0.2,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer helpfully. Use the stored user facts when relevant, "
                        "but do not claim facts that are not in the conversation.\n\n"
                        f"Known facts:\n{self.memory.get_context() or '(none)'}"
                    ),
                },
                *self.messages[-12:],
            ],
        )
        if not response.choices or not response.choices[0].message.content:
            raise RuntimeError("The chat model returned an empty answer.")
        answer = response.choices[0].message.content
        self.messages.append({"role": "assistant", "content": answer})
        return answer

    def _client_and_model(self) -> tuple[Any, str]:
        if self.client is None:
            from memory_common import get_sumopod_client

            self.client, configured_model = get_sumopod_client()
            self.model = self.model or configured_model
        return self.client, self.model or "deepseek-v4-flash"


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with automatically updated facts.")
    parser.add_argument("--model")
    args = parser.parse_args()
    chat = EntityExtractionChat(model=args.model)
    print("Type 'exit' to stop.")
    while True:
        message = input("You: ").strip()
        if message.lower() in {"exit", "quit"}:
            break
        try:
            print(f"Assistant: {chat.respond(message)}")
        except (RuntimeError, ValueError) as exc:
            print(f"Error: {exc}")


if __name__ == "__main__":
    main()
