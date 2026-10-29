"""Filter texts that fit within a model's token budget."""

from dataclasses import dataclass

from transformers import AutoTokenizer


@dataclass(frozen=True)
class TextWithTokenCount:
    text: str
    token_count: int


class TokenBudgetChecker:
    def __init__(self, model_name: str, token_limit: int) -> None:
        if not model_name.strip():
            raise ValueError("model_name must not be empty.")
        if token_limit < 0:
            raise ValueError("token_limit must be non-negative.")

        self.model_name = model_name
        self.token_limit = token_limit
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def filter_texts(self, texts: list[str]) -> list[TextWithTokenCount]:
        """Return texts whose token count is at most the configured limit."""
        results = []
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("Every item in texts must be a string.")

            token_count = len(self.tokenizer.encode(text, add_special_tokens=True))
            if token_count <= self.token_limit:
                results.append(
                    TextWithTokenCount(text=text, token_count=token_count)
                )
        return results


if __name__ == "__main__":
    texts = [
        "What is retrieval-augmented generation?",
        "Explain how vector databases support semantic search.",
        "This is a deliberately long example that can be excluded when "
        "the configured token budget is small.",
    ]
    checker = TokenBudgetChecker(model_name="gpt2", token_limit=12)

    for item in checker.filter_texts(texts):
        print(f"{item.token_count:>2} tokens | {item.text}")