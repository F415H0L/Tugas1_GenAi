import time
from unittest.mock import Mock, call, patch

import anthropic
import httpx
import openai
from anthropic import Anthropic


MODEL = "qwen/qwen3.8-max:free"
RATE_LIMIT_ERRORS = (anthropic.RateLimitError, openai.RateLimitError)


def retry_on_rate_limit(
    client,
    messages: list[dict[str, str]],
    max_retries: int = 5,
):
    """Retry Anthropic or OpenAI chat requests after rate-limit errors."""
    if max_retries < 0:
        raise ValueError("max_retries cannot be negative.")

    for attempt in range(max_retries + 1):
        try:
            if hasattr(client, "messages"):
                return client.messages.create(
                    model=MODEL,
                    max_tokens=1024,
                    messages=messages,
                )
            if hasattr(client, "chat"):
                return client.chat.completions.create(
                    model=MODEL,
                    max_tokens=1024,
                    messages=messages,
                )
            raise TypeError("client must be an Anthropic or OpenAI client.")
        except RATE_LIMIT_ERRORS:
            if attempt == max_retries:
                raise
            time.sleep(2**attempt)


def _mock_rate_limit_error(error_type):
    request = httpx.Request("POST", "https://mock.example/v1/messages")
    response = httpx.Response(429, request=request)
    return error_type(
        "Mocked rate limit",
        response=response,
        body={"error": "rate_limit"},
    )


def test_retry_on_rate_limit() -> None:
    messages = [{"role": "user", "content": "Test retry behavior."}]
    cases = [
        (Mock(spec=Anthropic), anthropic.RateLimitError, "messages"),
        (Mock(spec=openai.OpenAI), openai.RateLimitError, "chat"),
    ]

    with patch("time.sleep") as mocked_sleep:
        for client, error_type, provider in cases:
            if provider == "messages":
                request = client.messages.create
            else:
                request = client.chat.completions.create

            expected = {"text": f"Mock response from {provider}"}
            request.side_effect = [
                _mock_rate_limit_error(error_type),
                _mock_rate_limit_error(error_type),
                expected,
            ]

            result = retry_on_rate_limit(client, messages, max_retries=2)

            assert result is expected
            assert request.call_count == 3
            backoffs = [entry.args[0] for entry in mocked_sleep.call_args_list[-2:]]
            print(
                f"{provider.capitalize()}: hit rate limit twice; "
                f"retried after {backoffs} seconds and succeeded "
                f"on attempt {request.call_count}."
            )
            print(f"  Response: {result['text']}")

        assert mocked_sleep.call_args_list == [
            call(1),
            call(2),
            call(1),
            call(2),
        ]


if __name__ == "__main__":
    test_retry_on_rate_limit()
    print("Assertions passed for both mocked providers.")