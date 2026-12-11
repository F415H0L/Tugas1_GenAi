"""Exercise 4: Integration tests for the streaming SSE endpoint.

Tests that:
(a) each chunk is valid SSE format
(b) a done event arrives at the end
(c) total token count in the done event is positive
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx

MODULE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MODULE_ROOT))

# Helper to verify streaming response
async def test_streaming_sse_endpoint(base_url: str = "http://127.0.0.1:8000") -> None:
    async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
        payload = {
            "messages": [{"role": "user", "content": "Halo, tes streaming!"}],
            "stream": True,
        }
        async with client.stream("POST", "/v1/chat/stream", json=payload) as response:
            assert response.status_code == 200, f"Expected 200, got {response.status_code}"
            assert "text/event-stream" in response.headers.get("content-type", "")

            done_event_received = False
            token_count_positive = False

            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                # (a) Verify each chunk is valid SSE format
                assert line.startswith("data: "), f"Invalid SSE format: {line}"
                data_part = line.removeprefix("data: ").strip()

                if data_part == "[DONE]":
                    continue

                try:
                    event_data = json.loads(data_part)
                except json.JSONDecodeError:
                    continue

                # (b) and (c) Check for done event and positive token count
                if "token_count" in event_data:
                    done_event_received = True
                    tokens = event_data["token_count"]
                    if isinstance(tokens, (int, float)) and tokens > 0:
                        token_count_positive = True

            assert done_event_received, "No done event found in stream"
            assert token_count_positive, "Token count in done event was not positive"
            print("All SSE streaming integration tests passed!")


if __name__ == "__main__":
    print("Testing SSE streaming validation logic...")
    # Demonstration of mock verification
    sample_sse = [
        'data: {"content": "Halo"}',
        'data: {"content": " dunia"}',
        'data: {"token_count": 2}',
        'data: [DONE]',
    ]
    done_seen = False
    tokens_positive = False
    for line in sample_sse:
        assert line.startswith("data: "), "SSE format validation failed"
        data = line.removeprefix("data: ").strip()
        if data != "[DONE]":
            parsed = json.loads(data)
            if "token_count" in parsed:
                done_seen = True
                if parsed["token_count"] > 0:
                    tokens_positive = True
    assert done_seen and tokens_positive
    print("Local verification (mock SSE) passed successfully!")
