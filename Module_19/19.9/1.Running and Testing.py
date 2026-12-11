"""Module 19.9 run and smoke-test examples.

From the Tugas1_GenAi directory:

Development:
    python -m uvicorn app:app --app-dir .\\Module_19\\19.1 --reload --port 8000

Production with Uvicorn workers:
    python -m uvicorn app:app --app-dir .\\Module_19\\19.1 --host 0.0.0.0 --port 8000 --workers 4

Run these examples:
    python .\\Module_19\\19.9\\1.Running and Testing.py

Gunicorn is intended for Linux/macOS or WSL, not native Windows:
    gunicorn app:app --chdir ./Module_19/19.1 -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT / "19.1"))

from app import create_app  # noqa: E402


class Module19SmokeTests(unittest.TestCase):
    def test_health(self) -> None:
        with TestClient(create_app(lambda: None)) as client:
            response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertIn(response.json()["status"], ("ok", "degraded"))
        self.assertIn("checks", response.json())

    def test_chat_requires_auth_when_configured(self) -> None:
        with patch.dict(
            os.environ,
            {"MODULE19_API_KEY": "dev-key-123"},
            clear=True,
        ):
            with TestClient(create_app(lambda: None)) as client:
                response = client.post(
                    "/v1/chat",
                    json={"messages": [{"role": "user", "content": "hi"}]},
                )
        self.assertEqual(response.status_code, 401)

    def test_chat_rejects_invalid_model(self) -> None:
        with patch.dict(
            os.environ,
            {"MODULE19_API_KEY": "dev-key-123"},
            clear=True,
        ):
            with TestClient(create_app(lambda: None)) as client:
                response = client.post(
                    "/v1/chat",
                    headers={"X-API-Key": "dev-key-123"},
                    json={
                        "messages": [{"role": "user", "content": "hi"}],
                        "model": "gpt-9000",
                    },
                )
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()