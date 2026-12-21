"""Stand-in for Ollama's /api/chat so scoring tests run without a model."""
import contextlib
import json
import sys
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List
from unittest.mock import patch

import httpx

import app.services.evaluation_service  # noqa: F401


def findings(*points: Dict[str, str], **overrides: Any) -> str:
    """Model output for the given per-point results (numbered from 1)."""
    data = {
        "response_type": "answers_question",
        "points": [{"point_id": i, **p} for i, p in enumerate(points, start=1)],
        "errors": [],
        "reasoning": "adequate",
        "strengths": [],
        "weaknesses": [],
        "suggestions": [],
        "model_answer": "",
    }
    data.update(overrides)
    return json.dumps(data, ensure_ascii=False)


@contextlib.contextmanager
def stub_llm(*replies: Any) -> Iterator[List[Dict[str, Any]]]:
    """
    Answer successive chat calls with `replies` (the last one repeats); an exception is raised.
    Yields the list of request payloads.
    """
    requests: List[Dict[str, Any]] = []

    class FakeClient:
        def __init__(self, *_args, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def post(self, url: str, json: Dict[str, Any]) -> httpx.Response:
            requests.append(json)
            reply = replies[min(len(requests), len(replies)) - 1]
            if isinstance(reply, Exception):
                raise reply
            return httpx.Response(
                200, json={"message": {"content": reply}}, request=httpx.Request("POST", url)
            )

    module = sys.modules["app.services.evaluation_service"]
    fake_httpx = SimpleNamespace(Client=FakeClient, HTTPError=httpx.HTTPError)
    with patch.object(module, "httpx", fake_httpx):
        yield requests
