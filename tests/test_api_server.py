"""HTTP API server tests, including body size and dimension limit enforcement.

Author: Michael L. McKnight (ML), ML Innovations Research Lab
Contributor: Korg (AI assistant, Grok Bot)
License: MIT
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import HTTPServer

import numpy as np
import pytest

from vecmatrix.api_server import APIHandler


class LimitedTestHandler(APIHandler):
    MAX_BODY_BYTES = 1024
    MAX_DIM = 8

    def log_message(self, format, *args):
        pass


@pytest.fixture(scope="module")
def api_url():
    server = HTTPServer(("127.0.0.1", 0), LimitedTestHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}"
    server.shutdown()
    server.server_close()


def _post_json(url: str, payload: dict) -> tuple[int, dict]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_health_and_limits(api_url):
    with urllib.request.urlopen(f"{api_url}/health") as resp:
        data = json.loads(resp.read().decode("utf-8"))
    assert data["status"] == "healthy"
    assert data["version"] == "2.2.0"
    assert data["limits"]["max_body_bytes"] == 1024
    assert data["limits"]["max_dim"] == 8


def test_vector_dot_and_matrix_lu_over_http(api_url):
    status, res = _post_json(f"{api_url}/vector/dot", {"args": [[1, 2, 3], [4, 5, 6]]})
    assert status == 200
    assert res["result"] == 32.0

    a = [[0, 1], [2, 3]]
    status, res = _post_json(f"{api_url}/matrix/lu", {"args": [a]})
    assert status == 200
    parts = res["result"]
    assert len(parts) == 3
    p = np.array(parts[0]["data"])
    l = np.array(parts[1]["data"])
    u = np.array(parts[2]["data"])
    np.testing.assert_array_almost_equal(p @ l @ u, np.array(a))


def test_oversized_body_returns_413(api_url):
    huge_payload = {"args": [[1] * 400]}  # > 1024 bytes JSON
    status, res = _post_json(f"{api_url}/vector/norm", huge_payload)
    assert status == 413
    assert "exceeds limit" in res["error"]


def test_oversized_matrix_and_factory_dimensions_return_400(api_url):
    # Matrix with 9 rows > MAX_DIM (8)
    mat9 = [[1] for _ in range(9)]
    status, res = _post_json(f"{api_url}/matrix/transpose", {"args": [mat9]})
    assert status == 400
    assert "exceed" in res["error"]

    # Factory identity(9) > MAX_DIM (8)
    status, res = _post_json(f"{api_url}/matrix/identity", {"args": [9]})
    assert status == 400
    assert "exceeds maximum allowed dimension" in res["error"]
