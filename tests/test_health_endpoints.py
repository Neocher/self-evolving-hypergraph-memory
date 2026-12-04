"""/api/health 与 /api/version 端点测试 (红基线: 端点尚不存在)"""
from fastapi.testclient import TestClient
from api.app import create_app
from shm._version import __version__


def _client():
    return TestClient(create_app())


def test_health_endpoint():
    r = _client().get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "graph_connected" in data
    assert "faiss_loaded" in data


def test_version_endpoint():
    r = _client().get("/api/version")
    assert r.status_code == 200
    data = r.json()
    assert data["version"] == __version__
    assert "version_name" in data


def test_health_no_auth():
    # 只读探活端点不应要求身份
    r = _client().get("/api/health")
    assert r.status_code == 200


def test_body_size_limit_malformed_content_length():
    # 非整数 / 负数 Content-Length → 400，不因 int() ValueError 抛 500
    r = _client().get("/api/health", headers={"content-length": "abc"})
    assert r.status_code == 400
    assert r.json()["error"] == "bad_request"

    r = _client().get("/api/health", headers={"content-length": "-5"})
    assert r.status_code == 400
    assert r.json()["error"] == "bad_request"


def test_body_size_limit_oversized():
    # 超过 SHM_MAX_BODY（默认 8MB）→ 413
    r = _client().get("/api/health", headers={"content-length": str(9 * 1024 * 1024)})
    assert r.status_code == 413
    assert r.json()["error"] == "request_too_large"
