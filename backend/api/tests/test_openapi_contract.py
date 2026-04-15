from fastapi.testclient import TestClient

from backend.api.app.main import app

client = TestClient(app)


def test_openapi_contains_core_contracts():
    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    data = resp.json()
    paths = data.get("paths", {})
    assert "/chat/triage" in paths
    assert "/mcp/tools" in paths
    assert "/mcp/resources" in paths
