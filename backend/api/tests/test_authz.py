from fastapi.testclient import TestClient

from backend.api.app.main import app

client = TestClient(app)


def test_protected_route_requires_token():
    resp = client.post(
        "/media/presign",
        json={"filename": "demo.jpg", "content_type": "image/jpeg", "kind": "image"},
    )
    assert resp.status_code == 401


def test_login_token_allows_protected_route():
    token_resp = client.post("/auth/login", json={"username": "demo", "password": "demo"})
    assert token_resp.status_code == 200
    token = token_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    presign_resp = client.post(
        "/media/presign",
        json={"filename": "demo.jpg", "content_type": "image/jpeg", "kind": "image"},
        headers=headers,
    )
    assert presign_resp.status_code == 200
    payload = presign_resp.json()
    assert payload["media_id"].startswith("m_image_")
