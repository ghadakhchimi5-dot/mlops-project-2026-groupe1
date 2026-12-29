from fastapi.testclient import TestClient

from carereturn.api.main import app


def test_web_ui_is_served_without_shadowing_the_api():
    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "text/html" in page.headers["content-type"]
        assert "CareReturn" in page.text
        assert client.get("/docs").status_code == 200
        assert client.get("/health").status_code in (200, 503)
