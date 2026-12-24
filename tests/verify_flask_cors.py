"""Offline Flask / CORS smoke test using a synthetic application only."""

from importlib.metadata import version

from flask import Flask
from flask_cors import CORS


def main():
    app = Flask("synthetic-cors-only")
    approved = "https://approved.example.invalid"
    CORS(
        app,
        resources={
            r"/api/demo": {
                "origins": [approved],
                "methods": ["GET", "OPTIONS"],
                "allow_headers": ["X-Example"],
                "supports_credentials": False,
            }
        },
    )

    @app.get("/api/demo")
    def demo():
        return {"fixture": True}

    @app.get("/ordinary")
    def ordinary():
        return {"ordinary": True}

    client = app.test_client()
    response = client.get("/api/demo", headers={"Origin": approved})
    assert response.status_code == 200
    assert response.get_json() == {"fixture": True}
    assert response.headers.get("Access-Control-Allow-Origin") == approved
    assert response.headers.get("Access-Control-Allow-Credentials") is None

    response = client.get(
        "/api/demo", headers={"Origin": "https://other.example.invalid"}
    )
    assert response.status_code == 200
    assert response.headers.get("Access-Control-Allow-Origin") is None

    response = client.options(
        "/api/demo",
        headers={
            "Origin": approved,
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "X-Example",
        },
    )
    assert response.status_code in (200, 204)
    assert response.headers.get("Access-Control-Allow-Origin") == approved
    assert "GET" in response.headers.get("Access-Control-Allow-Methods", "").split(", ")
    assert "x-example" in response.headers.get("Access-Control-Allow-Headers", "").lower()

    response = client.get("/ordinary", headers={"Origin": approved})
    assert response.status_code == 200
    assert response.headers.get("Access-Control-Allow-Origin") is None
    print(
        f"Flask {version('Flask')} / Flask-CORS {version('Flask-Cors')}: "
        "local compatibility checks passed"
    )


if __name__ == "__main__":
    main()
