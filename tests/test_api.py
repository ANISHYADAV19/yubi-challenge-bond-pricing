"""FastAPI ASGI integration tests (works with or without httpx installed)."""

import asyncio
import json
from typing import Any

from yubi_bond_engine.api import app


async def _asgi_request(method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, str], bytes]:
    raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
    headers = [(b"host", b"testserver")]
    if body is not None:
        headers.append((b"content-type", b"application/json"))
        headers.append((b"content-length", str(len(raw_body)).encode("ascii")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }

    sent_once = False
    status_code = 500
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        nonlocal sent_once
        if not sent_once:
            sent_once = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            for k, v in message.get("headers", []):
                resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    return status_code, resp_headers, b"".join(chunks)


def test_api_health_and_workbench():
    status, _, body = asyncio.run(_asgi_request("GET", "/health"))
    assert status == 200
    assert json.loads(body)["status"] == "ok"

    html_status, headers, html_body = asyncio.run(_asgi_request("GET", "/"))
    assert html_status == 200
    assert "text/html" in headers.get("content-type", "")
    assert b"Yubi High-Precision Bond Pricing" in html_body


def test_api_price_batch_and_elasticity():
    bond = {
        "bond_id": "API-001",
        "face_value": "100",
        "coupon_rate": "0.075",
        "issue_date": "2024-01-15",
        "maturity_date": "2030-01-15",
        "frequency": "SEMI_ANNUAL",
        "day_count": "ACT/ACT_ICMA",
        "business_day_convention": "UNADJUSTED",
    }

    status, _, price_bytes = asyncio.run(
        _asgi_request("POST", "/v1/price", {"bond": bond, "settlement_date": "2026-01-15", "ytm": "0.075"})
    )
    assert status == 200
    price_json = json.loads(price_bytes)
    assert abs(float(price_json["clean_price_pct"]) - 100.0) < 1e-4

    b_status, _, batch_bytes = asyncio.run(
        _asgi_request(
            "POST",
            "/v1/price/batch",
            {"settlement_date": "2026-01-15", "items": [{"bond": bond, "ytm": 0.075}]},
        )
    )
    assert b_status == 200
    assert len(json.loads(batch_bytes)) == 1

    e_status, _, elast_bytes = asyncio.run(
        _asgi_request(
            "POST",
            "/v1/elasticity/analyze",
            {
                "bond": bond,
                "settlement_date": "2026-01-15",
                "eval_ytm": 0.075,
                "demand_spec": {
                    "model_type": "LINEAR",
                    "reference_price": 100.0,
                    "target_supply": 200.0,
                    "intercept": 1000.0,
                    "slope": 8.0,
                },
            },
        )
    )
    assert e_status == 200
    assert json.loads(elast_bytes)["clearing_clean_price"] == 100.0
