"""Tests for the FastAPI dashboard. Skips automatically if FastAPI isn't installed."""

from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
jinja2 = pytest.importorskip("jinja2")

from omnibrain.dashboard import create_app


@pytest.fixture
def client():
    app = create_app()
    return __import__("fastapi.testclient", fromlist=["TestClient"]).TestClient(app)


def test_dashboard_root_returns_200(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Omnibrain" in r.text


def test_runs_page_returns_200(client):
    r = client.get("/runs")
    assert r.status_code == 200


def test_episodes_page_returns_200(client):
    r = client.get("/episodes?body=franka")
    assert r.status_code == 200
    assert "franka" in r.text.lower()


def test_episodes_unknown_body_returns_400(client):
    r = client.get("/episodes?body=unicorn")
    assert r.status_code == 400


def test_config_page_returns_200(client):
    r = client.get("/configs/franka")
    assert r.status_code == 200


def test_launch_form_get_returns_200(client):
    r = client.get("/launch")
    assert r.status_code == 200


def test_launch_form_post_returns_html(client):
    r = client.post("/launch", data={"body": "franka", "steps": 100})
    assert r.status_code == 200
    assert "Launched" in r.text or "launch-result" in r.text


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"


def test_static_css_served(client):
    r = client.get("/static/style.css")
    assert r.status_code == 200
    assert "body" in r.text or "font" in r.text