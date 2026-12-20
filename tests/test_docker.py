"""Pile Docker Compose déployée : ports MaintiDoc, contenu réel des réponses.

Lancer après « docker compose up -d » : pytest -m docker tests/test_docker.py
"""

from __future__ import annotations

import os
import subprocess

import pytest
import requests

pytestmark = pytest.mark.docker
API = os.getenv("API_URL", "http://127.0.0.1:8002")
UI = "http://127.0.0.1:8502"


def _docker(*args) -> str:
    exe = "docker.exe" if os.name == "nt" else "docker"
    return subprocess.run([exe, *args], capture_output=True, text=True, timeout=60).stdout


def test_containers_running_without_second_ollama():
    names = _docker("ps", "--format", "{{.Names}}").split()
    for n in ("maintidoc-pgvector", "maintidoc-api", "maintidoc-streamlit", "maintidoc-mcp"):
        assert n in names, names
    assert "maintidoc-ollama" not in names                    # Ollama tourne sur l'hôte Windows


def test_api_health_content():
    body = requests.get(f"{API}/health", timeout=60).json()
    c = body["checks"]
    assert body["status"] == "ok" and c["postgres"] == "ok"
    assert c["pgvector"]["total_elements"] >= 21679
    assert c["ollama"]["url"].startswith("http://host.docker.internal:11434")
    assert c["ollama"]["qwen3:14b"] and c["ollama"]["qwen2.5vl:3b"]
    assert "create_ticket_draft" in c["mcp"]["tools"] and c["mcp"]["url"] == "http://mcp:23000/mcp"
    q = c["qdrant_bge_m3"]                                    # 3e liste RRF : passages BGE-M3 dans Qdrant
    assert q["status"] == "ok" and q["points"] > 2000 and q["dimension"] == 1024
    assert q["url"] == "http://qdrant:6333" and q["used_in_hybrid_search"] is True


def test_swagger_and_streamlit_served():
    assert "MaintiDoc API" in requests.get(f"{API}/openapi.json", timeout=10).json()["info"]["title"]
    assert "swagger" in requests.get(f"{API}/docs", timeout=10).text.lower()
    assert requests.get(f"{UI}/_stcore/health", timeout=10).text == "ok"


def test_docker_search_returns_grundfos_pages():
    creds = os.getenv("DEMO_TECH_EMAIL"), os.getenv("DEMO_TECH_PASSWORD")
    if not all(creds):
        from pathlib import Path

        f = Path("data/.secrets/demo_accounts.txt")
        rows = [ln.split("\t") for ln in f.read_text(encoding="utf-8").splitlines()] if f.is_file() else []
        creds = next(((r[0], r[2]) for r in rows if r[1] == "technicien"), (None, None))
    if not all(creds):
        pytest.skip("compte de démonstration technicien introuvable")
    tok = requests.post(f"{API}/auth/login", json={"email": creds[0], "password": creds[1]}, timeout=30).json()
    h = {"Authorization": f"Bearer {tok['access_token']}"}
    r = requests.post(f"{API}/search", headers=h, timeout=300,
                      json={"query": "maintenance préventive pompe centrifuge Grundfos", "k": 5}).json()
    assert r["sources"] and {s["manufacturer"] for s in r["sources"]} == {"Grundfos"}
    hist = requests.get(f"{API}/history/PMP-101", headers=h, timeout=60).json()
    assert hist["status"] == "ok" and hist["interventions"]


def test_images_available_inside_container():
    out = _docker("exec", "maintidoc-streamlit", "python", "-c",
                  "from src.retrieval.hybrid import image_search as s;"
                  "h=s('technicien',query='centrifugal pump',k=2,families=['pumps']);print(len(h))")
    assert out.strip().splitlines()[-1] in ("1", "2")
