#!/usr/bin/env python3
"""End-to-end verification of the Agentic CAE Platform web UI, chatbot API, optimizer, and PDF export."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from cae_api_server import app


def main() -> None:
    client = TestClient(app)

    # 1. Static UI & API metadata
    r_home = client.get("/")
    assert r_home.status_code == 200 and "Agentic CAE Platform" in r_home.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    r_tools = client.get("/api/tools")
    assert r_tools.status_code == 200 and len(r_tools.json()["tools"]) == 10
    print("[PASS] Web UI, static assets, and 10 registered CAE tools verified.")

    # 2. Chat: solver health
    r_health = client.post("/api/chat", json={"message": "Check solver health", "provider": "builtin"})
    assert r_health.status_code == 200
    d_health = r_health.json()
    sid = d_health["session_id"]
    assert d_health["tool_calls"][0]["name"] == "get_platform_health"
    print("[PASS] Chatbot health check verified.")

    # 3. Chat: Cantilever beam modal FEA -> PDF
    r_beam = client.post(
        "/api/chat",
        json={
            "message": "Create a 1.0m x 0.12m x 0.08m steel cantilever beam and run modal FEA",
            "session_id": sid,
            "provider": "builtin",
        },
    )
    assert r_beam.status_code == 200
    d_beam = r_beam.json()
    assert d_beam["job_id"]
    assert any(t["name"] == "run_fea" and t["status"] == "ok" for t in d_beam["tool_calls"])
    assert any(d["kind"] == "pdf" for d in d_beam["downloads"])
    pdf_url = next(d["url"] for d in d_beam["downloads"] if d["kind"] == "pdf")
    r_pdf = client.get(pdf_url)
    assert r_pdf.status_code == 200 and r_pdf.content[:4] == b"%PDF"
    print(f"[PASS] Cantilever modal FEA + PDF verified ({d_beam['job_id']}, {len(r_pdf.content)//1024} KB PDF).")

    # 4. Chat: PyGeM morph & re-solve
    r_morph = client.post(
        "/api/chat",
        json={
            "message": "Morph the last geometry with 25% taper and run modal FEA",
            "session_id": sid,
            "provider": "builtin",
        },
    )
    assert r_morph.status_code == 200
    d_morph = r_morph.json()
    assert any(t["name"] == "morph_geometry" and t["status"] == "ok" for t in d_morph["tool_calls"])
    print(f"[PASS] PyGeM morph + CalculiX re-solve verified ({d_morph['job_id']}).")

    # 5. Chat: 3D L-Bracket Pareto Optimization (4 candidates for fast CI)
    r_opt = client.post(
        "/api/chat",
        json={
            "message": "Optimize a 3D L-bracket for 400 kg, f1 > 500 Hz, > 500,000 cycles, weight < 0.75 kg, cost < $4 with 4 candidates",
            "session_id": sid,
            "provider": "builtin",
        },
    )
    assert r_opt.status_code == 200
    d_opt = r_opt.json()
    assert any(t["name"] == "run_l_bracket_optimization" and t["status"] == "ok" for t in d_opt["tool_calls"])
    assert len(d_opt["images"]) >= 1
    assert any(d["kind"] == "pdf" for d in d_opt["downloads"])
    assert any(d["url"].endswith(".step") for d in d_opt["downloads"])
    r_png = client.get(d_opt["images"][0]["url"])
    assert r_png.status_code == 200 and r_png.content[:8] == b"\x89PNG\r\n\x1a\n"
    print(f"[PASS] 3D L-Bracket optimization + Pareto PNG + STEP + PDF verified ({d_opt['job_id']}).")
    print("\nALL AGENTIC CAE PLATFORM E2E TESTS PASSED!")


if __name__ == "__main__":
    main()
