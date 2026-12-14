# Agentic CAE Platform

A shareable, single-container **AI Engineering Chatbot**, **FastAPI Gateway**, **MCP Server**, and **Antigravity Skill** wrapping real open-source 3D CAE solvers:

- **Parametric 3D CAD:** OpenCASCADE via Gmsh (`.step`, `.stl`, named boundaries)
- **Meshing:** Gmsh (`C3D10` quadratic 3D solid, `C3D4`, `S4`/`S8R` shells, OpenFOAM MSH 2.2)
- **3D Geometry Morphing:** SISSA MathLab **PyGeM** (`FFD`, `RBF`, taper, twist, bend, camber, bulge, scale)
- **Structural & Modal FEA:** **CalculiX (`ccx`)** (3-axis static stress & ARPACK/SPOOLES modal analysis)
- **Fatigue & Random Vibration:** **pyLife** (Bosch Research Wöhler S–N, FKM Goodman, Rainflow) + **Dirlik** broadband spectral fatigue
- **CFD:** **OpenFOAM** (`blockMesh`, `gmshToFoam`, `checkMesh`, `icoFoam`, `simpleFoam`, etc.)
- **Multi-Objective Optimization & PDF Reports:** Automated Pareto frontier loops + publication-grade PDF export

---

## Launch or Host a Public URL

### 1. Instant Browser Launch — GitHub Codespaces
Click **Code → Codespaces → Create codespace on main** (uses `.devcontainer/devcontainer.json` + `Dockerfile`). Port `8000` forwards automatically to a live HTTPS URL that can be toggled to **Public** under the Ports tab.

### 2. Permanent 24/7 Public URL — Google Cloud Run (Recommended)
```bash
gcloud run deploy agentic-cae-platform \
  --source . \
  --region us-central1 \
  --memory 4Gi \
  --cpu 2 \
  --timeout 600 \
  --allow-unauthenticated
```

### 3. Permanent Public URL — Render or Hugging Face Spaces
- **Render:** Connect this GitHub repo at [dashboard.render.com](https://dashboard.render.com) — `render.yaml` configures Docker deployment automatically.
- **Hugging Face Spaces (Free 16 GB RAM Docker Space):** Create a blank Docker Space, set repository variable `HF_SPACE_REPO` (`<user>/<space>`) and secret `HF_TOKEN` in GitHub Settings, and pushes to `main` auto-deploy via `.github/workflows/ci-and-hf-deploy.yml`.

### 4. Local Docker Compose
```bash
docker compose up --build
```
- **Agentic CAE Platform Web Chatbot:** `http://localhost:8000`
- **OpenAPI / Swagger Docs:** `http://localhost:8000/docs`
- **MCP Server (Streamable HTTP):** `http://localhost:8001/mcp`

> **Zero-Key Mode Built In:** Works immediately out of the box with no API key using the deterministic engineering agent, or connect **Google Gemini** (`GEMINI_API_KEY`) / **OpenAI-compatible** (`OPENAI_API_KEY`) models via environment variables or the in-app **Model & Keys** drawer.

---

## Architecture & Directory Layout

```text
agentic-cae-platform/
├── Dockerfile                        # Ubuntu 24.04 + CalculiX + OpenFOAM + Gmsh + PyGeM + pyLife
├── docker-compose.yml                # Runs Web Chatbot + FastAPI (:8000) & MCP (:8001)
├── render.yaml                       # 1-click Render Blueprint
├── DEPLOY.md                         # Cloud Run, HF Spaces, Docker & MCP guide
├── .devcontainer/devcontainer.json   # 1-click GitHub Codespaces launch
├── .github/workflows/                # Validation CI + optional HF Spaces auto-sync
├── .agents/skills/agentic-cae-platform/SKILL.md  # Reusable Antigravity Agent Skill
├── web/                              # Branded Agentic CAE Platform chat UI (HTML/CSS/JS)
├── cae_api_server.py                 # FastAPI gateway + chatbot API + artifact downloads
├── cae_mcp_server.py                 # Unified MCP server (16 tools)
├── cae_core/
│   ├── agent_orchestrator.py         # Gemini / OpenAI / Built-in zero-key tool-calling brain
│   ├── optimizer_engine.py           # 3D L-bracket PyGeM + CalculiX + Dirlik/pyLife Pareto loop
│   ├── report_engine.py              # Publication-grade HTML & PDF report generator
│   ├── cad_engine.py                 # OpenCASCADE parametric CAD
│   ├── mesh_engine.py                # Gmsh C3D10 / S4 / OpenFOAM meshing
│   ├── morph_engine.py               # PyGeM FFD/RBF + semantic geometry morphing
│   ├── fea_engine.py                 # CalculiX static & modal solver + .dat/.frd parser
│   ├── fatigue_engine.py             # pyLife S-N / FKM Goodman / Rainflow fatigue
│   ├── cfd_engine.py                 # OpenFOAM CFD runner + residual parser
│   ├── post_engine.py                # Summary plots & Google Drive archival
│   └── job_store.py                  # Standardized jobs/<job_id>/ workspace
└── tests/
    ├── test_end_to_end.py            # CAD -> Mesh -> Morph -> FEA -> Fatigue + CFD + MCP tests
    └── test_chatbot_e2e.py           # Chatbot UI, API, optimizer, and PDF export tests
```
