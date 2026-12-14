# Sharing & Deploying the **Agentic CAE Platform**

This package contains a complete, self-contained **Agentic CAE Platform** web chatbot, REST API, MCP server, and Antigravity skill wrapping **OpenCASCADE/Gmsh**, **PyGeM**, **CalculiX**, **pyLife**, and **OpenFOAM**.

---

## 1. Run Locally with Docker (2 Minutes)

```bash
cd cae_platform
docker compose up --build
```

- **Agentic CAE Platform Chatbot UI:** `http://localhost:8000`
- **Interactive OpenAPI / Swagger Docs:** `http://localhost:8000/docs`
- **MCP Server (Streamable HTTP):** `http://localhost:8001/mcp`

> **Zero-Key Mode Included:** Works out of the box with no LLM API key using the built-in engineering agent, OR set `GEMINI_API_KEY` / `OPENAI_API_KEY` (as environment variables or per-user in the UI's **Model & Keys** drawer) for full LLM multi-turn tool calling.

---

## 2. Share via a Public URL — Google Cloud Run (Recommended)

Deploy directly from source in one command (gives you an HTTPS URL you can share with colleagues immediately):

```bash
gcloud run deploy agentic-cae-platform \
  --source . \
  --region us-central1 \
  --memory 4Gi \
  --cpu 2 \
  --timeout 600 \
  --allow-unauthenticated \
  --set-env-vars "GEMINI_API_KEY=YOUR_KEY_HERE"
```

*(Omit `--set-env-vars` if you prefer users to use the Built-in Engineering Agent or bring their own API key in the browser UI; omit `--allow-unauthenticated` to restrict access to your Google Workspace organization.)*

---

## 3. Share via Hugging Face Spaces (Free/Paid Docker Space)

1. Create a new Space on [huggingface.co/new-space](https://huggingface.co/new-space) and choose **Docker (Blank)**.
2. Push this `cae_platform/` folder to the Space repo.
3. Add a `README.md` YAML header with `app_port: 8000` (or set Space variable `PORT=7860` — the `Dockerfile` automatically binds to `$PORT`).
4. Optionally add `GEMINI_API_KEY` or `OPENAI_API_KEY` under **Space Settings → Secrets**.

---

## 4. Share with Teammates Using Antigravity / Cursor / Claude Desktop

- **Antigravity Skill:** This folder already includes `.agents/skills/agentic-cae-platform/SKILL.md`. Any teammate who opens this repo in Antigravity automatically gets the full `agentic-cae-platform` workflow skill.
- **MCP Integration:** Point any MCP client (Antigravity, Claude Desktop, Cursor) at `cae_mcp_server.py` (see `mcp_config.example.json`) or the hosted HTTP MCP endpoint on port `8001`.
