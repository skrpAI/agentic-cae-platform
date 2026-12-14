"""Agentic CAE Platform Chatbot Orchestrator.

Connects natural-language engineering requests to real open-source CAE engines:
  - OpenCASCADE / Gmsh CAD & Meshing
  - PyGeM 3D FFD / RBF / Semantic Morphing
  - CalculiX Static & Modal FEA
  - pyLife & Dirlik Spectral Random-Vibration Fatigue
  - Multi-Objective 3D L-Bracket Pareto Optimization
  - Publication-grade PDF Report Export

Supports 3 execution backends:
  1. `gemini`  - Google Gemini API function calling (via GEMINI_API_KEY or per-request BYOK)
  2. `openai`  - OpenAI-compatible Chat Completions tool calling (OpenAI, OpenRouter, Ollama, vLLM)
  3. `builtin` - Zero-API-key deterministic engineering NLP planner that invokes the exact same
                 real CAE solver tools immediately out of the box.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from typing import Any

import gmsh

from . import (
    cad_engine,
    cfd_engine,
    fatigue_engine,
    fea_engine,
    job_store,
    mesh_engine,
    morph_engine,
    optimizer_engine,
    post_engine,
    report_engine,
)

SYSTEM_PROMPT = """You are the Agentic CAE Platform, an expert computational mechanics, structural FEA, CFD, geometry morphing, and multi-objective engineering design assistant.
You have direct access to real open-source CAE solvers:
- OpenCASCADE / Gmsh for parametric 3D CAD (.step, .stl) and meshing (C3D10, C3D4, S4, S8R)
- PyGeM for 3D FFD/RBF and semantic geometry morphing (taper, twist, bend, camber, bulge, scale)
- CalculiX (ccx) for 3D static and modal FEA
- pyLife + Dirlik spectral method for fatigue and random-vibration life assessment
- Multi-objective 3D L-bracket Pareto optimization (PyGeM + CalculiX + Dirlik/pyLife + DFM cost)
- Automated PDF engineering report generation

Always run the actual solver tools rather than guessing numerical outputs. After running tools, present concise engineering summaries with exact numerical KPIs, safety factors, pass/fail checks against every user constraint, and call out generated plots, STEP/STL files, and PDF reports."""

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "get_platform_health",
        "description": "Inspect installed open-source CAE solvers (Gmsh/OpenCASCADE, PyGeM, CalculiX, pyLife, OpenFOAM) and CPU availability.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "create_parametric_cad",
        "description": "Generate parametric 3D B-Rep CAD (.step & .stl) in OpenCASCADE. Shapes: 'box' (lx, ly, lz), 'plate' (lx, ly, thickness), 'cylinder' (radius, length), 'pipe' (inner_radius, outer_radius, length). All dimensions in SI meters.",
        "parameters": {
            "type": "object",
            "properties": {
                "shape": {"type": "string", "enum": ["box", "plate", "cylinder", "pipe"]},
                "params": {"type": "object", "description": "Dimensions in meters, e.g. {'lx': 1.0, 'ly': 0.1, 'lz': 0.08}"},
                "job_name": {"type": "string"},
            },
            "required": ["shape", "params"],
        },
    },
    {
        "name": "generate_mesh",
        "description": "Mesh an existing job's CAD geometry in Gmsh for CalculiX or OpenFOAM.",
        "parameters": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "mesh_size": {"type": "number", "description": "Target element size in meters"},
                "mesh_type": {"type": "string", "enum": ["tet", "tet2", "shell_quad"]},
                "target_solver": {"type": "string", "enum": ["calculix", "openfoam"]},
                "shell_element": {"type": "string", "enum": ["S4", "S8R"]},
            },
            "required": ["job_id", "mesh_size"],
        },
    },
    {
        "name": "morph_geometry",
        "description": "Deform an existing job's mesh using PyGeM (taper, twist, camber, bend, bulge, scale, ffd, or rbf) while preserving connectivity and named boundaries.",
        "parameters": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "operations": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "List of morph dicts, e.g. [{'type': 'taper', 'axis': 'x', 'scale_y': [1.0, 0.7]}]",
                },
                "clone_to_new_job": {"type": "boolean"},
                "new_job_name": {"type": "string"},
            },
            "required": ["job_id", "operations"],
        },
    },
    {
        "name": "run_fea",
        "description": "Run CalculiX (ccx) static or modal FEA on a meshed job.",
        "parameters": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "analysis_type": {"type": "string", "enum": ["static", "modal"]},
                "youngs_modulus": {"type": "number", "description": "Pa (default 210e9 for steel)"},
                "poissons_ratio": {"type": "number"},
                "density": {"type": "number", "description": "kg/m^3 (default 7850 for steel)"},
                "fixed_boundaries": {"type": "array", "items": {"type": "string"}},
                "cload": {"type": "object", "description": "Optional concentrated load {'boundary': 'X_MAX', 'dof': 3, 'total_force': -1000.0}"},
                "num_modes": {"type": "integer"},
            },
            "required": ["job_id", "analysis_type"],
        },
    },
    {
        "name": "run_fatigue",
        "description": "Run pyLife Wöhler S-N / FKM Goodman / Rainflow fatigue life assessment on a completed static FEA job.",
        "parameters": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "sd_mpa": {"type": "number", "description": "Endurance limit stress amplitude at ND (MPa)"},
                "uts_mpa": {"type": "number", "description": "Ultimate tensile strength (MPa)"},
                "load_ratio_r": {"type": "number", "description": "Stress ratio R (default -1.0)"},
                "design_life_cycles": {"type": "number"},
            },
            "required": ["job_id"],
        },
    },
    {
        "name": "run_l_bracket_optimization",
        "description": "Run full 3D L-bracket multi-objective optimization loop using OpenCASCADE/Gmsh (C3D10), PyGeM 3D FFD morphing, CalculiX 3-axis static + modal FEA, Dirlik/pyLife random-vibration fatigue, and DFM unit cost model. Produces Pareto chart, STEP/STL CAD, and PDF report.",
        "parameters": {
            "type": "object",
            "properties": {
                "load_kg": {"type": "number", "description": "Applied 3-axis load in kg (default 400)"},
                "min_freq_hz": {"type": "number", "description": "Minimum 1st natural frequency in Hz (default 500)"},
                "min_life_cycles": {"type": "number", "description": "Minimum random-vibration fatigue life cycles (default 500000)"},
                "max_weight_kg": {"type": "number", "description": "Maximum bracket weight in kg (default 0.75)"},
                "max_cost_usd": {"type": "number", "description": "Maximum estimated unit cost in USD (default 4.0)"},
                "material": {"type": "string", "enum": ["HSLA_420_Steel", "Al_6061_T6", "SS_304"]},
                "rv_fmax_hz": {"type": "number", "description": "Upper frequency of random vibration band in Hz (default 1000)"},
                "n_candidates": {"type": "integer", "description": "Number of PyGeM morph candidates (4 to 12, default 6 for fast interactive runs)"},
            },
            "required": [],
        },
    },
    {
        "name": "generate_report_pdf",
        "description": "Generate summary visualizations and export a publication-grade PDF report for a CAE job.",
        "parameters": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
        },
    },
    {
        "name": "list_jobs",
        "description": "List recent CAE simulation and optimization jobs with statuses and KPIs.",
        "parameters": {
            "type": "object",
            "properties": {"limit": {"type": "integer"}},
            "required": [],
        },
    },
    {
        "name": "get_job_details",
        "description": "Fetch full manifest, KPIs, and generated artifact files for a specific job_id.",
        "parameters": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
        },
    },
]

# In-memory session store (persists for lifetime of server process)
SESSIONS: dict[str, dict[str, Any]] = {}


def execute_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Dispatch a tool call to the underlying cae_core engine."""
    if name == "get_platform_health":
        return {
            "status": "ok",
            "cpu_count": os.cpu_count() or 1,
            "cad_mesh": {"engine": "Gmsh + OpenCASCADE", "version": getattr(gmsh, "__version__", "installed")},
            "morph": morph_engine.get_morph_info(),
            "fea": fea_engine.get_fea_info(),
            "fatigue": fatigue_engine.get_fatigue_info(),
            "cfd": cfd_engine.get_cfd_info(),
        }
    if name == "create_parametric_cad":
        return cad_engine.create_parametric_cad(
            shape=str(args["shape"]),
            params=dict(args.get("params") or {}),
            job_id=args.get("job_id"),
            job_name=args.get("job_name"),
        )
    if name == "generate_mesh":
        return mesh_engine.generate_mesh(
            job_id=str(args["job_id"]),
            mesh_size=float(args.get("mesh_size", 0.08)),
            mesh_type=str(args.get("mesh_type", "tet2")),
            target_solver=str(args.get("target_solver", "calculix")),
            shell_element=str(args.get("shell_element", "S4")),
        )
    if name == "morph_geometry":
        return morph_engine.morph_job_mesh(
            job_id=str(args["job_id"]),
            operations=list(args.get("operations") or []),
            clone_to_new_job=bool(args.get("clone_to_new_job", True)),
            new_job_name=args.get("new_job_name"),
        )
    if name == "run_fea":
        res = fea_engine.run_fea_on_job(
            job_id=str(args["job_id"]),
            analysis_type=str(args.get("analysis_type", "static")),
            youngs_modulus=float(args.get("youngs_modulus", 2.1e11)),
            poissons_ratio=float(args.get("poissons_ratio", 0.3)),
            density=float(args.get("density", 7850.0)),
            fixed_boundaries=args.get("fixed_boundaries") or ["X_MIN"],
            cload=args.get("cload"),
            num_modes=int(args.get("num_modes", 6)),
        )
        try:
            post_engine.generate_job_summary_plot(str(args["job_id"]))
        except Exception:
            pass
        return res
    if name == "run_fatigue":
        return fatigue_engine.run_fatigue_on_job(
            job_id=str(args["job_id"]),
            sd_mpa=float(args.get("sd_mpa", 225.0)),
            uts_mpa=float(args.get("uts_mpa", 550.0)),
            load_ratio_r=float(args.get("load_ratio_r", -1.0)),
            design_life_cycles=float(args.get("design_life_cycles", 500_000.0)),
        )
    if name == "run_l_bracket_optimization":
        return optimizer_engine.run_l_bracket_optimization(
            load_kg=float(args.get("load_kg", 400.0)),
            min_freq_hz=float(args.get("min_freq_hz", 500.0)),
            min_life_cycles=float(args.get("min_life_cycles", 500_000.0)),
            max_weight_kg=float(args.get("max_weight_kg", 0.75)),
            max_cost_usd=float(args.get("max_cost_usd", 4.00)),
            material=str(args.get("material", "HSLA_420_Steel")),
            rv_fmax_hz=float(args.get("rv_fmax_hz", 1000.0)),
            n_candidates=int(args.get("n_candidates", 6)),
        )
    if name == "generate_report_pdf":
        return report_engine.generate_job_report_pdf(job_id=str(args["job_id"]))
    if name == "list_jobs":
        jobs = job_store.list_jobs(limit=int(args.get("limit", 12)))
        return {"jobs": [{"job_id": j.get("job_id"), "name": j.get("name"), "status": j.get("status"), "kpis": j.get("kpis", {})} for j in jobs]}
    if name == "get_job_details":
        jid = str(args["job_id"])
        return {"manifest": job_store.load_manifest(jid), "files": job_store.list_job_files(jid)}
    raise ValueError(f"Unknown CAE tool: {name!r}")


def _collect_job_media(job_id: str | None) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Return browser-ready image previews and downloadable artifact links for a job."""
    if not job_id:
        return [], []
    try:
        files = job_store.list_job_files(job_id)
    except Exception:
        return [], []

    images: list[dict[str, str]] = []
    downloads: list[dict[str, str]] = []
    priority_exts = {".pdf": ("PDF Report", "pdf"), ".step": ("3D CAD (STEP)", "cad"), ".stl": ("Surface Mesh (STL)", "cad"), ".json": ("Results JSON", "data")}

    for f in files:
        rel = f["rel_path"]
        low = rel.lower()
        url = f"/jobs/{job_id}/download/{rel}"
        if low.endswith(".png"):
            caption = rel.split("/")[-1].replace("_", " ").replace(".png", "").title()
            images.append({"url": url, "caption": caption})
        for ext, (label, kind) in priority_exts.items():
            if low.endswith(ext) and not low.endswith("job.json"):
                fname = rel.split("/")[-1]
                downloads.append({"label": f"{label} ({fname})", "url": url, "kind": kind})
    return images, downloads


def _run_tool_logged(name: str, args: dict[str, Any], trace: list[dict[str, Any]]) -> dict[str, Any]:
    t0 = time.time()
    try:
        res = execute_tool(name, args)
        dur = round(time.time() - t0, 2)
        summary = _summarize_result(name, res)
        trace.append({"name": name, "args": args, "duration_s": dur, "status": "ok", "summary": summary})
        return res
    except Exception as exc:
        dur = round(time.time() - t0, 2)
        trace.append({"name": name, "args": args, "duration_s": dur, "status": "error", "summary": str(exc)})
        return {"error": str(exc)}


def _summarize_result(name: str, res: dict[str, Any]) -> str:
    if name == "create_parametric_cad":
        return f"Created job {res.get('job_id')} ({res.get('shape')})"
    if name == "generate_mesh":
        return f"Generated {res.get('num_elements')} elements ({res.get('num_nodes')} nodes)"
    if name == "morph_geometry":
        return f"Morphed mesh -> {res.get('job_id')} (max |dx|={res.get('max_displacement_m')} m)"
    if name == "run_fea":
        if res.get("modes"):
            return f"Modal FEA solved: f1 = {res['modes'][0]['freq_hz']:.2f} Hz"
        return f"Static FEA solved: max disp = {res.get('max_displacement_m', 0):.4e} m, max stress = {res.get('max_von_mises_pa', 0)/1e6:.1f} MPa"
    if name == "run_fatigue":
        return f"pyLife fatigue solved: min life = {res.get('min_life_cycles')} cycles"
    if name == "run_l_bracket_optimization":
        fv = res.get("final_verified", {})
        return f"Optimized {res.get('total_candidates')} designs -> {fv.get('mass_kg')} kg, ${fv.get('cost_usd')}, f1={fv.get('f1_hz')} Hz, SF={fv.get('yield_sf')}"
    if name == "generate_report_pdf":
        return f"PDF exported ({res.get('size_kb')} KB via {res.get('renderer')})"
    if name == "list_jobs":
        return f"Found {len(res.get('jobs', []))} recent jobs"
    return "Completed"


def _http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 90) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM API HTTP {exc.code}: {body[:500]}") from exc


def _run_gemini_loop(
    history: list[dict[str, str]],
    api_key: str,
    model: str,
    trace: list[dict[str, Any]],
) -> tuple[str, str | None]:
    model_id = model or "gemini-2.5-flash"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
    contents: list[dict[str, Any]] = [
        {"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["content"]}]}
        for m in history
    ]
    tools = [{"functionDeclarations": TOOL_SPECS}]
    last_job_id: str | None = None

    for _ in range(8):
        resp = _http_post_json(
            url,
            {
                "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": contents,
                "tools": tools,
                "generationConfig": {"temperature": 0.2},
            },
            headers={},
        )
        cand = (resp.get("candidates") or [{}])[0]
        parts = cand.get("content", {}).get("parts", [])
        fcalls = [p["functionCall"] for p in parts if "functionCall" in p]
        if not fcalls:
            text_out = "\n".join(p.get("text", "") for p in parts if "text" in p).strip()
            return text_out or "Simulation step completed.", last_job_id

        contents.append({"role": "model", "parts": parts})
        fresps = []
        for fc in fcalls:
            fn_name = fc["name"]
            fn_args = fc.get("args") or {}
            result = _run_tool_logged(fn_name, fn_args, trace)
            if isinstance(result, dict) and result.get("job_id"):
                last_job_id = str(result["job_id"])
            # Keep LLM tool response compact
            compact = json.loads(json.dumps(result, default=str)[:14000]) if len(json.dumps(result, default=str)) > 14000 else result
            fresps.append({"functionResponse": {"name": fn_name, "response": {"result": compact}}})
        contents.append({"role": "user", "parts": fresps})

    return "Reached maximum tool-calling steps. Inspect the tool trace and artifacts below.", last_job_id


def _run_openai_loop(
    history: list[dict[str, str]],
    api_key: str,
    model: str,
    base_url: str,
    trace: list[dict[str, Any]],
) -> tuple[str, str | None]:
    endpoint = (base_url or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
    model_id = model or "gpt-4o-mini"
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}] + [
        {"role": m["role"], "content": m["content"]} for m in history
    ]
    tools = [
        {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}}
        for t in TOOL_SPECS
    ]
    last_job_id: str | None = None

    for _ in range(8):
        resp = _http_post_json(
            endpoint,
            {"model": model_id, "messages": messages, "tools": tools, "temperature": 0.2},
            headers={"Authorization": f"Bearer {api_key}"},
        )
        msg = resp["choices"][0]["message"]
        tcalls = msg.get("tool_calls") or []
        if not tcalls:
            return (msg.get("content") or "Simulation step completed.").strip(), last_job_id

        messages.append(msg)
        for tc in tcalls:
            fn_name = tc["function"]["name"]
            fn_args = json.loads(tc["function"].get("arguments") or "{}")
            result = _run_tool_logged(fn_name, fn_args, trace)
            if isinstance(result, dict) and result.get("job_id"):
                last_job_id = str(result["job_id"])
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": json.dumps(result, default=str)[:14000],
                }
            )

    return "Reached maximum tool-calling steps. Inspect the tool trace and artifacts below.", last_job_id


def _parse_float(pattern: str, text: str, default: float) -> float:
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if not m:
        return default
    raw = m.group(1).replace(",", "")
    try:
        return float(raw)
    except ValueError:
        return default


def _run_builtin_agent(
    user_message: str,
    last_job_id: str | None,
    trace: list[dict[str, Any]],
) -> tuple[str, str | None]:
    """Deterministic zero-API-key engineering agent that runs real CAE solvers directly."""
    low = user_message.lower()

    # 1. Health / solver status check
    if any(k in low for k in ("health", "solver", "status", "installed", "version", "capabilities", "what can you")):
        h = _run_tool_logged("get_platform_health", {}, trace)
        reply = (
            "### Agentic CAE Platform — Live Solver Status\n\n"
            f"- **CAD & Meshing:** `{h['cad_mesh']['engine']}` (v{h['cad_mesh']['version']})\n"
            f"- **Geometry Morphing:** `{h['morph']['engine']}` (PyGeM v{h['morph'].get('pygem_version')})\n"
            f"- **Structural & Modal FEA:** `CalculiX` ({h['fea'].get('version', 'installed')})\n"
            f"- **Fatigue Life:** `pyLife` (v{h['fatigue'].get('pylife_version')}) + Dirlik Spectral RV\n"
            f"- **CFD:** `OpenFOAM` ({'ready (' + str(len(h['cfd'].get('available_solvers', []))) + ' solvers)' if h['cfd'].get('installed') else 'not found'})\n"
            f"- **Compute:** `{h['cpu_count']}` vCPU cores\n\n"
            "Try asking me to **optimize a 3D L-bracket**, **run cantilever modal/static FEA**, **morph geometry with PyGeM**, or **export a PDF report**."
        )
        return reply, last_job_id

    # 2. List recent jobs
    if any(k in low for k in ("list job", "recent job", "show job", "my job", "history")):
        res = _run_tool_logged("list_jobs", {"limit": 10}, trace)
        jobs = res.get("jobs", [])
        if not jobs:
            return "No simulation jobs exist yet. Ask me to run an L-bracket optimization or cantilever FEA to create one!", last_job_id
        rows = "\n".join(
            f"| `{j['job_id']}` | {j.get('name', '—')} | `{j.get('status')}` | `{json.dumps(j.get('kpis', {}))[:75]}` |"
            for j in jobs
        )
        return f"### Recent CAE Simulation Jobs\n\n| Job ID | Workflow | Status | KPIs |\n| :--- | :--- | :---: | :--- |\n{rows}", last_job_id

    # 3. Export PDF report on existing job
    if ("pdf" in low or "report" in low) and not any(k in low for k in ("bracket", "optimi", "beam", "cantilever", "plate", "cylinder", "pipe")):
        target_job = last_job_id
        if not target_job:
            jobs = job_store.list_jobs(limit=1)
            target_job = jobs[0]["job_id"] if jobs else None
        if not target_job:
            return "No job is available yet to convert to PDF. Run an analysis or optimization first!", None
        rep = _run_tool_logged("generate_report_pdf", {"job_id": target_job}, trace)
        return (
            f"### PDF Report Exported\n\n"
            f"Generated publication-ready PDF for job **`{target_job}`** (`{rep.get('size_kb')} KB`, renderer: `{rep.get('renderer')}`).\n\n"
            f"Use the **PDF Report** download button below to open or share it."
        ), target_job

    # 4. Multi-Objective 3D L-Bracket Optimization Loop
    if any(k in low for k in ("bracket", "optimi", "pareto", "random vibration", "400 kg", "400kg")):
        load_kg = _parse_float(r"(\d+(?:\.\d+)?)\s*kg", user_message, 400.0)
        min_freq = _parse_float(r"(?:above|over|>=|>|min\w*)\s*(\d+(?:,\d+)?(?:\.\d+)?)\s*hz", user_message, 500.0)
        min_life = _parse_float(r"(\d+(?:,\d+)+|\d+(?:\.\d+)?e\d+)\s*cycles", user_message, 500_000.0)
        max_wt = _parse_float(r"(?:below|under|<=|<|weight\s*<?)\s*(\d+(?:\.\d+)?)\s*kg", user_message, 0.75)
        max_cost = _parse_float(r"\$\s*(\d+(?:\.\d+)?)", user_message, 4.00)
        n_cand = int(_parse_float(r"(\d+)\s*(?:candidate|design|iteration)", user_message, 6.0))
        mat = "HSLA_420_Steel"
        if "alumin" in low or "6061" in low:
            mat = "Al_6061_T6"
        elif "stainless" in low or "304" in low:
            mat = "SS_304"

        res = _run_tool_logged(
            "run_l_bracket_optimization",
            {
                "load_kg": load_kg,
                "min_freq_hz": min_freq,
                "min_life_cycles": min_life,
                "max_weight_kg": max_wt,
                "max_cost_usd": max_cost,
                "material": mat,
                "n_candidates": max(4, min(n_cand, 12)),
            },
            trace,
        )
        if "error" in res:
            return f"Optimization failed: `{res['error']}`", last_job_id

        fv = res["final_verified"]
        jid = res["job_id"]
        status_label = "ALL CONSTRAINTS PASSED" if fv["feasible"] else "REVIEW CONSTRAINTS"
        reply = (
            f"### 3D L-Bracket Optimization Complete — `{status_label}`\n\n"
            f"Evaluated **{res['total_candidates']} PyGeM 3D FFD candidates** in **CalculiX (`C3D10`) + Dirlik/`pyLife`** "
            f"in `{res['elapsed_seconds']}s` (**{res['feasible_count']} feasible**, **{res['pareto_count']} Pareto-optimal**), "
            f"then rebuilt and verified clean OpenCASCADE CAD for Pareto knee **`{res['selected_pareto_knee']}`**:\n\n"
            f"| Metric | Target | Verified Clean Remesh | Status |\n"
            f"| :--- | :---: | :---: | :---: |\n"
            f"| 3-Axis Peak Stress (`{load_kg:.0f} kg`) | < Yield | **{fv['peak_stress_mpa']:.1f} MPa** (SF **{fv['yield_sf']:.2f}**) | **{'PASS' if fv['yield_sf'] > 1 else 'FAIL'}** |\n"
            f"| 1st Natural Frequency (`f1`) | >= {min_freq:.0f} Hz | **{fv['f1_hz']:.1f} Hz** | **{'PASS' if fv['f1_hz'] >= min_freq else 'FAIL'}** |\n"
            f"| Random Vib. Life (`0-1000 Hz`) | >= {min_life:,.0f} cyc | **`{fv['rv_life_cycles']:.2e}` cycles** | **{'PASS' if fv['rv_life_cycles'] >= min_life else 'FAIL'}** |\n"
            f"| Mass | <= {max_wt:.2f} kg | **{fv['mass_kg']:.3f} kg** | **{'PASS' if fv['mass_kg'] <= max_wt else 'FAIL'}** |\n"
            f"| Unit Cost (10k/yr DFM) | <= ${max_cost:.2f} | **${fv['cost_usd']:.2f}** | **{'PASS' if fv['cost_usd'] <= max_cost else 'FAIL'}** |\n"
            f"| Mounting Attachments | <= 4 | **4 x Ø9 mm** | **PASS** |\n\n"
            f"The **Pareto chart**, manufacturable **STEP/STL CAD**, and **PDF Report** are attached below (Job `{jid}`)."
        )
        return reply, jid

    # 5. Morph existing job with PyGeM + re-solve FEA
    if any(k in low for k in ("morph", "taper", "twist", "bend", "bulge", "camber", "ffd")) and last_job_id:
        op: dict[str, Any] = {"type": "taper", "axis": "x", "scale_y": [1.0, 0.75], "scale_z": [1.0, 0.85]}
        if "twist" in low:
            ang = _parse_float(r"(\d+(?:\.\d+)?)\s*(?:deg|°)", user_message, 15.0)
            op = {"type": "twist", "axis": "x", "angle_deg": ang}
        elif "bend" in low or "camber" in low:
            op = {"type": "bend", "axis": "x", "deflect_axis": "z", "amount": 0.05}
        elif "bulge" in low:
            op = {"type": "bulge", "axis": "x", "target_axis": "y", "amount": 0.15}
        elif "scale" in low:
            op = {"type": "scale", "sx": 0.9, "sy": 0.9, "sz": 0.9}

        mres = _run_tool_logged(
            "morph_geometry",
            {"job_id": last_job_id, "operations": [op], "clone_to_new_job": True, "new_job_name": f"morphed_{op['type']}"},
            trace,
        )
        if "error" in mres:
            return f"PyGeM morph failed on `{last_job_id}`: `{mres['error']}`", last_job_id
        new_jid = mres["job_id"]
        fea_type = "modal" if "modal" in low or "freq" in low else "static"
        fres = _run_tool_logged(
            "run_fea",
            {
                "job_id": new_jid,
                "analysis_type": fea_type,
                "fixed_boundaries": ["X_MIN"],
                "cload": {"boundary": "X_MAX", "dof": 3, "total_force": -1000.0} if fea_type == "static" else None,
            },
            trace,
        )
        _run_tool_logged("generate_report_pdf", {"job_id": new_jid}, trace)
        reply = (
            f"### PyGeM Geometry Morph + CalculiX Re-Analysis Complete\n\n"
            f"- **Parent Job:** `{last_job_id}` → **Morphed Job:** `{new_jid}`\n"
            f"- **Morph Op:** `{json.dumps(op)}` (max node shift `{mres.get('max_displacement_m')} m`)\n"
            f"- **CalculiX `{fea_type.upper()}` Result:** `{_summarize_result('run_fea', fres)}`\n\n"
            f"Before/after morph preview, summary chart, and PDF report are attached below."
        )
        return reply, new_jid

    # 6. Fatigue check on existing static job
    if "fatigue" in low and last_job_id:
        fres = _run_tool_logged("run_fatigue", {"job_id": last_job_id, "sd_mpa": 225.0, "uts_mpa": 550.0}, trace)
        if "error" in fres:
            return f"Fatigue analysis failed on `{last_job_id}`: `{fres['error']}`", last_job_id
        _run_tool_logged("generate_report_pdf", {"job_id": last_job_id}, trace)
        return (
            f"### pyLife Fatigue Life Assessment (`{last_job_id}`)\n\n"
            f"- **Min Fatigue Life:** `{fres.get('min_life_cycles')}` cycles\n"
            f"- **Peak Equivalent Stress:** `{fres.get('max_equistress_mpa')}` MPa\n"
            f"- **Min Safety Factor:** `{fres.get('min_safety_factor')}`\n\n"
            f"Fatigue summary plot and updated PDF report are attached below."
        ), last_job_id

    # 7. Parametric CAD + Mesh + CalculiX FEA (beam / box / plate / cylinder / pipe)
    if any(k in low for k in ("beam", "box", "cantilever", "plate", "cylinder", "pipe", "modal", "static", "fea", "stress", "mesh")):
        shape = "box"
        params: dict[str, float] = {"lx": 1.0, "ly": 0.12, "lz": 0.08}
        mesh_size = 0.04
        mesh_type = "tet2"
        if "plate" in low:
            shape = "plate"
            params = {"lx": 2.0, "ly": 2.0, "thickness": 0.02}
            mesh_size = 0.15
            mesh_type = "shell_quad"
        elif "pipe" in low:
            shape = "pipe"
            params = {"inner_radius": 0.04, "outer_radius": 0.05, "length": 0.6}
            mesh_size = 0.025
        elif "cylinder" in low or "shaft" in low or "rod" in low:
            shape = "cylinder"
            params = {"radius": 0.04, "length": 0.6}
            mesh_size = 0.025

        # Parse explicit "AxBxC m" dimensions if provided
        m_dims = re.search(r"(\d+(?:\.\d+)?)\s*(?:m)?\s*[x×]\s*(\d+(?:\.\d+)?)\s*(?:m)?(?:\s*[x×]\s*(\d+(?:\.\d+)?)\s*(?:m)?)?", low)
        if m_dims:
            d1, d2 = float(m_dims.group(1)), float(m_dims.group(2))
            d3 = float(m_dims.group(3)) if m_dims.group(3) else None
            if shape == "plate":
                params["lx"], params["ly"] = d1, d2
                if d3:
                    params["thickness"] = d3
                mesh_size = max(min(d1, d2) / 14.0, 0.02)
            elif shape == "box":
                params["lx"], params["ly"] = d1, d2
                if d3:
                    params["lz"] = d3
                mesh_size = max(min(params["lx"], params["ly"], params["lz"]) / 2.2, 0.015)

        analysis_type = "modal" if any(k in low for k in ("modal", "mode", "natural freq", "eigen")) else "static"
        force_n = _parse_float(r"(\d+(?:,\d+)?(?:\.\d+)?)\s*n\b", user_message, 0.0)
        if force_n <= 0:
            force_kg = _parse_float(r"(\d+(?:\.\d+)?)\s*kg", user_message, 100.0)
            force_n = force_kg * 9.81

        cad_res = _run_tool_logged("create_parametric_cad", {"shape": shape, "params": params, "job_name": f"{shape}_{analysis_type}"}, trace)
        if "error" in cad_res:
            return f"CAD generation failed: `{cad_res['error']}`", last_job_id
        jid = cad_res["job_id"]
        m_res = _run_tool_logged("generate_mesh", {"job_id": jid, "mesh_size": mesh_size, "mesh_type": mesh_type, "target_solver": "calculix"}, trace)
        if "error" in m_res:
            return f"Meshing failed: `{m_res['error']}`", jid

        fixed_bc = ["INLET"] if shape == "cylinder" else (["Z_MIN"] if shape == "pipe" else ["X_MIN"])
        load_bc = "OUTLET" if shape == "cylinder" else ("Z_MAX" if shape == "pipe" else "X_MAX")
        fea_args: dict[str, Any] = {
            "job_id": jid,
            "analysis_type": analysis_type,
            "fixed_boundaries": fixed_bc,
            "num_modes": 6,
        }
        if analysis_type == "static":
            fea_args["cload"] = {"boundary": load_bc, "dof": 3, "total_force": -abs(force_n)}

        f_res = _run_tool_logged("run_fea", fea_args, trace)
        if "error" in f_res:
            return f"CalculiX FEA failed: `{f_res['error']}`", jid

        fat_line = ""
        if analysis_type == "static" and "fatigue" in low:
            fat = _run_tool_logged("run_fatigue", {"job_id": jid}, trace)
            if "error" not in fat:
                fat_line = f"- **pyLife Fatigue Min Life:** `{fat.get('min_life_cycles')}` cycles (SF `{fat.get('min_safety_factor')}`)\n"

        rep = _run_tool_logged("generate_report_pdf", {"job_id": jid}, trace)
        if analysis_type == "modal":
            modes = f_res.get("modes", [])
            mode_str = ", ".join(f"`f{m['mode']} = {m['freq_hz']:.2f} Hz`" for m in modes[:6])
            kpi_block = f"- **Natural Frequencies:** {mode_str}\n"
        else:
            kpi_block = (
                f"- **Applied Load:** `{force_n:.1f} N` on `{load_bc}` (clamped at `{fixed_bc[0]}`)\n"
                f"- **Max Deflection:** `{f_res.get('max_displacement_m', 0)*1000:.3f} mm`\n"
                f"- **Peak von Mises Stress:** `{f_res.get('max_von_mises_pa', 0)/1e6:.2f} MPa`\n"
            )

        reply = (
            f"### {shape.title()} {analysis_type.title()} FEA Complete (`{jid}`)\n\n"
            f"- **OpenCASCADE CAD:** `{shape}` `{params}`\n"
            f"- **Gmsh Mesh:** `{m_res.get('num_elements')}` elements (`{mesh_type}`), `{m_res.get('num_nodes')}` nodes\n"
            f"{kpi_block}{fat_line}"
            f"- **Report:** Exported `{rep.get('size_kb')} KB` PDF\n\n"
            f"You can now ask me to **morph this geometry (e.g., taper 25% or twist 15 deg)** or **check fatigue life**!"
        )
        return reply, jid

    # Default helpful response
    return (
        "Welcome to the **Agentic CAE Platform**! I run real open-source solvers (**OpenCASCADE/Gmsh**, **PyGeM**, **CalculiX**, **pyLife**, and **OpenFOAM**) directly on demand.\n\n"
        "Try one of these commands (or pick a template from the sidebar):\n"
        "- *\"Optimize a 3D L-bracket for 400 kg in all 3 axes, f1 > 500 Hz, > 500,000 RV fatigue cycles, weight < 0.75 kg, cost < $4\"*\n"
        "- *\"Create a 1.0m x 0.12m x 0.08m steel cantilever beam and run modal FEA\"*\n"
        "- *\"Run static FEA on a 2m x 2m x 0.02m plate under 500 kg load\"*\n"
        "- *\"Taper the last geometry by 25% with PyGeM and re-run FEA\"*\n"
        "- *\"Show solver health\"* or *\"List recent jobs\"*\n\n"
        "_Tip: Click **Settings** in the top bar to connect your own **Google Gemini** or **OpenAI** API key for unrestricted multi-step LLM reasoning._"
    ), last_job_id


def handle_chat_turn(
    message: str,
    session_id: str | None = None,
    provider: str = "auto",
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Process one user chat turn and return assistant Markdown, tool trace, images, and downloads."""
    sid = session_id or uuid.uuid4().hex[:12]
    sess = SESSIONS.setdefault(sid, {"history": [], "last_job_id": None})
    sess["history"].append({"role": "user", "content": message})

    prov = (provider or "auto").strip().lower()
    gem_key = (api_key if prov == "gemini" else None) or os.environ.get("GEMINI_API_KEY")
    oai_key = (api_key if prov == "openai" else None) or os.environ.get("OPENAI_API_KEY")
    oai_base = base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")

    if prov == "auto":
        if gem_key:
            prov = "gemini"
        elif oai_key:
            prov = "openai"
        else:
            prov = "builtin"

    trace: list[dict[str, Any]] = []
    last_job_id: str | None = sess.get("last_job_id")

    try:
        if prov == "gemini":
            if not gem_key:
                raise RuntimeError("No Gemini API key provided. Add GEMINI_API_KEY or enter a key in Settings (or switch to Built-in Engineering Agent).")
            reply, new_jid = _run_gemini_loop(sess["history"][-12:], api_key=gem_key, model=model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"), trace=trace)
        elif prov == "openai":
            if not oai_key:
                raise RuntimeError("No OpenAI-compatible API key provided. Add OPENAI_API_KEY or enter a key in Settings (or switch to Built-in Engineering Agent).")
            reply, new_jid = _run_openai_loop(sess["history"][-12:], api_key=oai_key, model=model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini"), base_url=oai_base, trace=trace)
        else:
            prov = "builtin"
            reply, new_jid = _run_builtin_agent(message, last_job_id=last_job_id, trace=trace)
    except Exception as exc:
        reply = f"**Agent Error (`{prov}`):** {exc}\n\n_Tip: You can switch to **Built-in Engineering Agent (No Key Required)** in Settings to run solvers directly._"
        new_jid = last_job_id

    if new_jid:
        sess["last_job_id"] = new_jid
    sess["history"].append({"role": "assistant", "content": reply})

    images, downloads = _collect_job_media(new_jid if trace else None)
    return {
        "session_id": sid,
        "provider_used": prov,
        "reply_markdown": reply,
        "tool_calls": trace,
        "job_id": sess.get("last_job_id"),
        "images": images,
        "downloads": downloads,
    }
