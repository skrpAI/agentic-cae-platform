#!/usr/bin/env python3
"""Unified Phase 1 CAE Platform FastAPI Gateway (sync + async background jobs + OpenAPI docs)."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import gmsh
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from cae_core import (
    agent_orchestrator,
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

WEB_DIR = Path(__file__).resolve().parent / "web"

app = FastAPI(
    title="Agentic CAE Platform",
    version="2.0.0",
    description=(
        "Shareable Agentic CAE Chatbot & Open-Source Simulation API: "
        "Parametric 3D CAD (OpenCASCADE) -> Meshing (Gmsh) -> Morphing (PyGeM) -> "
        "FEA (CalculiX) -> Fatigue (pyLife/Dirlik) & CFD (OpenFOAM) -> Pareto Optimization & PDF Reports."
    ),
)

if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

EXECUTOR = ThreadPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) // 2))


def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.environ.get("CAE_API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")


class CadRequest(BaseModel):
    shape: str = Field(..., description="box | plate | cylinder | pipe")
    params: dict[str, float] = Field(..., description="Dimensions in SI meters")
    job_name: str | None = None
    job_id: str | None = None


class MeshRequest(BaseModel):
    mesh_size: float = Field(default=0.1, gt=0)
    mesh_type: str = Field(default="tet", description="tet | tet2 | shell_quad")
    target_solver: str = Field(default="calculix", description="calculix | openfoam")
    shell_element: str = Field(default="S4", description="S4 | S8R")


class MorphRequest(BaseModel):
    operations: list[dict[str, Any]] = Field(
        ...,
        description="List of morph ops: taper, twist, camber, bend, bulge, scale, ffd, or rbf.",
    )
    clone_to_new_job: bool = Field(default=True, description="Clone baseline job to a new job_id for A/B comparison.")
    new_job_name: str | None = None


class FeaRequest(BaseModel):
    analysis_type: str = Field(default="static", description="static | modal")
    youngs_modulus: float = Field(default=2.0e11, gt=0)
    poissons_ratio: float = Field(default=0.3, ge=0.0, lt=0.5)
    density: float = Field(default=8000.0, gt=0)
    fixed_boundaries: list[str] | None = None
    cload: dict[str, Any] | None = None
    num_modes: int = Field(default=6, ge=1, le=50)
    extra_boundary_lines: list[str] | None = None
    num_threads: int = Field(default=2, ge=1, le=32)
    timeout_seconds: int = Field(default=180, ge=5, le=600)
    run_async: bool = Field(default=False, description="If true, execute in background and poll /jobs/{job_id}.")


class FatigueRequest(BaseModel):
    sd_mpa: float = Field(default=200.0, gt=0, description="Endurance limit stress amplitude at knee ND (MPa).")
    nd_cycles: float = Field(default=1.0e6, gt=0, description="Wöhler knee cycle count ND.")
    k_1: float = Field(default=5.0, gt=0, description="Wöhler S-N slope exponent.")
    uts_mpa: float = Field(default=600.0, gt=0, description="Ultimate tensile strength (MPa).")
    fkm_m: float = Field(default=0.3, ge=0.0, description="FKM mean-stress sensitivity M.")
    equistress_method: str = Field(default="signed_mises", description="signed_mises | mises | abs_max_principal | max_principal | tresca")
    meanstress_method: str = Field(default="fkm_goodman", description="fkm_goodman | goodman | gerber | none")
    miner_rule: str = Field(default="haibach", description="haibach | elementary | original")
    load_ratio_r: float = Field(default=-1.0, description="Stress ratio R = sigma_min / sigma_max (constant amplitude).")
    load_scale: float = Field(default=1.0, gt=0, description="Multiplier applied to FEA stresses.")
    load_history: list[float] | None = Field(default=None, description="Optional variable-amplitude load-scale time series for Rainflow.")
    design_life_cycles: float = Field(default=1.0e6, gt=0)
    stress_unit: str = Field(default="Pa", description="Pa | MPa")


class CfdRequest(BaseModel):
    files: dict[str, str]
    solver: str = Field(default="icoFoam")
    job_id: str | None = None
    job_name: str = Field(default="openfoam_cfd")
    use_job_gmsh_mesh: bool = False
    commands: list[str] | None = None
    timeout_seconds: int = Field(default=180, ge=5, le=600)
    run_async: bool = False


class ArchiveRequest(BaseModel):
    parent_folder_id: str = Field(..., description="Target Google Drive folder ID")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "cpu_count": os.cpu_count() or 1,
        "cad_mesh": {"engine": "Gmsh + OpenCASCADE", "version": getattr(gmsh, "__version__", "installed")},
        "morph": morph_engine.get_morph_info(),
        "fea": fea_engine.get_fea_info(),
        "fatigue": fatigue_engine.get_fatigue_info(),
        "cfd": cfd_engine.get_cfd_info(),
    }


@app.post("/cad", dependencies=[Depends(verify_api_key)])
def create_cad(req: CadRequest) -> dict[str, Any]:
    try:
        return cad_engine.create_parametric_cad(
            shape=req.shape, params=req.params, job_id=req.job_id, job_name=req.job_name
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/jobs/{job_id}/mesh", dependencies=[Depends(verify_api_key)])
def create_mesh(job_id: str, req: MeshRequest) -> dict[str, Any]:
    try:
        return mesh_engine.generate_mesh(
            job_id=job_id,
            mesh_size=req.mesh_size,
            mesh_type=req.mesh_type,
            target_solver=req.target_solver,
            shell_element=req.shell_element,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/jobs/{job_id}/morph", dependencies=[Depends(verify_api_key)])
def morph_mesh(job_id: str, req: MorphRequest) -> dict[str, Any]:
    try:
        return morph_engine.morph_job_mesh(
            job_id=job_id,
            operations=req.operations,
            clone_to_new_job=req.clone_to_new_job,
            new_job_name=req.new_job_name,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/jobs/{job_id}/fatigue", dependencies=[Depends(verify_api_key)])
def solve_fatigue(job_id: str, req: FatigueRequest) -> dict[str, Any]:
    try:
        return fatigue_engine.run_fatigue_on_job(
            job_id=job_id,
            sd_mpa=req.sd_mpa,
            nd_cycles=req.nd_cycles,
            k_1=req.k_1,
            uts_mpa=req.uts_mpa,
            fkm_m=req.fkm_m,
            equistress_method=req.equistress_method,
            meanstress_method=req.meanstress_method,
            miner_rule=req.miner_rule,
            load_ratio_r=req.load_ratio_r,
            load_scale=req.load_scale,
            load_history=req.load_history,
            design_life_cycles=req.design_life_cycles,
            stress_unit=req.stress_unit,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/jobs/{job_id}/fea", dependencies=[Depends(verify_api_key)])
def solve_fea(job_id: str, req: FeaRequest) -> dict[str, Any]:
    def _run() -> dict[str, Any]:
        return fea_engine.run_fea_on_job(
            job_id=job_id,
            analysis_type=req.analysis_type,
            youngs_modulus=req.youngs_modulus,
            poissons_ratio=req.poissons_ratio,
            density=req.density,
            fixed_boundaries=req.fixed_boundaries,
            cload=req.cload,
            num_modes=req.num_modes,
            extra_boundary_lines=req.extra_boundary_lines,
            num_threads=req.num_threads,
            timeout_seconds=req.timeout_seconds,
        )

    if req.run_async:
        job_store.update_stage(job_id, "solver", {"state": "queued"}, overall_status="running")
        EXECUTOR.submit(_run)
        return {"job_id": job_id, "status": "queued", "poll_url": f"/jobs/{job_id}"}
    try:
        return _run()
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/cfd", dependencies=[Depends(verify_api_key)])
def solve_cfd(req: CfdRequest) -> dict[str, Any]:
    job_id = req.job_id
    if job_id is None:
        job_id = job_store.create_job(name=req.job_name, job_type="cfd")["job_id"]

    def _run() -> dict[str, Any]:
        return cfd_engine.run_cfd_case(
            files=req.files,
            solver=req.solver,
            job_id=job_id,
            job_name=req.job_name,
            use_job_gmsh_mesh=req.use_job_gmsh_mesh,
            commands=req.commands,
            timeout_seconds=req.timeout_seconds,
        )

    if req.run_async:
        job_store.update_stage(job_id, "solver", {"state": "queued"}, overall_status="running")
        EXECUTOR.submit(_run)
        return {"job_id": job_id, "status": "queued", "poll_url": f"/jobs/{job_id}"}
    try:
        return _run()
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/jobs/{job_id}/postprocess", dependencies=[Depends(verify_api_key)])
def postprocess(job_id: str) -> dict[str, Any]:
    try:
        return post_engine.generate_job_summary_plot(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/jobs/{job_id}/archive", dependencies=[Depends(verify_api_key)])
def archive(job_id: str, req: ArchiveRequest) -> dict[str, Any]:
    try:
        return post_engine.archive_job_to_gdrive(job_id=job_id, parent_folder_id=req.parent_folder_id)
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/jobs", dependencies=[Depends(verify_api_key)])
def get_jobs(limit: int = Query(default=25, ge=1, le=100)) -> list[dict[str, Any]]:
    return job_store.list_jobs(limit=limit)


@app.get("/jobs/{job_id}", dependencies=[Depends(verify_api_key)])
def get_job(job_id: str) -> dict[str, Any]:
    try:
        return job_store.load_manifest(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/jobs/{job_id}/files", dependencies=[Depends(verify_api_key)])
def get_job_files(job_id: str) -> list[dict[str, Any]]:
    try:
        return job_store.list_job_files(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/jobs/{job_id}/files/{rel_path:path}", dependencies=[Depends(verify_api_key)])
def read_file(job_id: str, rel_path: str, max_chars: int = Query(default=25000, ge=100, le=200000)) -> dict[str, Any]:
    try:
        return job_store.read_job_file(job_id=job_id, rel_path=rel_path, max_chars=max_chars)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/jobs/{job_id}/download/{rel_path:path}")
def download_job_file(job_id: str, rel_path: str) -> FileResponse:
    """Serve binary simulation artifacts (PNG plots, PDF reports, STEP/STL CAD, JSON) directly."""
    try:
        target = job_store.safe_job_path(job_id, rel_path)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"Artifact '{rel_path}' not found.")
    return FileResponse(path=str(target), filename=target.name)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)
    session_id: str | None = None
    provider: str = Field(default="auto", description="auto | builtin | gemini | openai")
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None


class BracketOptRequest(BaseModel):
    load_kg: float = Field(default=400.0, gt=0)
    min_freq_hz: float = Field(default=500.0, ge=0)
    min_life_cycles: float = Field(default=500_000.0, ge=0)
    max_weight_kg: float = Field(default=0.75, gt=0)
    max_cost_usd: float = Field(default=4.00, gt=0)
    material: str = Field(default="HSLA_420_Steel", description="HSLA_420_Steel | Al_6061_T6 | SS_304")
    rv_fmax_hz: float = Field(default=1000.0, gt=0)
    n_candidates: int = Field(default=6, ge=4, le=12)
    job_name: str = Field(default="l_bracket_opt")


@app.get("/", include_in_schema=False)
def serve_chatbot_ui() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Web UI not found.")
    return FileResponse(path=str(index_path))


@app.get("/api/tools")
def list_agent_tools() -> dict[str, Any]:
    return {"platform": "Agentic CAE Platform", "tools": agent_orchestrator.TOOL_SPECS}


@app.post("/api/chat", dependencies=[Depends(verify_api_key)])
def chat_endpoint(req: ChatRequest) -> dict[str, Any]:
    return agent_orchestrator.handle_chat_turn(
        message=req.message,
        session_id=req.session_id,
        provider=req.provider,
        model=req.model,
        api_key=req.api_key,
        base_url=req.base_url,
    )


@app.post("/api/optimize/l-bracket", dependencies=[Depends(verify_api_key)])
def optimize_l_bracket(req: BracketOptRequest) -> dict[str, Any]:
    try:
        return optimizer_engine.run_l_bracket_optimization(
            load_kg=req.load_kg,
            min_freq_hz=req.min_freq_hz,
            min_life_cycles=req.min_life_cycles,
            max_weight_kg=req.max_weight_kg,
            max_cost_usd=req.max_cost_usd,
            material=req.material,
            rv_fmax_hz=req.rv_fmax_hz,
            n_candidates=req.n_candidates,
            job_name=req.job_name,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/jobs/{job_id}/report", dependencies=[Depends(verify_api_key)])
def generate_report(job_id: str) -> dict[str, Any]:
    try:
        return report_engine.generate_job_report_pdf(job_id=job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

