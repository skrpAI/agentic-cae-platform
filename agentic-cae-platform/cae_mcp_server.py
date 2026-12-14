#!/usr/bin/env python3
"""Unified Phase 1 CAE Platform MCP Server (CAD + Gmsh + CalculiX FEA + OpenFOAM CFD + Post + Drive Archive)."""

from __future__ import annotations

import argparse
import os
from typing import Any

import gmsh

from cae_core import (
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

try:
    from mcp.server.mcpserver import MCPServer as _BaseMCPServer

    _IS_MCP_V2 = True
except ImportError:  # pragma: no cover
    from mcp.server.fastmcp import FastMCP as _BaseMCPServer  # type: ignore[no-redef]

    _IS_MCP_V2 = False


mcp = _BaseMCPServer(
    name="agentic-cae-platform",
    instructions=(
        "Unified Open-Source CAE Platform supporting end-to-end engineering simulations: "
        "1) `create_parametric_cad` (OpenCASCADE STEP/STL with named boundaries), "
        "2) `generate_mesh` (Gmsh shell/tet meshing preserving boundary names for CalculiX or OpenFOAM), "
        "3) `morph_geometry` (PyGeM FFD/RBF + semantic taper/twist/camber/bend/bulge/scale morphing), "
        "4) `run_fea` / `run_raw_calculix` (CalculiX static & modal FEA), "
        "5) `run_fatigue` (pyLife S-N/Wöhler, FKM Goodman/Gerber, Rainflow + Palmgren-Miner damage), "
        "6) `run_cfd` (OpenFOAM CFD with blockMesh or gmshToFoam), "
        "7) `postprocess_job` & `archive_job_to_gdrive`."
    ),
)


@mcp.tool()
def get_platform_info() -> dict[str, Any]:
    """Return platform capabilities, installed CAD/mesh/morph/FEA/fatigue/CFD solver versions, and CPU count."""
    return {
        "platform": "Phase 1 Unified Open-Source CAE Platform",
        "cpu_count": os.cpu_count() or 1,
        "jobs_root": str(job_store.JOBS_ROOT),
        "cad_mesh": {"engine": "Gmsh + OpenCASCADE", "version": getattr(gmsh, "__version__", "installed")},
        "morph": morph_engine.get_morph_info(),
        "fea": fea_engine.get_fea_info(),
        "fatigue": fatigue_engine.get_fatigue_info(),
        "cfd": cfd_engine.get_cfd_info(),
    }


@mcp.tool()
def create_parametric_cad(
    shape: str,
    params: dict[str, float],
    job_name: str | None = None,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Create a 3D parametric CAD model (.step & .stl) with named boundaries.

    Args:
        shape: One of 'box', 'plate', 'cylinder', 'pipe'.
        params: Dimension dict in SI meters (e.g. {'lx': 10, 'ly': 5, 'thickness': 0.05} for plate,
            {'lx': 1.0, 'ly': 0.2, 'lz': 0.1} for box, {'radius': 0.05, 'length': 1.0} for cylinder).
        job_name: Optional short job label.
        job_id: Optional existing job_id to attach CAD to.
    """
    return cad_engine.create_parametric_cad(shape=shape, params=params, job_id=job_id, job_name=job_name)


@mcp.tool()
def generate_mesh(
    job_id: str,
    mesh_size: float = 0.1,
    mesh_type: str = "tet",
    target_solver: str = "calculix",
    shell_element: str = "S4",
) -> dict[str, Any]:
    """Mesh a job's CAD model with Gmsh, propagating named CAD boundaries to CalculiX or OpenFOAM.

    Args:
        job_id: Job ID created by `create_parametric_cad`.
        mesh_size: Target element size in meters.
        mesh_type: 'tet' (C3D4), 'tet2' (C3D10), or 'shell_quad' (structured 2D quads for plates).
        target_solver: 'calculix' or 'openfoam' (writes Gmsh MSH 2.2 ASCII for gmshToFoam).
        shell_element: 'S4' or 'S8R' when mesh_type='shell_quad'.
    """
    return mesh_engine.generate_mesh(
        job_id=job_id,
        mesh_size=mesh_size,
        mesh_type=mesh_type,
        target_solver=target_solver,
        shell_element=shell_element,
    )


@mcp.tool()
def morph_geometry(
    job_id: str,
    operations: list[dict[str, Any]],
    clone_to_new_job: bool = True,
    new_job_name: str | None = None,
) -> dict[str, Any]:
    """Morph a job's mesh using PyGeM (FFD/RBF) or semantic ops without re-meshing or losing named boundaries.

    Args:
        job_id: Baseline meshed job ID.
        operations: Ordered list of morph operations, e.g.:
            - {'type': 'taper', 'axis': 'x', 'scale_y': [1.0, 0.7]}
            - {'type': 'twist', 'axis': 'x', 'angle_deg': 15.0}
            - {'type': 'camber', 'axis': 'x', 'deflect_axis': 'z', 'amplitude': 0.2}
            - {'type': 'bend', 'axis': 'x', 'deflect_axis': 'z', 'amplitude': 0.2}
            - {'type': 'bulge', 'axis': 'z', 'center': 0.5, 'sigma': 0.2, 'factor': 0.35}
            - {'type': 'scale', 'sx': 1.2, 'sy': 1.0, 'sz': 1.0}
            - {'type': 'ffd', 'n_control_points': [3, 3, 2], 'control_point_displacements': [{'index': [2, 1, 1], 'dz': 0.2}]}
            - {'type': 'rbf', 'original_control_points': [[...]], 'deformed_control_points': [[...]]}
        clone_to_new_job: Clone baseline job into a new job_id for clean A/B FEA/CFD comparison (default True).
        new_job_name: Optional label for the cloned morphed job.
    """
    return morph_engine.morph_job_mesh(
        job_id=job_id,
        operations=operations,
        clone_to_new_job=clone_to_new_job,
        new_job_name=new_job_name,
    )


@mcp.tool()
def run_fea(
    job_id: str,
    analysis_type: str = "static",
    youngs_modulus: float = 2.0e11,
    poissons_ratio: float = 0.3,
    density: float = 8000.0,
    fixed_boundaries: list[str] | None = None,
    cload: dict[str, Any] | None = None,
    num_modes: int = 6,
    extra_boundary_lines: list[str] | None = None,
    num_threads: int = 2,
    timeout_seconds: int = 180,
) -> dict[str, Any]:
    """Run CalculiX FEA ('static' or 'modal') on a meshed job using its named CAD boundaries."""
    return fea_engine.run_fea_on_job(
        job_id=job_id,
        analysis_type=analysis_type,
        youngs_modulus=youngs_modulus,
        poissons_ratio=poissons_ratio,
        density=density,
        fixed_boundaries=fixed_boundaries,
        cload=cload,
        num_modes=num_modes,
        extra_boundary_lines=extra_boundary_lines,
        num_threads=num_threads,
        timeout_seconds=timeout_seconds,
    )


@mcp.tool()
def run_raw_calculix(
    inp_content: str,
    job_name: str = "calculix_raw",
    num_threads: int = 2,
    timeout_seconds: int = 180,
) -> dict[str, Any]:
    """Run an arbitrary custom CalculiX .inp input deck."""
    return fea_engine.run_raw_calculix(
        inp_content=inp_content,
        job_name=job_name,
        num_threads=num_threads,
        timeout_seconds=timeout_seconds,
    )


@mcp.tool()
def run_fatigue(
    job_id: str,
    sd_mpa: float = 200.0,
    nd_cycles: float = 1.0e6,
    k_1: float = 5.0,
    uts_mpa: float = 600.0,
    fkm_m: float = 0.3,
    equistress_method: str = "signed_mises",
    meanstress_method: str = "fkm_goodman",
    miner_rule: str = "haibach",
    load_ratio_r: float = -1.0,
    load_scale: float = 1.0,
    load_history: list[float] | None = None,
    design_life_cycles: float = 1.0e6,
    stress_unit: str = "Pa",
) -> dict[str, Any]:
    """Run pyLife stress-life fatigue analysis directly on a completed CalculiX static FEA job (.frd).

    Computes per-node equivalent stress (`signed_mises`, `mises`, `abs_max_principal`, `tresca`),
    mean-stress correction (`fkm_goodman`, `goodman`, `gerber`, `none`), Wöhler S-N life &
    Palmgren-Miner damage (constant-amplitude R-ratio or variable-amplitude Rainflow `load_history`),
    critical hotspot KPIs, and a 3D life + S-N curve plot (`post/fatigue_summary.png`).
    """
    return fatigue_engine.run_fatigue_on_job(
        job_id=job_id,
        sd_mpa=sd_mpa,
        nd_cycles=nd_cycles,
        k_1=k_1,
        uts_mpa=uts_mpa,
        fkm_m=fkm_m,
        equistress_method=equistress_method,
        meanstress_method=meanstress_method,
        miner_rule=miner_rule,
        load_ratio_r=load_ratio_r,
        load_scale=load_scale,
        load_history=load_history,
        design_life_cycles=design_life_cycles,
        stress_unit=stress_unit,
    )


@mcp.tool()
def run_cfd(
    files: dict[str, str],
    solver: str = "icoFoam",
    job_id: str | None = None,
    job_name: str = "openfoam_cfd",
    use_job_gmsh_mesh: bool = False,
    commands: list[str] | None = None,
    timeout_seconds: int = 180,
) -> dict[str, Any]:
    """Run an OpenFOAM CFD simulation (supports blockMesh or gmshToFoam from an existing job's CAD mesh)."""
    return cfd_engine.run_cfd_case(
        files=files,
        solver=solver,
        job_id=job_id,
        job_name=job_name,
        use_job_gmsh_mesh=use_job_gmsh_mesh,
        commands=commands,
        timeout_seconds=timeout_seconds,
    )


@mcp.tool()
def postprocess_job(job_id: str) -> dict[str, Any]:
    """Generate automated engineering summary plots (residuals, modal frequencies, or KPIs) for a job."""
    return post_engine.generate_job_summary_plot(job_id)


@mcp.tool()
def run_l_bracket_optimization(
    load_kg: float = 400.0,
    min_freq_hz: float = 500.0,
    min_life_cycles: float = 500_000.0,
    max_weight_kg: float = 0.75,
    max_cost_usd: float = 4.00,
    material: str = "HSLA_420_Steel",
    rv_fmax_hz: float = 1000.0,
    n_candidates: int = 6,
    job_name: str = "l_bracket_opt",
) -> dict[str, Any]:
    """Run an end-to-end 3D L-bracket multi-objective Pareto optimization (Gmsh + PyGeM + CalculiX + Dirlik/pyLife + PDF)."""
    return optimizer_engine.run_l_bracket_optimization(
        load_kg=load_kg,
        min_freq_hz=min_freq_hz,
        min_life_cycles=min_life_cycles,
        max_weight_kg=max_weight_kg,
        max_cost_usd=max_cost_usd,
        material=material,
        rv_fmax_hz=rv_fmax_hz,
        n_candidates=n_candidates,
        job_name=job_name,
    )


@mcp.tool()
def generate_report_pdf(job_id: str) -> dict[str, Any]:
    """Generate a publication-grade PDF engineering report for a completed CAE job."""
    return report_engine.generate_job_report_pdf(job_id=job_id)


@mcp.tool()
def archive_job_to_gdrive(job_id: str, parent_folder_id: str) -> dict[str, Any]:
    """Upload a completed job's manifest, CAD, solver logs, and plots to a Google Drive folder."""
    return post_engine.archive_job_to_gdrive(job_id=job_id, parent_folder_id=parent_folder_id)


@mcp.tool()
def list_jobs(limit: int = 25) -> list[dict[str, Any]]:
    """List recent CAE jobs with their status, stages, and KPIs."""
    return job_store.list_jobs(limit=limit)


@mcp.tool()
def get_job_manifest(job_id: str) -> dict[str, Any]:
    """Return the full standardized `job.json` manifest for a job."""
    return job_store.load_manifest(job_id)


@mcp.tool()
def list_job_files(job_id: str) -> list[dict[str, Any]]:
    """List all files produced inside a job directory."""
    return job_store.list_job_files(job_id)


@mcp.tool()
def read_job_file(job_id: str, rel_path: str, max_chars: int = 25000) -> dict[str, Any]:
    """Read a text file inside a job directory (e.g., 'solver/fea_modal.dat' or 'solver/log.icoFoam')."""
    return job_store.read_job_file(job_id=job_id, rel_path=rel_path, max_chars=max_chars)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Phase 1 CAE Platform MCP Server")
    parser.add_argument("--transport", choices=["stdio", "streamable-http", "sse"], default="stdio")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--stateless", action="store_true")
    args = parser.parse_args()

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    elif args.transport == "streamable-http":
        if _IS_MCP_V2:
            mcp.run(transport="streamable-http", host=args.host, port=args.port, stateless_http=args.stateless)
        else:  # pragma: no cover
            mcp.settings.host = args.host
            mcp.settings.port = args.port
            mcp.run(transport="streamable-http")
    else:
        if _IS_MCP_V2:
            mcp.run(transport="sse", host=args.host, port=args.port)
        else:  # pragma: no cover
            mcp.settings.host = args.host
            mcp.settings.port = args.port
            mcp.run(transport="sse")


if __name__ == "__main__":
    main()
