"""OpenFOAM CFD engine supporting blockMesh, gmshToFoam (from CAD mesh), checkMesh, and residual parsing."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from . import job_store

COMMON_SOLVERS = [
    "icoFoam",
    "simpleFoam",
    "pimpleFoam",
    "potentialFoam",
    "interFoam",
    "rhoSimpleFoam",
    "rhoPimpleFoam",
    "buoyantSimpleFoam",
    "buoyantPimpleFoam",
    "sonicFoam",
    "laplacianFoam",
    "scalarTransportFoam",
]
COMMON_UTILS = [
    "blockMesh",
    "snappyHexMesh",
    "checkMesh",
    "gmshToFoam",
    "surfaceFeatureExtract",
    "decomposePar",
    "reconstructPar",
    "postProcess",
    "foamToVTK",
    "setFields",
]
ALLOWED_CMDS = set(COMMON_SOLVERS) | set(COMMON_UTILS)


def _openfoam_env() -> dict[str, str]:
    env = os.environ.copy()
    if "WM_PROJECT_DIR" not in env:
        for cand in ("/usr/share/openfoam", "/usr/lib/openfoam/openfoam2312", "/opt/openfoam11"):
            if Path(cand).is_dir():
                env["WM_PROJECT_DIR"] = cand
                env.setdefault("FOAM_ETC", str(Path(cand) / "etc"))
                break
    return env


def get_cfd_info() -> dict[str, Any]:
    solvers = [s for s in COMMON_SOLVERS if shutil.which(s)]
    utils = [u for u in COMMON_UTILS if shutil.which(u)]
    return {
        "solver_suite": "OpenFOAM",
        "installed": bool(solvers),
        "wm_project_dir": _openfoam_env().get("WM_PROJECT_DIR"),
        "available_solvers": solvers,
        "available_utilities": utils,
    }


def parse_checkmesh(text: str) -> dict[str, Any]:
    summary: dict[str, Any] = {"mesh_ok": "Mesh OK." in text}
    for key, pat in (
        ("points", r"points:\s+(\d+)"),
        ("faces", r"faces:\s+(\d+)"),
        ("cells", r"cells:\s+(\d+)"),
    ):
        m = re.search(pat, text)
        if m:
            summary[key] = int(m.group(1))
    m_o = re.search(r"Mesh non-orthogonality Max:\s*([0-9.eE+-]+)\s*average:\s*([0-9.eE+-]+)", text)
    if m_o:
        summary["max_non_orthogonality"] = float(m_o.group(1))
        summary["avg_non_orthogonality"] = float(m_o.group(2))
    m_s = re.search(r"Max skewness\s*=\s*([0-9.eE+-]+)", text)
    if m_s:
        summary["max_skewness"] = float(m_s.group(1))
    return summary


def parse_residuals(text: str) -> dict[str, Any]:
    times: list[float] = []
    courant: list[float] = []
    history: dict[str, list[dict[str, float]]] = {}
    t_cur = 0.0
    re_t = re.compile(r"^Time\s*=\s*([0-9.eE+-]+)")
    re_c = re.compile(r"Courant Number mean:\s*([0-9.eE+-]+)\s*max:\s*([0-9.eE+-]+)")
    re_r = re.compile(
        r"Solving for (\w+),\s*Initial residual\s*=\s*([0-9.eE+-]+),\s*Final residual\s*=\s*([0-9.eE+-]+),\s*No Iterations\s*(\d+)"
    )
    for ln in text.splitlines():
        s = ln.strip()
        mt = re_t.match(s)
        if mt:
            t_cur = float(mt.group(1))
            times.append(t_cur)
            continue
        mc = re_c.search(s)
        if mc:
            courant.append(float(mc.group(2)))
            continue
        mr = re_r.search(s)
        if mr:
            history.setdefault(mr.group(1), []).append(
                {
                    "time": t_cur,
                    "initial": float(mr.group(2)),
                    "final": float(mr.group(3)),
                    "iterations": int(mr.group(4)),
                }
            )
    final_res = {f: vals[-1] for f, vals in history.items() if vals}
    return {
        "num_steps": len(times),
        "last_time": times[-1] if times else None,
        "max_courant": max(courant) if courant else None,
        "final_residuals": final_res,
        "history": {f: vals[-200:] for f, vals in history.items()},
    }


def run_cfd_case(
    files: dict[str, str],
    solver: str = "icoFoam",
    job_id: str | None = None,
    job_name: str = "openfoam_cfd",
    use_job_gmsh_mesh: bool = False,
    commands: list[str] | None = None,
    timeout_seconds: int = 180,
) -> dict[str, Any]:
    """Run an OpenFOAM CFD case inside `jobs/<job_id>/solver/` (supports gmshToFoam from job's CAD mesh)."""
    if solver not in ALLOWED_CMDS:
        raise ValueError(f"Unsupported solver {solver!r}.")

    if job_id is None:
        manifest = job_store.create_job(name=job_name, job_type="cfd")
        job_id = manifest["job_id"]
    job_dir = job_store.resolve_job_dir(job_id)
    case_dir = (job_dir / "solver").resolve()
    case_dir.mkdir(exist_ok=True)

    for rel_path, content in files.items():
        if not rel_path or rel_path.startswith("/") or ".." in rel_path or "\\" in rel_path:
            raise ValueError(f"Invalid case file path: {rel_path!r}")
        dest = (case_dir / rel_path).resolve()
        if case_dir not in dest.parents:
            raise ValueError(f"Path escapes solver dir: {rel_path!r}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")

    # Build command pipeline
    if commands:
        pipeline = list(commands)
    elif use_job_gmsh_mesh:
        pipeline = ["gmshToFoam", "checkMesh", solver]
    else:
        pipeline = ["blockMesh", "checkMesh", solver]

    env = _openfoam_env()
    steps = []
    checkmesh_info = None
    residual_info = None
    overall = "completed"
    t_all = time.monotonic()

    for cmd in pipeline:
        if cmd not in ALLOWED_CMDS:
            raise ValueError(f"Unsupported OpenFOAM command: {cmd!r}")
        if not shutil.which(cmd):
            raise FileNotFoundError(f"OpenFOAM command '{cmd}' not found on PATH.")
        argv = [cmd]
        if cmd == "gmshToFoam":
            msh_file = job_dir / "mesh" / "model.msh"
            if not msh_file.is_file():
                raise FileNotFoundError(f"Missing Gmsh mesh for gmshToFoam: {msh_file}")
            argv.append(str(msh_file))

        t0 = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(
                argv,
                cwd=str(case_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=max(5, min(int(timeout_seconds), 600)),
                check=False,
            )
            rc, out, err = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            rc = -1
            out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""

        dt = round(time.monotonic() - t0, 3)
        (case_dir / f"log.{cmd}").write_text(out + ("\n--- STDERR ---\n" + err if err else ""), encoding="utf-8")
        if cmd == "checkMesh":
            checkmesh_info = parse_checkmesh(out)
        if cmd in COMMON_SOLVERS:
            residual_info = parse_residuals(out)
        steps.append({"command": cmd, "exit_code": rc, "elapsed_seconds": dt, "timed_out": timed_out})
        if timed_out:
            overall = "timeout"
            break
        if rc != 0:
            overall = "failed"
            break

    total_dt = round(time.monotonic() - t_all, 3)
    time_dirs = sorted(
        [d.name for d in case_dir.iterdir() if d.is_dir() and re.match(r"^[0-9]+(\.[0-9]+)?$", d.name)],
        key=float,
    )

    kpis: dict[str, Any] = {"solver": f"OpenFOAM ({solver})", "elapsed_seconds": total_dt}
    if checkmesh_info:
        kpis["mesh_ok"] = checkmesh_info.get("mesh_ok")
        kpis["cells"] = checkmesh_info.get("cells")
    if residual_info:
        kpis["time_steps"] = residual_info.get("num_steps")
        kpis["max_courant"] = residual_info.get("max_courant")
        kpis["final_residuals"] = {k: v["final"] for k, v in residual_info.get("final_residuals", {}).items()}

    result = {
        "job_id": job_id,
        "status": overall,
        "solver": solver,
        "elapsed_seconds": total_dt,
        "time_dirs": time_dirs,
        "checkmesh": checkmesh_info,
        "residuals": {k: v for k, v in (residual_info or {}).items() if k != "history"},
        "steps": steps,
    }
    # Persist full residual history for post-processing plots
    if residual_info:
        import json
        (case_dir / "residuals_history.json").write_text(json.dumps(residual_info, indent=2), encoding="utf-8")

    job_store.update_stage(job_id, "solver", result, overall_status=overall, kpis=kpis)
    return result
