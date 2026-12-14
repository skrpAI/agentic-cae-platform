"""CalculiX (ccx) FEA engine with automatic named-boundary deck assembly and result parsing."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from . import job_store


def find_ccx_binary() -> str:
    env_bin = os.environ.get("CALCULIX_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for cand in ("ccx", "ccx_2.24", "ccx_2.21"):
        found = shutil.which(cand)
        if found:
            return found
    raise FileNotFoundError("CalculiX (`ccx`) not found on PATH or CALCULIX_BIN.")


def get_fea_info() -> dict[str, Any]:
    ccx = find_ccx_binary()
    proc = subprocess.run([ccx, "-v"], capture_output=True, text=True, timeout=10, check=False)
    return {
        "solver": "CalculiX",
        "binary": ccx,
        "version": (proc.stdout + " " + proc.stderr).strip(),
    }


def validate_inp(inp_content: str) -> dict[str, Any]:
    errors, warnings = [], []
    if not inp_content or not inp_content.strip():
        return {"valid": False, "errors": ["Empty .inp deck."], "warnings": []}
    keywords = [
        ln.strip().split(",")[0].strip().upper()
        for ln in inp_content.splitlines()
        if ln.strip().startswith("*") and not ln.strip().startswith("**")
    ]
    if "*NODE" not in keywords and "*INCLUDE" not in keywords:
        errors.append("Missing *NODE card.")
    if "*ELEMENT" not in keywords and "*INCLUDE" not in keywords:
        errors.append("Missing *ELEMENT card.")
    if keywords.count("*STEP") == 0:
        errors.append("Missing *STEP card.")
    if keywords.count("*STEP") != keywords.count("*END STEP"):
        errors.append("Unbalanced *STEP / *END STEP cards.")
    if "*BOUNDARY" not in keywords:
        warnings.append("No *BOUNDARY card detected.")
    return {"valid": len(errors) == 0, "errors": errors, "warnings": warnings}


def parse_modal_dat(dat_text: str) -> list[dict[str, Any]]:
    modes: list[dict[str, Any]] = []
    in_eig = False
    for raw in dat_text.splitlines():
        if "E I G E N V A L U E   O U T P U T" in raw:
            in_eig = True
            continue
        if "P A R T I C I P A T I O N" in raw:
            in_eig = False
            continue
        if in_eig:
            parts = raw.split()
            if len(parts) >= 4 and parts[0].isdigit():
                modes.append(
                    {
                        "mode": int(parts[0]),
                        "eigenvalue": float(parts[1]),
                        "omega_rad_s": float(parts[2]),
                        "freq_hz": float(parts[3]),
                    }
                )
    return modes


def parse_frd_summary(frd_path: Path) -> dict[str, Any]:
    """Summarize min/max DISP magnitude and STRESS von Mises from an ASCII .frd file."""
    fields: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    in_nodes = False
    node_count = 0

    with frd_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            if raw.startswith("    2C"):
                in_nodes = True
                continue
            if in_nodes:
                if raw.startswith(" -3"):
                    in_nodes = False
                elif raw.startswith(" -1"):
                    node_count += 1
                continue
            if raw.startswith(" -4"):
                parts = raw[3:].split()
                current = {
                    "name": parts[0] if parts else "UNKNOWN",
                    "components": [],
                    "max_magnitude": None,
                    "max_von_mises": None,
                }
                fields.append(current)
                continue
            if current is None:
                continue
            if raw.startswith(" -5"):
                parts = raw[3:].split()
                if parts and parts[0] != "ALL":
                    current["components"].append(parts[0])
                continue
            if raw.startswith(" -3"):
                current = None
                continue
            if raw.startswith(" -1"):
                comps = current["components"]
                vals: list[float] = []
                offset = 13
                for _ in range(len(comps)):
                    chunk = raw[offset : offset + 12].strip()
                    offset += 12
                    if not chunk:
                        break
                    try:
                        vals.append(float(chunk))
                    except ValueError:
                        break
                if len(vals) >= 3 and current["name"] == "DISP":
                    mag = math.sqrt(vals[0] ** 2 + vals[1] ** 2 + vals[2] ** 2)
                    if current["max_magnitude"] is None or mag > current["max_magnitude"]:
                        current["max_magnitude"] = mag
                if len(vals) >= 6 and current["name"] == "STRESS":
                    sxx, syy, szz, sxy, syz, szx = vals[:6]
                    vm = math.sqrt(
                        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2 + 6.0 * (sxy**2 + syz**2 + szx**2))
                    )
                    if current["max_von_mises"] is None or vm > current["max_von_mises"]:
                        current["max_von_mises"] = vm

    return {"mesh_nodes": node_count, "fields": fields}


def _execute_ccx(job_id: str, inp_content: str, stem: str, num_threads: int, timeout_seconds: int) -> dict[str, Any]:
    ccx = find_ccx_binary()
    job_dir = job_store.resolve_job_dir(job_id)
    solver_dir = job_dir / "solver"
    solver_dir.mkdir(exist_ok=True)

    inp_path = solver_dir / f"{stem}.inp"
    inp_path.write_text(inp_content, encoding="utf-8")

    env = os.environ.copy()
    threads = max(1, min(int(num_threads), os.cpu_count() or 2))
    env["OMP_NUM_THREADS"] = str(threads)

    t0 = time.monotonic()
    timed_out = False
    try:
        proc = subprocess.run(
            [ccx, "-i", stem],
            cwd=str(solver_dir),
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
    (solver_dir / f"{stem}.stdout.log").write_text(out, encoding="utf-8")

    dat_path = solver_dir / f"{stem}.dat"
    frd_path = solver_dir / f"{stem}.frd"
    dat_text = dat_path.read_text(encoding="utf-8", errors="replace") if dat_path.is_file() else ""
    modes = parse_modal_dat(dat_text)
    frd_summary = parse_frd_summary(frd_path) if frd_path.is_file() else None

    m_eq = re.search(r"number of equations\s*\n\s*(\d+)", out, re.IGNORECASE)
    equations = int(m_eq.group(1)) if m_eq else None

    has_err = timed_out or rc != 0 or "*ERROR" in out.upper()
    status = "timeout" if timed_out else ("failed" if has_err else "completed")

    kpis: dict[str, Any] = {"solver": "CalculiX", "elapsed_seconds": dt, "equations": equations}
    if modes:
        kpis["fundamental_freq_hz"] = modes[0]["freq_hz"]
        kpis["num_modes"] = len(modes)
    if frd_summary:
        for fld in frd_summary["fields"]:
            if fld["name"] == "DISP" and fld["max_magnitude"] is not None:
                kpis["max_displacement_m"] = round(fld["max_magnitude"], 8)
            if fld["name"] == "STRESS" and fld["max_von_mises"] is not None:
                kpis["max_von_mises_pa"] = round(fld["max_von_mises"], 2)

    result = {
        "job_id": job_id,
        "status": status,
        "exit_code": rc,
        "elapsed_seconds": dt,
        "equations": equations,
        "modes": modes,
        "frd_summary": frd_summary,
        "inp_file": str(inp_path.relative_to(job_dir)),
        "dat_file": str(dat_path.relative_to(job_dir)) if dat_path.is_file() else None,
        "frd_file": str(frd_path.relative_to(job_dir)) if frd_path.is_file() else None,
        "stdout_tail": out[-6000:] if len(out) > 6000 else out,
        "stderr_tail": err[-2000:] if len(err) > 2000 else err,
    }
    job_store.update_stage(job_id, "solver", result, overall_status=status, kpis=kpis)
    return result


def run_fea_on_job(
    job_id: str,
    analysis_type: str = "static",
    youngs_modulus: float = 2.0e11,
    poissons_ratio: float = 0.3,
    density: float = 8000.0,
    fixed_boundaries: list[str] | None = None,
    cload: dict[str, Any] | None = None,
    num_modes: int = 6,
    shell_thickness: float | None = None,
    extra_boundary_lines: list[str] | None = None,
    num_threads: int = 2,
    timeout_seconds: int = 180,
) -> dict[str, Any]:
    """Assemble and solve a CalculiX FEA deck directly from a job's generated mesh and named boundaries.

    Args:
        job_id: Existing job ID with `mesh/model_mesh.inc`.
        analysis_type: 'static' or 'modal'.
        fixed_boundaries: Named CAD boundary sets to clamp (e.g., ['X_MIN']).
        cload: For static analysis: {'boundary': 'X_MAX', 'dof': 3, 'total_force': -1000.0} (distributed evenly across nodes).
        num_modes: Number of modes to extract when analysis_type='modal'.
    """
    job_dir = job_store.resolve_job_dir(job_id)
    mesh_meta = json.loads((job_dir / "mesh" / "mesh_meta.json").read_text(encoding="utf-8"))
    cad_meta = json.loads((job_dir / "cad" / "cad_meta.json").read_text(encoding="utf-8"))
    mesh_inc = (job_dir / mesh_meta["calculix_inc_file"]).read_text(encoding="utf-8")

    is_shell = mesh_meta["mesh_type"] == "shell_quad"
    thickness = shell_thickness or cad_meta.get("stats", {}).get("thickness", 0.05)
    fixed = fixed_boundaries or ["X_MIN"]

    lines = [
        "*HEADING",
        f"Phase1 CAE Platform FEA ({analysis_type}) - {job_id}",
        mesh_inc.rstrip(),
        "*MATERIAL, NAME=MAT1",
        "*ELASTIC",
        f"{youngs_modulus:.6e}, {poissons_ratio}",
        "*DENSITY",
        f"{density}",
    ]
    if is_shell:
        lines += ["*SHELL SECTION, ELSET=EALL, MATERIAL=MAT1", f"{thickness}"]
    else:
        lines += ["*SOLID SECTION, ELSET=EALL, MATERIAL=MAT1"]

    lines.append("*BOUNDARY")
    max_dof = 6 if is_shell else 3
    for bname in fixed:
        lines.append(f"{bname}, 1, {max_dof}")
    if extra_boundary_lines:
        lines.extend(extra_boundary_lines)

    lines.append("*STEP")
    if analysis_type == "modal":
        lines += ["*FREQUENCY, SOLVER=SPOOLES", f"{num_modes}", "*NODE FILE", "U"]
    elif analysis_type == "static":
        lines.append("*STATIC")
        if cload:
            bname = cload["boundary"]
            dof = int(cload.get("dof", 3))
            total_f = float(cload.get("total_force", -1000.0))
            n_nodes = max(1, int(mesh_meta["boundary_node_counts"].get(bname, 1)))
            per_node = total_f / n_nodes
            lines += ["*CLOAD", f"{bname}, {dof}, {per_node:.6e}"]
        lines += ["*NODE FILE", "U", "*EL FILE", "S"]
    else:
        raise ValueError(f"Unsupported analysis_type {analysis_type!r}. Use 'static' or 'modal'.")
    lines.append("*END STEP")

    return _execute_ccx(job_id, "\n".join(lines) + "\n", stem=f"fea_{analysis_type}", num_threads=num_threads, timeout_seconds=timeout_seconds)


def run_raw_calculix(
    inp_content: str,
    job_name: str = "calculix_raw",
    num_threads: int = 2,
    timeout_seconds: int = 180,
) -> dict[str, Any]:
    """Run an arbitrary user-supplied CalculiX .inp deck inside a new standardized job."""
    manifest = job_store.create_job(name=job_name, job_type="fea_raw")
    return _execute_ccx(manifest["job_id"], inp_content, stem="model", num_threads=num_threads, timeout_seconds=timeout_seconds)
