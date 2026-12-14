"""PyGeM-powered CAD & mesh morphing engine (FFD, RBF, and text-friendly semantic deformations).

Deforms CalculiX (`mesh/model_mesh.inc`) and OpenFOAM/Gmsh (`mesh/model.msh` MSH 2.2 ASCII)
meshes in-place while preserving 100% of element connectivity and named CAD boundary sets
(`X_MIN`, `X_MAX`, `INLET`, `OUTLET`, `WALL`, etc.).
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import job_store

AXIS_IDX = {"x": 0, "y": 1, "z": 2}
SUPPORTED_OPS = ("taper", "twist", "camber", "bend", "bulge", "scale", "ffd", "rbf")


def get_morph_info() -> dict[str, Any]:
    try:
        import pygem
        pygem_ver = getattr(pygem, "__version__", "installed")
        pygem_ok = True
    except ImportError:
        pygem_ver = None
        pygem_ok = False
    return {
        "engine": "PyGeM (FFD / RBF) + Semantic CAE Morphers",
        "pygem_installed": pygem_ok,
        "pygem_version": pygem_ver,
        "supported_operations": list(SUPPORTED_OPS),
    }


def _apply_single_op(pts: np.ndarray, op: dict[str, Any]) -> np.ndarray:
    """Apply a single morphing operation to an (N, 3) float64 point array."""
    op_type = str(op.get("type", "")).strip().lower()
    if op_type not in SUPPORTED_OPS:
        raise ValueError(f"Unsupported morph operation {op_type!r}. Supported: {SUPPORTED_OPS}")

    p = pts.astype(np.float64, copy=True)
    mins = p.min(axis=0)
    maxs = p.max(axis=0)
    spans = np.maximum(maxs - mins, 1e-12)
    centers = 0.5 * (mins + maxs)

    if op_type == "ffd":
        from pygem import FFD

        n_ctrl = [int(v) for v in op.get("n_control_points", [3, 3, 3])]
        ffd = FFD(n_control_points=n_ctrl)
        pad = float(op.get("box_padding", 1e-4))
        ffd.box_origin = mins - pad
        ffd.box_length = spans + 2.0 * pad
        for move in op.get("control_point_displacements", []):
            i, j, k = [int(idx) for idx in move["index"]]
            if "dx" in move:
                ffd.array_mu_x[i, j, k] = float(move["dx"]) / ffd.box_length[0]
            if "dy" in move:
                ffd.array_mu_y[i, j, k] = float(move["dy"]) / ffd.box_length[1]
            if "dz" in move:
                ffd.array_mu_z[i, j, k] = float(move["dz"]) / ffd.box_length[2]
        return np.asarray(ffd(p), dtype=np.float64)

    if op_type == "rbf":
        from pygem import RBF

        orig = np.asarray(op["original_control_points"], dtype=np.float64)
        deformed = np.asarray(op["deformed_control_points"], dtype=np.float64)
        basis = str(op.get("basis", "gaussian_spline"))
        radius = float(op.get("radius", float(np.linalg.norm(spans)) * 0.5))
        try:
            rbf = RBF(
                original_control_points=orig,
                deformed_control_points=deformed,
                func=basis,
                radius=radius,
            )
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "PyGeM RBF matrix is singular: provide at least 4 non-coplanar 3D control points "
                "(spanning X, Y, and Z) with no duplicate coordinates."
            ) from exc
        return np.asarray(rbf(p), dtype=np.float64)

    if op_type == "scale":
        anchor = str(op.get("anchor", "min")).lower()
        ref = mins if anchor == "min" else centers
        s = np.array([float(op.get("sx", 1.0)), float(op.get("sy", 1.0)), float(op.get("sz", 1.0))])
        return ref + (p - ref) * s

    if op_type == "taper":
        # Linearly scale transverse axes along primary axis (e.g. taper tip width by 30%)
        ax = AXIS_IDX[str(op.get("axis", "x")).lower()]
        t = (p[:, ax] - mins[ax]) / spans[ax]
        for key, dim in (("scale_x", 0), ("scale_y", 1), ("scale_z", 2)):
            if key in op and dim != ax:
                s0, s1 = [float(v) for v in op[key]]
                factor = s0 + (s1 - s0) * t
                anchor = str(op.get("anchor", "center")).lower()
                c = mins[dim] if anchor == "min" else (maxs[dim] if anchor == "max" else centers[dim])
                p[:, dim] = c + (p[:, dim] - c) * factor
        return p

    if op_type == "twist":
        # Rotate cross-section linearly along primary axis by angle_deg (0 at start -> angle_deg at end)
        ax = AXIS_IDX[str(op.get("axis", "x")).lower()]
        angle_rad = math.radians(float(op.get("angle_deg", 10.0)))
        t = (p[:, ax] - mins[ax]) / spans[ax]
        theta = angle_rad * t
        other = [d for d in (0, 1, 2) if d != ax]
        u_idx, v_idx = other[0], other[1]
        u = p[:, u_idx] - centers[u_idx]
        v = p[:, v_idx] - centers[v_idx]
        ct, st = np.cos(theta), np.sin(theta)
        p[:, u_idx] = centers[u_idx] + u * ct - v * st
        p[:, v_idx] = centers[v_idx] + u * st + v * ct
        return p

    if op_type in ("camber", "bend"):
        # Smooth out-of-plane deflection along axis: camber = sin(pi*t), bend = t^2 (cantilever-safe at t=0)
        ax = AXIS_IDX[str(op.get("axis", "x")).lower()]
        deflect_ax = AXIS_IDX[str(op.get("deflect_axis", "z")).lower()]
        amp = float(op.get("amplitude", 0.1))
        t = (p[:, ax] - mins[ax]) / spans[ax]
        profile = np.sin(np.pi * t) if op_type == "camber" else (t**2)
        p[:, deflect_ax] = p[:, deflect_ax] + amp * profile
        return p

    if op_type == "bulge":
        # Smooth radial/transverse Gaussian expansion/contraction along primary axis (e.g. pipe diffuser/nozzle)
        ax = AXIS_IDX[str(op.get("axis", "z")).lower()]
        c_norm = float(op.get("center", 0.5))
        sigma = max(1e-3, float(op.get("sigma", 0.2)))
        factor = float(op.get("factor", 0.25))  # +0.25 = +25% outward bulge, -0.25 = 25% necking
        t = (p[:, ax] - mins[ax]) / spans[ax]
        # Pin exact ends (t=0, t=1) to zero so inlet/outlet patches remain unchanged if desired
        pin_ends = bool(op.get("pin_ends", True))
        env = np.exp(-0.5 * ((t - c_norm) / sigma) ** 2)
        if pin_ends:
            env = env * np.sin(np.pi * np.clip(t, 0.0, 1.0))
        scale = 1.0 + factor * env
        for d in (0, 1, 2):
            if d != ax:
                p[:, d] = centers[d] + (p[:, d] - centers[d]) * scale
        return p

    return p


def apply_morph_operations(pts: np.ndarray, operations: list[dict[str, Any]]) -> np.ndarray:
    """Apply a sequence of morphing operations to an (N, 3) coordinate array."""
    out = pts.astype(np.float64, copy=True)
    for op in operations:
        out = _apply_single_op(out, op)
    if not np.all(np.isfinite(out)):
        raise ValueError("Morph produced non-finite (NaN/Inf) coordinates.")
    return out


def _morph_calculix_inc(inc_path: Path, operations: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Morph *NODE coordinates inside a CalculiX mesh include file in-place."""
    lines = inc_path.read_text(encoding="utf-8").splitlines()
    node_line_indices: list[int] = []
    node_ids: list[str] = []
    coords: list[tuple[float, float, float]] = []

    in_nodes = False
    for idx, raw in enumerate(lines):
        s = raw.strip()
        if s.startswith("*") and not s.startswith("**"):
            in_nodes = s.upper().startswith("*NODE")
            continue
        if in_nodes and s and not s.startswith("**"):
            parts = [x.strip() for x in s.split(",")]
            if len(parts) >= 4:
                node_line_indices.append(idx)
                node_ids.append(parts[0])
                coords.append((float(parts[1]), float(parts[2]), float(parts[3])))

    if not coords:
        raise ValueError(f"No *NODE entries found in {inc_path}")

    pts_before = np.array(coords, dtype=np.float64)
    pts_after = apply_morph_operations(pts_before, operations)

    for line_idx, nid, (x, y, z) in zip(node_line_indices, node_ids, pts_after):
        lines[line_idx] = f"{nid}, {x:.6f}, {y:.6f}, {z:.6f}"

    inc_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pts_before, pts_after


def _morph_gmsh_msh2(msh_path: Path, operations: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Morph $Nodes coordinates inside a Gmsh MSH 2.2 ASCII file in-place (preserving PhysicalNames/Elements)."""
    lines = msh_path.read_text(encoding="utf-8", errors="replace").splitlines()
    start_idx = None
    end_idx = None
    for idx, raw in enumerate(lines):
        if raw.strip() == "$Nodes":
            start_idx = idx
        elif raw.strip() == "$EndNodes" and start_idx is not None:
            end_idx = idx
            break
    if start_idx is None or end_idx is None:
        raise ValueError(f"Could not locate $Nodes block in {msh_path}")

    # Check MSH version (2.2 has integer node count on start_idx+1, then 'id x y z' per line)
    header_parts = lines[start_idx + 1].split()
    if len(header_parts) != 1:
        raise ValueError(
            f"{msh_path.name} appears to be MSH v4 format (header={lines[start_idx + 1]!r}). "
            "Use target_solver='openfoam' (MSH 2.2) or CalculiX .inc for in-place mesh morphing."
        )
    num_nodes = int(header_parts[0])
    node_ids: list[str] = []
    coords: list[tuple[float, float, float]] = []
    for k in range(num_nodes):
        parts = lines[start_idx + 2 + k].split()
        node_ids.append(parts[0])
        coords.append((float(parts[1]), float(parts[2]), float(parts[3])))

    pts_before = np.array(coords, dtype=np.float64)
    pts_after = apply_morph_operations(pts_before, operations)

    for k, (nid, (x, y, z)) in enumerate(zip(node_ids, pts_after)):
        lines[start_idx + 2 + k] = f"{nid} {x:.8g} {y:.8g} {z:.8g}"

    msh_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pts_before, pts_after


def _plot_morph_comparison(pts_before: np.ndarray, pts_after: np.ndarray, out_png: Path, title: str) -> None:
    """Save a crisp before-vs-after 3D point-cloud comparison colored by morph displacement magnitude."""
    disp = np.linalg.norm(pts_after - pts_before, axis=1)
    # Subsample if huge for crisp fast rendering
    stride = max(1, len(pts_before) // 4000)
    pb = pts_before[::stride]
    pa = pts_after[::stride]
    ds = disp[::stride]

    fig = plt.figure(figsize=(11.5, 4.8), facecolor="white")
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.scatter(pb[:, 0], pb[:, 1], pb[:, 2], s=6, color="#64748B", alpha=0.65)
    ax1.set_title("Baseline Mesh Nodes", fontweight="bold", fontsize=10)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.view_init(elev=24, azim=-52)

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    sc = ax2.scatter(pa[:, 0], pa[:, 1], pa[:, 2], c=ds, cmap="plasma", s=8, alpha=0.88)
    cbar = fig.colorbar(sc, ax=ax2, shrink=0.72, pad=0.08)
    cbar.set_label("Morph Displacement ||Δx|| (m)", fontsize=8.5)
    ax2.set_title(f"Morphed Mesh Nodes (max Δ = {disp.max():.4g} m)", fontweight="bold", fontsize=10)
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_zlabel("Z (m)")
    ax2.view_init(elev=24, azim=-52)

    fig.suptitle(title, fontweight="bold", fontsize=11)
    plt.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def morph_job_mesh(
    job_id: str,
    operations: list[dict[str, Any]],
    clone_to_new_job: bool = True,
    new_job_name: str | None = None,
) -> dict[str, Any]:
    """Morph a job's mesh using PyGeM (FFD/RBF) or semantic ops (taper, twist, camber, bend, bulge, scale).

    When `clone_to_new_job=True` (default), copies `cad/` and `mesh/` into a fresh job directory so the
    baseline job stays untouched for clean A/B comparison of FEA/CFD results.
    """
    if not operations:
        raise ValueError("operations list must contain at least one morph operation.")

    src_dir = job_store.resolve_job_dir(job_id)
    src_manifest = job_store.load_manifest(job_id)
    mesh_meta_path = src_dir / "mesh" / "mesh_meta.json"
    if not mesh_meta_path.is_file():
        raise FileNotFoundError(f"Mesh metadata missing for job {job_id}. Run generate_mesh first.")

    if clone_to_new_job:
        new_manifest = job_store.create_job(
            name=new_job_name or f"{src_manifest.get('name', 'job')}_morphed",
            job_type=src_manifest.get("job_type", "cae_workflow"),
            metadata={"parent_job_id": job_id},
        )
        target_id = new_manifest["job_id"]
        target_dir = job_store.resolve_job_dir(target_id)
        for sub in ("cad", "mesh"):
            if (src_dir / sub).is_dir():
                shutil.copytree(src_dir / sub, target_dir / sub, dirs_exist_ok=True)
        # Carry over cad/mesh stages into new manifest
        for st in ("cad", "mesh"):
            if st in src_manifest.get("stages", {}):
                job_store.update_stage(target_id, st, src_manifest["stages"][st])
    else:
        target_id = job_id
        target_dir = src_dir

    mesh_meta = json.loads((target_dir / "mesh" / "mesh_meta.json").read_text(encoding="utf-8"))
    morphed_files: list[str] = []
    pts_before = pts_after = None

    # 1. Morph CalculiX mesh include if present
    inc_rel = mesh_meta.get("calculix_inc_file")
    if inc_rel and (target_dir / inc_rel).is_file():
        inc_path = target_dir / inc_rel
        backup = inc_path.with_name("model_mesh_baseline.inc")
        if not backup.is_file():
            shutil.copy2(inc_path, backup)
        pts_before, pts_after = _morph_calculix_inc(inc_path, operations)
        morphed_files.append(inc_rel)

    # 2. Morph Gmsh MSH 2.2 file if OpenFOAM target (or if MSH 2.2)
    msh_rel = mesh_meta.get("msh_file")
    if msh_rel and (target_dir / msh_rel).is_file() and mesh_meta.get("target_solver") == "openfoam":
        msh_path = target_dir / msh_rel
        backup = msh_path.with_name("model_baseline.msh")
        if not backup.is_file():
            shutil.copy2(msh_path, backup)
        pts_before, pts_after = _morph_gmsh_msh2(msh_path, operations)
        morphed_files.append(msh_rel)

    if pts_before is None or pts_after is None:
        raise RuntimeError(f"No morphable mesh file found in job {target_id}.")

    disp = np.linalg.norm(pts_after - pts_before, axis=1)
    post_dir = target_dir / "post"
    post_dir.mkdir(exist_ok=True)
    plot_path = post_dir / "morph_comparison.png"
    op_summary = ", ".join(str(o.get("type")) for o in operations)
    _plot_morph_comparison(pts_before, pts_after, plot_path, f"Mesh Morph ({op_summary}) — {target_id}")

    morph_result = {
        "job_id": target_id,
        "parent_job_id": job_id,
        "cloned": clone_to_new_job,
        "operations": operations,
        "morphed_files": morphed_files,
        "num_nodes_morphed": int(len(pts_after)),
        "max_displacement_m": round(float(disp.max()), 6),
        "mean_displacement_m": round(float(disp.mean()), 6),
        "bbox_before": [round(float(v), 6) for v in (*pts_before.min(axis=0), *pts_before.max(axis=0))],
        "bbox_after": [round(float(v), 6) for v in (*pts_after.min(axis=0), *pts_after.max(axis=0))],
        "comparison_plot": str(plot_path.relative_to(target_dir)),
    }
    (target_dir / "mesh" / "morph_meta.json").write_text(json.dumps(morph_result, indent=2), encoding="utf-8")
    job_store.update_stage(
        target_id,
        "morph",
        morph_result,
        overall_status="morphed_ready",
        kpis={"morph_max_disp_m": morph_result["max_displacement_m"]},
    )
    return morph_result
