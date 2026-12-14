"""Parametric 3D CAD engine using Gmsh OpenCASCADE (B-Rep STEP + STL + named boundaries)."""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any

import gmsh

from . import job_store

GMSH_LOCK = threading.Lock()
SUPPORTED_SHAPES = ("box", "plate", "cylinder", "pipe")


def create_parametric_cad(
    shape: str,
    params: dict[str, float],
    job_id: str | None = None,
    job_name: str | None = None,
) -> dict[str, Any]:
    """Generate parametric 3D CAD (.step & .stl) with standardized named boundary metadata.

    Supported shapes & params (SI meters):
      - box:      lx, ly, lz
      - plate:    lx, ly, thickness  (exports 3D solid STEP/STL + 2D mid-surface STEP for shells)
      - cylinder: radius, length     (axis along +Z from z=0 to z=length)
      - pipe:     inner_radius, outer_radius, length (hollow cylinder along +Z)
    """
    shape_l = shape.strip().lower()
    if shape_l not in SUPPORTED_SHAPES:
        raise ValueError(f"Unsupported shape {shape!r}. Supported: {SUPPORTED_SHAPES}")

    if job_id is None:
        manifest = job_store.create_job(name=job_name or f"cad_{shape_l}", job_type="cae_workflow")
        job_id = manifest["job_id"]
    job_dir = job_store.resolve_job_dir(job_id)
    cad_dir = job_dir / "cad"
    cad_dir.mkdir(exist_ok=True)

    step_3d = cad_dir / "model_3d.step"
    stl_3d = cad_dir / "model_3d.stl"
    midsurf_step: Path | None = None
    named_boundaries: list[str] = []
    geom_stats: dict[str, Any] = {}

    GMSH_LOCK.acquire()
    try:
        gmsh.initialize(interruptible=False)
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(f"cad_{shape_l}")

        if shape_l == "box":
            lx = float(params.get("lx", 1.0))
            ly = float(params.get("ly", 0.2))
            lz = float(params.get("lz", 0.1))
            gmsh.model.occ.addBox(0.0, 0.0, 0.0, lx, ly, lz)
            gmsh.model.occ.synchronize()
            named_boundaries = ["X_MIN", "X_MAX", "Y_MIN", "Y_MAX", "Z_MIN", "Z_MAX"]
            geom_stats = {"lx": lx, "ly": ly, "lz": lz, "volume_m3": lx * ly * lz}

        elif shape_l == "plate":
            lx = float(params.get("lx", 10.0))
            ly = float(params.get("ly", 10.0))
            t = float(params.get("thickness", 0.05))
            gmsh.model.occ.addBox(0.0, 0.0, -t / 2.0, lx, ly, t)
            gmsh.model.occ.synchronize()
            named_boundaries = ["X_MIN", "X_MAX", "Y_MIN", "Y_MAX"]
            geom_stats = {"lx": lx, "ly": ly, "thickness": t, "volume_m3": lx * ly * t, "area_m2": lx * ly}

        elif shape_l == "cylinder":
            r = float(params.get("radius", 0.05))
            length = float(params.get("length", 1.0))
            gmsh.model.occ.addCylinder(0.0, 0.0, 0.0, 0.0, 0.0, length, r)
            gmsh.model.occ.synchronize()
            named_boundaries = ["INLET", "OUTLET", "WALL"]
            geom_stats = {"radius": r, "length": length, "volume_m3": math.pi * r * r * length}

        elif shape_l == "pipe":
            ri = float(params.get("inner_radius", 0.04))
            ro = float(params.get("outer_radius", 0.05))
            length = float(params.get("length", 1.0))
            if ri >= ro:
                raise ValueError("pipe requires inner_radius < outer_radius.")
            outer = gmsh.model.occ.addCylinder(0.0, 0.0, 0.0, 0.0, 0.0, length, ro)
            inner = gmsh.model.occ.addCylinder(0.0, 0.0, 0.0, 0.0, 0.0, length, ri)
            gmsh.model.occ.cut([(3, outer)], [(3, inner)])
            gmsh.model.occ.synchronize()
            named_boundaries = ["Z_MIN", "Z_MAX", "INNER_WALL", "OUTER_WALL"]
            geom_stats = {
                "inner_radius": ri,
                "outer_radius": ro,
                "length": length,
                "volume_m3": math.pi * (ro * ro - ri * ri) * length,
            }

        bbox = gmsh.model.getBoundingBox(-1, -1)
        geom_stats["bbox"] = [round(float(v), 6) for v in bbox]

        gmsh.write(str(step_3d))

        # Generate clean surface STL for visualization or snappyHexMesh
        diag = math.sqrt((bbox[3] - bbox[0]) ** 2 + (bbox[4] - bbox[1]) ** 2 + (bbox[5] - bbox[2]) ** 2)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", max(diag / 25.0, 1e-4))
        gmsh.model.mesh.generate(2)
        gmsh.write(str(stl_3d))

        # For plate, also export exact 2D mid-surface STEP for shell meshing
        if shape_l == "plate":
            gmsh.clear()
            gmsh.model.add("midsurface_plate")
            gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, geom_stats["lx"], geom_stats["ly"])
            gmsh.model.occ.synchronize()
            midsurf_step = cad_dir / "model_midsurface.step"
            gmsh.write(str(midsurf_step))
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()
        GMSH_LOCK.release()

    cad_meta = {
        "job_id": job_id,
        "shape": shape_l,
        "params": params,
        "stats": geom_stats,
        "named_boundaries": named_boundaries,
        "step_3d": str(step_3d.relative_to(job_dir)),
        "stl_3d": str(stl_3d.relative_to(job_dir)),
        "midsurface_step": str(midsurf_step.relative_to(job_dir)) if midsurf_step else None,
    }
    (cad_dir / "cad_meta.json").write_text(json.dumps(cad_meta, indent=2), encoding="utf-8")
    job_store.update_stage(job_id, "cad", cad_meta, overall_status="cad_ready")
    return cad_meta
