"""Gmsh meshing engine propagating named CAD boundaries to CalculiX (.inp) and OpenFOAM (.msh)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gmsh

from . import job_store


def _classify_3d_faces(shape: str, bbox: list[float], stats: dict[str, Any], tol: float = 1e-5) -> dict[str, list[int]]:
    """Classify 3D CAD faces into named Physical Groups based on geometry metadata."""
    xmin, ymin, zmin, xmax, ymax, zmax = bbox
    groups: dict[str, list[int]] = {}
    for dim, tag in gmsh.model.getEntities(2):
        fx0, fy0, fz0, fx1, fy1, fz1 = gmsh.model.getBoundingBox(dim, tag)
        if shape in ("box", "plate"):
            if abs(fx0 - xmin) < tol and abs(fx1 - xmin) < tol:
                groups.setdefault("X_MIN", []).append(tag)
            elif abs(fx0 - xmax) < tol and abs(fx1 - xmax) < tol:
                groups.setdefault("X_MAX", []).append(tag)
            elif abs(fy0 - ymin) < tol and abs(fy1 - ymin) < tol:
                groups.setdefault("Y_MIN", []).append(tag)
            elif abs(fy0 - ymax) < tol and abs(fy1 - ymax) < tol:
                groups.setdefault("Y_MAX", []).append(tag)
            elif abs(fz0 - zmin) < tol and abs(fz1 - zmin) < tol:
                groups.setdefault("Z_MIN", []).append(tag)
            elif abs(fz0 - zmax) < tol and abs(fz1 - zmax) < tol:
                groups.setdefault("Z_MAX", []).append(tag)
        elif shape == "cylinder":
            if abs(fz0 - zmin) < tol and abs(fz1 - zmin) < tol:
                groups.setdefault("INLET", []).append(tag)
            elif abs(fz0 - zmax) < tol and abs(fz1 - zmax) < tol:
                groups.setdefault("OUTLET", []).append(tag)
            else:
                groups.setdefault("WALL", []).append(tag)
        elif shape == "pipe":
            if abs(fz0 - zmin) < tol and abs(fz1 - zmin) < tol:
                groups.setdefault("Z_MIN", []).append(tag)
            elif abs(fz0 - zmax) < tol and abs(fz1 - zmax) < tol:
                groups.setdefault("Z_MAX", []).append(tag)
            else:
                # Distinguish inner vs outer cylindrical wall by radial extent
                r_face = max(abs(fx0), abs(fx1), abs(fy0), abs(fy1))
                r_mid = 0.5 * (stats["inner_radius"] + stats["outer_radius"])
                if r_face < r_mid:
                    groups.setdefault("INNER_WALL", []).append(tag)
                else:
                    groups.setdefault("OUTER_WALL", []).append(tag)
    return groups


def _classify_2d_edges(bbox: list[float], tol: float = 1e-5) -> dict[str, list[int]]:
    xmin, ymin, _, xmax, ymax, _ = bbox
    groups: dict[str, list[int]] = {}
    for dim, tag in gmsh.model.getEntities(1):
        ex0, ey0, _, ex1, ey1, _ = gmsh.model.getBoundingBox(dim, tag)
        if abs(ex0 - xmin) < tol and abs(ex1 - xmin) < tol:
            groups.setdefault("X_MIN", []).append(tag)
        elif abs(ex0 - xmax) < tol and abs(ex1 - xmax) < tol:
            groups.setdefault("X_MAX", []).append(tag)
        elif abs(ey0 - ymin) < tol and abs(ey1 - ymin) < tol:
            groups.setdefault("Y_MIN", []).append(tag)
        elif abs(ey0 - ymax) < tol and abs(ey1 - ymax) < tol:
            groups.setdefault("Y_MAX", []).append(tag)
    return groups


def generate_mesh(
    job_id: str,
    mesh_size: float = 0.1,
    mesh_type: str = "tet",
    target_solver: str = "calculix",
    shell_element: str = "S4",
) -> dict[str, Any]:
    """Mesh the CAD geometry in `jobs/<job_id>/cad/` and export solver-ready mesh files.

    Args:
        job_id: Existing job ID containing `cad/cad_meta.json`.
        mesh_size: Target characteristic element size (m).
        mesh_type: 'tet' (3D C3D4/tet), 'tet2' (3D C3D10 quadratic tet), or 'shell_quad' (2D structured quad shell).
        target_solver: 'calculix' (writes model_mesh.inc + model.msh) or 'openfoam' (writes MSH v2.2 for gmshToFoam).
        shell_element: CalculiX shell element type when mesh_type='shell_quad' ('S4' or 'S8R').
    """
    job_dir = job_store.resolve_job_dir(job_id)
    cad_meta_path = job_dir / "cad" / "cad_meta.json"
    if not cad_meta_path.is_file():
        raise FileNotFoundError(f"CAD metadata missing for job {job_id}. Run create_parametric_cad first.")
    cad_meta = json.loads(cad_meta_path.read_text(encoding="utf-8"))

    mesh_dir = job_dir / "mesh"
    mesh_dir.mkdir(exist_ok=True)
    msh_path = mesh_dir / "model.msh"
    inp_inc_path = mesh_dir / "model_mesh.inc"

    shape = cad_meta["shape"]
    stats = cad_meta["stats"]

    from .cad_engine import GMSH_LOCK

    GMSH_LOCK.acquire()
    try:
        gmsh.initialize(interruptible=False)
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(f"mesh_{job_id}")

        if mesh_type == "shell_quad":
            if not cad_meta.get("midsurface_step"):
                raise ValueError("shell_quad requires a 'plate' CAD model with a mid-surface STEP file.")
            step_path = job_dir / cad_meta["midsurface_step"]
            gmsh.model.occ.importShapes(str(step_path))
            gmsh.model.occ.synchronize()

            surf_tags = [t for _, t in gmsh.model.getEntities(2)]
            lx, ly = float(stats["lx"]), float(stats["ly"])
            nx = max(2, int(round(lx / mesh_size)))
            ny = max(2, int(round(ly / mesh_size)))

            bbox = list(gmsh.model.getBoundingBox(-1, -1))
            edge_groups = _classify_2d_edges(bbox)
            for tag in edge_groups.get("X_MIN", []) + edge_groups.get("X_MAX", []):
                gmsh.model.mesh.setTransfiniteCurve(tag, ny + 1)
            for tag in edge_groups.get("Y_MIN", []) + edge_groups.get("Y_MAX", []):
                gmsh.model.mesh.setTransfiniteCurve(tag, nx + 1)
            for st in surf_tags:
                gmsh.model.mesh.setTransfiniteSurface(st)
                gmsh.model.mesh.setRecombine(2, st)

            gmsh.model.addPhysicalGroup(2, surf_tags, name="DOMAIN")
            for name, etags in edge_groups.items():
                gmsh.model.addPhysicalGroup(1, etags, name=name)

            if shell_element == "S8R":
                gmsh.option.setNumber("Mesh.ElementOrder", 2)
                gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1)
            gmsh.model.mesh.generate(2)
            mesh_dim = 2
            boundary_groups = {k: (1, v) for k, v in edge_groups.items()}
        else:
            step_path = job_dir / cad_meta["step_3d"]
            gmsh.model.occ.importShapes(str(step_path))
            gmsh.model.occ.synchronize()

            vol_tags = [t for _, t in gmsh.model.getEntities(3)]
            bbox = list(gmsh.model.getBoundingBox(-1, -1))
            face_groups = _classify_3d_faces(shape, bbox, stats)

            gmsh.model.addPhysicalGroup(3, vol_tags, name="DOMAIN")
            for name, ftags in face_groups.items():
                gmsh.model.addPhysicalGroup(2, ftags, name=name)

            gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size * 0.5)
            gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
            if mesh_type == "tet2":
                gmsh.option.setNumber("Mesh.ElementOrder", 2)
            gmsh.model.mesh.generate(3)
            mesh_dim = 3
            boundary_groups = {k: (2, v) for k, v in face_groups.items()}

        # OpenFOAM's gmshToFoam requires Gmsh MSH format 2.2 ASCII
        if target_solver == "openfoam":
            gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
            gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.write(str(msh_path))

        # Collect nodes, domain elements, and named boundary node sets
        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        order = node_tags.argsort()
        node_tags = node_tags[order]
        coords = node_coords.reshape(-1, 3)[order]

        elem_types, elem_tags, elem_node_tags = gmsh.model.mesh.getElements(mesh_dim)
        total_elements = sum(len(et) for et in elem_tags)

        bsets: dict[str, list[int]] = {}
        for bname, (bdim, tags) in boundary_groups.items():
            nodes_in_group: set[int] = set()
            for ent_tag in tags:
                nt, _, _ = gmsh.model.mesh.getNodes(bdim, ent_tag, includeBoundary=True)
                nodes_in_group.update(int(x) for x in nt)
            bsets[bname] = sorted(nodes_in_group)

        # Write CalculiX-ready .inc mesh file with named *NSETs
        if target_solver == "calculix":
            lines = ["*NODE, NSET=NALL"]
            for nid, (x, y, z) in zip(node_tags, coords):
                lines.append(f"{int(nid)}, {x:.6f}, {y:.6f}, {z:.6f}")

            ccx_type_map = {
                3: shell_element if shell_element == "S4" else "S4",  # 4-node quad
                16: "S8R",  # 8-node incomplete quadratic quad
                4: "C3D4",  # 4-node linear tet
                11: "C3D10",  # 10-node quadratic tet
                5: "C3D8",  # 8-node hex
            }
            eid = 1
            ccx_elem_used = "UNKNOWN"
            for etype, etags, enodes in zip(elem_types, elem_tags, elem_node_tags):
                ccx_type = ccx_type_map.get(int(etype))
                if not ccx_type:
                    continue
                ccx_elem_used = ccx_type
                n_per_elem = len(enodes) // len(etags)
                lines.append(f"*ELEMENT, TYPE={ccx_type}, ELSET=EALL")
                for k in range(len(etags)):
                    conn = [int(enodes[k * n_per_elem + j]) for j in range(n_per_elem)]
                    if int(etype) == 11 and len(conn) == 10:
                        # Gmsh tet10 puts edge (2-3) at index 8 and (1-3) at index 9; CalculiX C3D10 expects the reverse
                        conn[8], conn[9] = conn[9], conn[8]
                    lines.append(f"{eid}, " + ", ".join(map(str, conn)))
                    eid += 1

            for bname, nlist in bsets.items():
                lines.append(f"*NSET, NSET={bname}")
                for k in range(0, len(nlist), 16):
                    lines.append(", ".join(map(str, nlist[k : k + 16])))

            inp_inc_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        else:
            ccx_elem_used = "OF_MESH"

    finally:
        if gmsh.isInitialized():
            gmsh.finalize()
        GMSH_LOCK.release()

    mesh_meta = {
        "job_id": job_id,
        "mesh_type": mesh_type,
        "target_solver": target_solver,
        "mesh_size_m": mesh_size,
        "element_type": ccx_elem_used,
        "num_nodes": int(len(node_tags)),
        "num_elements": int(total_elements),
        "boundary_node_counts": {k: len(v) for k, v in bsets.items()},
        "msh_file": str(msh_path.relative_to(job_dir)),
        "calculix_inc_file": str(inp_inc_path.relative_to(job_dir)) if inp_inc_path.is_file() else None,
    }
    (mesh_dir / "mesh_meta.json").write_text(json.dumps(mesh_meta, indent=2), encoding="utf-8")
    job_store.update_stage(job_id, "mesh", mesh_meta, overall_status="mesh_ready")
    return mesh_meta
