"""Multi-objective 3D L-Bracket CAE optimization engine (OpenCASCADE + Gmsh + PyGeM + CalculiX + Dirlik/pyLife).

Fully self-contained and job-store native so it runs identically inside Docker, Cloud Run,
Hugging Face Spaces, FastAPI, or MCP clients with zero hardcoded workstation paths.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import gmsh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import cad_engine, fea_engine, job_store, report_engine

MATERIALS: dict[str, dict[str, Any]] = {
    "HSLA_420_Steel": {
        "name": "HSLA-420 Structural Steel (ASTM A1011 HSLAS Gr. 60)",
        "E_pa": 210.0e9,
        "nu": 0.30,
        "rho": 7850.0,
        "sy_mpa": 420.0,
        "uts_mpa": 550.0,
        "sd_mpa": 225.0,
        "nd_cycles": 1.0e6,
        "k_1": 5.0,
        "raw_cost_per_kg": 1.05,
        "scrap_factor": 1.18,
        "mfg_base_usd": 1.45,
        "hole_cost_usd": 0.10,
        "finish_per_kg": 0.55,
    },
    "Al_6061_T6": {
        "name": "6061-T6 Extruded/Formed Aluminum",
        "E_pa": 69.0e9,
        "nu": 0.33,
        "rho": 2700.0,
        "sy_mpa": 276.0,
        "uts_mpa": 310.0,
        "sd_mpa": 125.0,
        "nd_cycles": 1.0e6,
        "k_1": 6.5,
        "raw_cost_per_kg": 3.40,
        "scrap_factor": 1.25,
        "mfg_base_usd": 2.40,
        "hole_cost_usd": 0.15,
        "finish_per_kg": 0.85,
    },
    "SS_304": {
        "name": "304 Stainless Steel",
        "E_pa": 193.0e9,
        "nu": 0.29,
        "rho": 8000.0,
        "sy_mpa": 215.0,
        "uts_mpa": 505.0,
        "sd_mpa": 210.0,
        "nd_cycles": 1.0e6,
        "k_1": 5.0,
        "raw_cost_per_kg": 3.80,
        "scrap_factor": 1.20,
        "mfg_base_usd": 2.10,
        "hole_cost_usd": 0.14,
        "finish_per_kg": 0.20,
    },
}

DEFAULT_CANDIDATES: list[tuple[str, str, dict[str, float]]] = [
    ("D00_Baseline", "Baseline full-gusset", {"scale_x": 1.00, "scale_y": 1.00, "scale_z": 1.00, "ffd_gusset_x": 0.000, "ffd_gusset_z": 0.000, "tip_taper_y": 1.00}),
    ("D01_Under_Thin", "Over-thinned web", {"scale_x": 0.72, "scale_y": 0.58, "scale_z": 0.78, "ffd_gusset_x": -0.008, "ffd_gusset_z": -0.008, "tip_taper_y": 0.72}),
    ("D02_Compact_10", "Uniform -10% XYZ", {"scale_x": 0.90, "scale_y": 0.90, "scale_z": 0.90, "ffd_gusset_x": 0.000, "ffd_gusset_z": 0.000, "tip_taper_y": 1.00}),
    ("D03_Taper_25", "Compact + 25% taper", {"scale_x": 0.88, "scale_y": 0.88, "scale_z": 0.90, "ffd_gusset_x": 0.004, "ffd_gusset_z": 0.004, "tip_taper_y": 0.75}),
    ("D04_Balanced_B", "28% taper + deep FFD", {"scale_x": 0.84, "scale_y": 0.82, "scale_z": 0.88, "ffd_gusset_x": 0.006, "ffd_gusset_z": 0.006, "tip_taper_y": 0.72}),
    ("D05_Light_A", "Lightweight + 30% taper", {"scale_x": 0.80, "scale_y": 0.78, "scale_z": 0.84, "ffd_gusset_x": 0.005, "ffd_gusset_z": 0.005, "tip_taper_y": 0.70}),
    ("D06_Pareto_ULight", "Pareto: ultra-light", {"scale_x": 0.76, "scale_y": 0.70, "scale_z": 0.80, "ffd_gusset_x": 0.004, "ffd_gusset_z": 0.004, "tip_taper_y": 0.68}),
    ("D07_Pareto_Light", "Pareto: light stiff", {"scale_x": 0.80, "scale_y": 0.74, "scale_z": 0.82, "ffd_gusset_x": 0.005, "ffd_gusset_z": 0.005, "tip_taper_y": 0.70}),
    ("D08_Pareto_MidLo", "Pareto: balanced knee", {"scale_x": 0.82, "scale_y": 0.80, "scale_z": 0.86, "ffd_gusset_x": 0.006, "ffd_gusset_z": 0.006, "tip_taper_y": 0.72}),
    ("D09_Pareto_Knee", "Pareto: mid-high SF", {"scale_x": 0.86, "scale_y": 0.84, "scale_z": 0.88, "ffd_gusset_x": 0.007, "ffd_gusset_z": 0.007, "tip_taper_y": 0.74}),
    ("D10_Pareto_Robust", "Pareto: robust", {"scale_x": 0.88, "scale_y": 0.88, "scale_z": 0.90, "ffd_gusset_x": 0.008, "ffd_gusset_z": 0.008, "tip_taper_y": 0.76}),
    ("D11_Pareto_MaxSF", "Pareto: max margin", {"scale_x": 0.92, "scale_y": 0.92, "scale_z": 0.92, "ffd_gusset_x": 0.008, "ffd_gusset_z": 0.008, "tip_taper_y": 0.78}),
]


def estimate_unit_cost(mass_kg: float, n_bolts: int, mat_key: str = "HSLA_420_Steel") -> dict[str, float]:
    m = MATERIALS[mat_key]
    mat_cost = mass_kg * m["scrap_factor"] * m["raw_cost_per_kg"]
    mfg_cost = m["mfg_base_usd"]
    holes_cost = (n_bolts + 1) * m["hole_cost_usd"]
    finish_cost = mass_kg * m["finish_per_kg"]
    return {
        "material_usd": round(mat_cost, 3),
        "forming_gusset_usd": round(mfg_cost, 3),
        "holes_usd": round(holes_cost, 3),
        "finish_usd": round(finish_cost, 3),
        "total_usd": round(mat_cost + mfg_cost + holes_cost + finish_cost, 3),
    }


def _build_l_bracket_mesh(
    geom: dict[str, float],
    mesh_size: float,
    out_step: Path | None = None,
    out_stl: Path | None = None,
    out_msh: Path | None = None,
) -> dict[str, Any]:
    Lb, Hv, W = float(geom["Lb"]), float(geom["Hv"]), float(geom["W"])
    tb, tv, tg = float(geom["tb"]), float(geom["tv"]), float(geom["tg"])
    lg, hg = float(geom["lg"]), float(geom["hg"])
    r_bolt = float(geom.get("r_bolt", 0.0045))
    r_load = float(geom.get("r_load", 0.0070))
    r_fillet = float(geom.get("r_fillet", 0.005))
    r_boss = float(geom.get("r_boss", r_load + 0.0075))
    t_boss = float(geom.get("t_boss", 0.0045))

    y_bolt = max(0.012, W / 2.0 - tg - r_bolt - 0.007)
    x_bolt_1 = tv + r_bolt + 0.011
    x_bolt_2 = max(x_bolt_1 + 0.018, Lb - r_bolt - 0.010)
    if x_bolt_2 > Lb - r_bolt - 0.005:
        x_bolt_2 = Lb - r_bolt - 0.005
    bolt_centers = [
        (x_bolt_1, -y_bolt),
        (x_bolt_1, +y_bolt),
        (x_bolt_2, -y_bolt),
        (x_bolt_2, +y_bolt),
    ]
    z_load = Hv - r_load - 0.011

    with cad_engine.GMSH_LOCK:
        gmsh.initialize(interruptible=False)
        gmsh.option.setNumber("General.Terminal", 0)
        try:
            gmsh.model.add("l_bracket")
            occ = gmsh.model.occ
            base_box = occ.addBox(0.0, -W / 2.0, 0.0, Lb, W, tb)
            vert_box = occ.addBox(0.0, -W / 2.0, 0.0, tv, W, Hv)
            fused, _ = occ.fuse([(3, base_box)], [(3, vert_box)])

            if r_fillet > 1e-4:
                p1 = occ.addPoint(tv - 1e-4, -W / 2.0, tb - 1e-4)
                p2 = occ.addPoint(tv + r_fillet, -W / 2.0, tb - 1e-4)
                p3 = occ.addPoint(tv - 1e-4, -W / 2.0, tb + r_fillet)
                cl = occ.addCurveLoop([occ.addLine(p1, p2), occ.addLine(p2, p3), occ.addLine(p3, p1)])
                sf = occ.addPlaneSurface([cl])
                ext = occ.extrude([(2, sf)], 0.0, W, 0.0)
                fused, _ = occ.fuse(fused, [e for e in ext if e[0] == 3])

            if tg > 1e-4 and lg > 1e-4 and hg > 1e-4:
                gusset_vols = []
                for y0 in (-W / 2.0, W / 2.0 - tg):
                    p1 = occ.addPoint(tv - 1e-4, y0, tb - 1e-4)
                    p2 = occ.addPoint(tv + lg, y0, tb - 1e-4)
                    p3 = occ.addPoint(tv - 1e-4, y0, tb + hg)
                    cl = occ.addCurveLoop([occ.addLine(p1, p2), occ.addLine(p2, p3), occ.addLine(p3, p1)])
                    sf = occ.addPlaneSurface([cl])
                    ext = occ.extrude([(2, sf)], 0.0, tg, 0.0)
                    gusset_vols.extend([e for e in ext if e[0] == 3])
                fused, _ = occ.fuse(fused, gusset_vols)

            if t_boss > 1e-4:
                boss_cyl = occ.addCylinder(-t_boss, 0.0, z_load, tv + 2.0 * t_boss, 0.0, 0.0, r_boss)
                fused, _ = occ.fuse(fused, [(3, boss_cyl)])

            hole_tools = [
                (3, occ.addCylinder(bx, by, -0.005, 0.0, 0.0, tb + 0.015, r_bolt))
                for bx, by in bolt_centers
            ]
            hole_tools.append((3, occ.addCylinder(-t_boss - 0.005, 0.0, z_load, tv + 2.0 * t_boss + 0.015, 0.0, 0.0, r_load)))
            occ.cut(fused, hole_tools)
            occ.synchronize()

            vol_tags = [t for _, t in gmsh.model.getEntities(3)]
            cad_vol = sum(occ.getMass(3, vt) for vt in vol_tags)

            if out_step is not None:
                gmsh.write(str(out_step))

            gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size * 0.45)
            gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
            gmsh.option.setNumber("Mesh.ElementOrder", 2)
            gmsh.option.setNumber("Mesh.Optimize", 1)
            gmsh.model.mesh.generate(3)

            if out_stl is not None:
                gmsh.write(str(out_stl))
            if out_msh is not None:
                gmsh.write(str(out_msh))

            node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
            order = node_tags.argsort()
            node_tags = node_tags[order]
            coords = node_coords.reshape(-1, 3)[order]

            elem_types, _, elem_node_tags = gmsh.model.mesh.getElements(3)
            tet10_conn = []
            for etype, enodes in zip(elem_types, elem_node_tags):
                if int(etype) == 11:
                    for row in enodes.reshape(-1, 10):
                        c = [int(v) for v in row]
                        c[8], c[9] = c[9], c[8]  # Gmsh -> CalculiX C3D10 mid-edge swap
                        tet10_conn.append(c)

            bolt_nodes, load_nodes = [], []
            for nt, (x, y, z) in zip(node_tags, coords):
                nid = int(nt)
                for bx, by in bolt_centers:
                    r = math.hypot(x - bx, y - by)
                    if (z <= tb + 1e-4 and abs(r - r_bolt) < 9e-4) or (abs(z) < 4e-4 and r <= r_bolt + 0.0045):
                        bolt_nodes.append(nid)
                        break
                rl = math.hypot(y, z - z_load)
                if (-t_boss - 1e-4) <= x <= (tv + t_boss + 1e-4) and abs(rl - r_load) < 1.0e-3:
                    load_nodes.append(nid)
        finally:
            if gmsh.isInitialized():
                gmsh.finalize()

    return {
        "cad_volume_m3": float(cad_vol),
        "node_tags": node_tags,
        "coords": coords,
        "tet10_conn": np.array(tet10_conn, dtype=np.int64),
        "bolt_nodes": sorted(set(bolt_nodes)),
        "load_nodes": sorted(set(load_nodes)),
    }


def _tet10_volume(node_tags: np.ndarray, coords: np.ndarray, tet10_conn: np.ndarray) -> float:
    lookup = np.zeros(int(node_tags.max()) + 1, dtype=np.int64)
    lookup[node_tags] = np.arange(len(node_tags), dtype=np.int64)
    v0 = coords[lookup[tet10_conn[:, 0]]]
    v1 = coords[lookup[tet10_conn[:, 1]]]
    v2 = coords[lookup[tet10_conn[:, 2]]]
    v3 = coords[lookup[tet10_conn[:, 3]]]
    vols = np.abs(np.einsum("ij,ij->i", np.cross(v1 - v0, v2 - v0), v3 - v0)) / 6.0
    return float(vols.sum())


def _morph_pygem(coords_base: np.ndarray, mp: dict[str, float]) -> np.ndarray:
    from pygem import FFD

    p = coords_base.astype(np.float64, copy=True)
    p[:, 0] *= float(mp.get("scale_x", 1.0))
    p[:, 1] *= float(mp.get("scale_y", 1.0))
    p[:, 2] *= float(mp.get("scale_z", 1.0))

    mins, maxs = p.min(axis=0), p.max(axis=0)
    spans = np.maximum(maxs - mins, 1e-9)
    pad = 1e-4
    ffd = FFD(n_control_points=[4, 3, 4])
    ffd.box_origin = mins - pad
    ffd.box_length = spans + 2.0 * pad

    dx_gus = float(mp.get("ffd_gusset_x", 0.0))
    dz_gus = float(mp.get("ffd_gusset_z", 0.0))
    taper_y = float(mp.get("tip_taper_y", 1.0))

    if abs(dx_gus) > 1e-7:
        for j in (0, 2):
            ffd.array_mu_x[1, j, 1] += dx_gus / ffd.box_length[0]
            ffd.array_mu_x[1, j, 2] += 0.65 * dx_gus / ffd.box_length[0]
            ffd.array_mu_x[2, j, 1] += 0.50 * dx_gus / ffd.box_length[0]
    if abs(dz_gus) > 1e-7:
        for j in (0, 2):
            ffd.array_mu_z[1, j, 1] += dz_gus / ffd.box_length[2]
            ffd.array_mu_z[2, j, 1] += 0.65 * dz_gus / ffd.box_length[2]
            ffd.array_mu_z[1, j, 2] += 0.50 * dz_gus / ffd.box_length[2]
    if abs(taper_y - 1.0) > 1e-5:
        shrink_top = 0.5 * (1.0 - taper_y)
        for i in (0, 1):
            ffd.array_mu_y[i, 0, 3] += shrink_top
            ffd.array_mu_y[i, 2, 3] -= shrink_top
            ffd.array_mu_y[i, 0, 2] += 0.45 * shrink_top
            ffd.array_mu_y[i, 2, 2] -= 0.45 * shrink_top

    morphed = np.asarray(ffd(p), dtype=np.float64)
    morphed[coords_base[:, 2] < 1e-5, 2] = 0.0
    return morphed


def _run_ccx_pair(
    run_dir: Path,
    tag: str,
    node_tags: np.ndarray,
    coords: np.ndarray,
    tet10_conn: np.ndarray,
    bolt_nodes: list[int],
    load_nodes: list[int],
    mat: dict[str, Any],
    load_n: float,
) -> tuple[list[float], list[dict[str, Any]]]:
    import shutil

    ccx = fea_engine.get_fea_info().get("ccx_bin") or os.environ.get("CALCULIX_BIN") or shutil.which("ccx") or "/usr/bin/ccx"
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(min(4, max(1, (os.cpu_count() or 2) // 2)))

    def _write_deck(mode: str, inp: Path) -> None:
        lines = ["*HEADING", f"{tag}_{mode}", "*NODE, NSET=NALL"]
        for nt, (x, y, z) in zip(node_tags, coords):
            lines.append(f"{int(nt)}, {x:.7f}, {y:.7f}, {z:.7f}")
        lines.append("*ELEMENT, TYPE=C3D10, ELSET=EALL")
        for eid, row in enumerate(tet10_conn, start=1):
            lines.append(f"{eid}, " + ", ".join(str(int(v)) for v in row))
        lines.append("*NSET, NSET=BOLT_HOLES")
        for k in range(0, len(bolt_nodes), 16):
            lines.append(", ".join(map(str, bolt_nodes[k : k + 16])))
        lines.append("*NSET, NSET=LOAD_HOLE")
        for k in range(0, len(load_nodes), 16):
            lines.append(", ".join(map(str, load_nodes[k : k + 16])))
        lines += [
            "*MATERIAL, NAME=METAL",
            "*ELASTIC",
            f"{mat['E_pa']:.6e}, {mat['nu']}",
            "*DENSITY",
            f"{mat['rho']}",
            "*SOLID SECTION, ELSET=EALL, MATERIAL=METAL",
            "*BOUNDARY",
            "BOLT_HOLES, 1, 3",
        ]
        if mode == "modal":
            lines += ["*STEP", "*FREQUENCY, SOLVER=SPOOLES", "6", "*NODE FILE", "U", "*END STEP"]
        else:
            f_node = load_n / max(1, len(load_nodes))
            for dof, sign in ((1, 1.0), (2, 1.0), (3, -1.0)):
                lines += [
                    "*STEP",
                    "*STATIC, SOLVER=SPOOLES",
                    "*CLOAD, OP=NEW",
                    f"LOAD_HOLE, {dof}, {sign * f_node:.6e}",
                    "*NODE FILE",
                    "U",
                    "*EL FILE",
                    "S",
                    "*END STEP",
                ]
        inp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    modal_stem = f"{tag}_modal"
    stat_stem = f"{tag}_static"
    _write_deck("modal", run_dir / f"{modal_stem}.inp")
    _write_deck("static", run_dir / f"{stat_stem}.inp")

    for stem in (modal_stem, stat_stem):
        proc = subprocess.run([ccx, "-i", stem], cwd=str(run_dir), env=env, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f"CalculiX failed on {stem}: {proc.stderr or proc.stdout[-400:]}")

    # Parse modal frequencies from .dat
    freqs: list[float] = []
    dat_text = (run_dir / f"{modal_stem}.dat").read_text(encoding="utf-8", errors="replace")
    in_ev = False
    for line in dat_text.splitlines():
        if "E I G E N V A L U E   O U T P U T" in line:
            in_ev = True
            continue
        if in_ev:
            parts = line.split()
            if len(parts) >= 4 and parts[0].isdigit():
                try:
                    freqs.append(float(parts[3]))
                except ValueError:
                    pass
            elif freqs and not parts:
                break

    # Parse 3-axis static stresses & displacements from .frd
    import pylife.stress.equistress  # noqa: F401

    disp_steps: list[dict[int, tuple[float, float, float]]] = []
    stress_steps: list[dict[int, tuple[float, float, float, float, float, float]]] = []
    in_d = in_s = False
    cur_d: dict[int, tuple[float, float, float]] = {}
    cur_s: dict[int, tuple[float, float, float, float, float, float]] = {}
    with (run_dir / f"{stat_stem}.frd").open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            if raw.startswith(" -4") and "DISP" in raw:
                in_d, cur_d = True, {}
                continue
            if in_d:
                if raw.startswith(" -3"):
                    in_d = False
                    disp_steps.append(cur_d)
                elif raw.startswith(" -1"):
                    cur_d[int(raw[3:13])] = (float(raw[13:25]), float(raw[25:37]), float(raw[37:49]))
                continue
            if raw.startswith(" -4") and "STRESS" in raw:
                in_s, cur_s = True, {}
                continue
            if in_s:
                if raw.startswith(" -3"):
                    in_s = False
                    stress_steps.append(cur_s)
                elif raw.startswith(" -1"):
                    cur_s[int(raw[3:13])] = tuple(float(raw[13 + 12 * k : 25 + 12 * k]) * 1e-6 for k in range(6))  # type: ignore[assignment]
                continue

    axes = ["FX", "FY", "FZ"]
    steps_out: list[dict[str, Any]] = []
    for idx, (dm, sm) in enumerate(zip(disp_steps, stress_steps)):
        nids = sorted(sm.keys())
        sdf = pd.DataFrame([sm[n] for n in nids], columns=["S11", "S22", "S33", "S12", "S23", "S13"], index=nids)
        sdf = sdf[["S11", "S22", "S33", "S12", "S13", "S23"]]
        vm = np.asarray(sdf.equistress.mises(), dtype=np.float64)
        dmag = np.array([math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2) for v in dm.values()], dtype=np.float64)
        steps_out.append(
            {
                "axis": axes[idx] if idx < 3 else f"S{idx+1}",
                "max_vm_mpa": round(float(vm.max()), 2),
                "p995_vm_mpa": round(float(np.percentile(vm, 99.5)), 2),
                "max_disp_mm": round(float(dmag.max() * 1000.0) if len(dmag) else 0.0, 4),
            }
        )
    return freqs, steps_out


def _dirlik_rv_fatigue(
    sigma_stat_max_mpa: float,
    modal_freqs_hz: list[float],
    mat: dict[str, Any],
    rv_fmax_hz: float = 1000.0,
    zeta: float = 0.02,
) -> dict[str, Any]:
    import pylife.materiallaws  # noqa: F401

    freqs = np.linspace(1.0, rv_fmax_hz, 2500)
    weights = [0.65, 0.20, 0.08, 0.04, 0.02, 0.01][: len(modal_freqs_hz)]
    w_res = max(0.0, 1.0 - sum(weights))
    H = np.full(freqs.shape, w_res + 0.0j, dtype=np.complex128)
    for fr, wr in zip(modal_freqs_hz, weights):
        if fr > 0:
            r = freqs / fr
            H += wr / ((1.0 - r * r) + 2.0j * zeta * r)

    sigma_rms_stat = sigma_stat_max_mpa / 3.0
    G_ss = (sigma_rms_stat**2 / rv_fmax_hz) * (np.abs(H) ** 2)
    m0 = float(np.trapezoid(G_ss, freqs))
    m1 = float(np.trapezoid(freqs * G_ss, freqs))
    m2 = float(np.trapezoid((freqs**2) * G_ss, freqs))
    m4 = float(np.trapezoid((freqs**4) * G_ss, freqs))

    sigma_rms = math.sqrt(max(m0, 1e-18))
    gamma = m2 / math.sqrt(max(m0 * m4, 1e-18))
    x_m = (m1 / max(m0, 1e-18)) * math.sqrt(max(m2 / max(m4, 1e-18), 1e-18))
    D1 = 2.0 * (x_m - gamma * gamma) / max(1.0 + gamma * gamma, 1e-12)
    R_d = (gamma - x_m - D1 * D1) / max(1.0 - gamma - D1 + D1 * D1, 1e-12)
    D2 = (1.0 - gamma - D1 + D1 * D1) / max(1.0 - R_d, 1e-12)
    D3 = 1.0 - D1 - D2
    Q_d = 1.25 * (gamma - D3 - D2 * R_d) / max(D1, 1e-12)

    wc = pd.Series({"SD": mat["sd_mpa"], "ND": mat["nd_cycles"], "k_1": mat["k_1"]}).woehler.miner_haibach()
    s_amp = np.linspace(1e-3, max(8.0 * sigma_rms, mat["sd_mpa"] * 2.0), 2500)
    Z = s_amp / max(sigma_rms, 1e-12)
    pdf_Z = np.maximum(
        (D1 / max(Q_d, 1e-12)) * np.exp(-Z / max(Q_d, 1e-12))
        + (D2 * Z / max(R_d * R_d, 1e-12)) * np.exp(-0.5 * (Z * Z) / max(R_d * R_d, 1e-12))
        + D3 * Z * np.exp(-0.5 * Z * Z),
        0.0,
    )
    pdf_S = pdf_Z / max(sigma_rms, 1e-12)
    area = float(np.trapezoid(pdf_S, s_amp))
    if area > 0:
        pdf_S /= area
    n_fail = np.asarray(wc.cycles(pd.Series(s_amp)), dtype=np.float64)
    n_fail = np.where(np.isfinite(n_fail) & (n_fail > 0), n_fail, np.inf)
    dmg = float(np.trapezoid(pdf_S / n_fail, s_amp))
    life = (1.0 / dmg) if dmg > 0 else 1e12
    return {
        "sigma_rms_mpa": round(sigma_rms, 2),
        "sigma_3sigma_mpa": round(3.0 * sigma_rms, 2),
        "daf": round(sigma_rms / max(sigma_rms_stat, 1e-9), 3),
        "life_cycles": float(life),
        "freqs_hz": freqs[::25].tolist(),
        "psd_mpa2_hz": G_ss[::25].tolist(),
    }


def _find_pareto(records: list[dict[str, Any]]) -> list[str]:
    feas = [r for r in records if r["feasible"]]
    pareto_ids: list[str] = []
    for a in feas:
        dominated = False
        for b in feas:
            if b["id"] == a["id"]:
                continue
            if b["mass_kg"] <= a["mass_kg"] and b["peak_stress_mpa"] <= a["peak_stress_mpa"] and (
                b["mass_kg"] < a["mass_kg"] or b["peak_stress_mpa"] < a["peak_stress_mpa"]
            ):
                dominated = True
                break
        if not dominated:
            pareto_ids.append(a["id"])
    return pareto_ids


def run_l_bracket_optimization(
    load_kg: float = 400.0,
    min_freq_hz: float = 500.0,
    min_life_cycles: float = 500_000.0,
    max_weight_kg: float = 0.75,
    max_cost_usd: float = 4.00,
    material: str = "HSLA_420_Steel",
    rv_fmax_hz: float = 1000.0,
    n_candidates: int = 8,
    job_name: str = "l_bracket_opt",
) -> dict[str, Any]:
    """Run an end-to-end 3D PyGeM + CalculiX + Dirlik/pyLife L-bracket Pareto optimization job."""
    t0 = time.time()
    mat_key = material if material in MATERIALS else "HSLA_420_Steel"
    mat = MATERIALS[mat_key]
    load_n = float(load_kg) * 9.81

    manifest = job_store.create_job(name=job_name, job_type="l_bracket_optimization")
    job_id = manifest["job_id"]
    job_dir = job_store.resolve_job_dir(job_id)
    cad_dir, mesh_dir, solver_dir, post_dir = (job_dir / s for s in ("cad", "mesh", "solver", "post"))

    base_geom = {
        "Lb": 0.090,
        "Hv": 0.084,
        "W": 0.080,
        "tb": 0.0055,
        "tv": 0.0062,
        "tg": 0.0050,
        "lg": 0.075,
        "hg": 0.064,
        "r_bolt": 0.0045,
        "r_load": 0.0070,
        "r_fillet": 0.005,
        "r_boss": 0.0145,
        "t_boss": 0.0045,
    }
    base_mesh = _build_l_bracket_mesh(
        base_geom,
        mesh_size=0.010,
        out_step=cad_dir / "baseline_bracket.step",
        out_stl=cad_dir / "baseline_bracket.stl",
        out_msh=mesh_dir / "baseline_bracket.msh",
    )

    k_cand = max(4, min(int(n_candidates), len(DEFAULT_CANDIDATES)))
    # Ensure baseline + diverse Pareto sweep are always included
    if k_cand < len(DEFAULT_CANDIDATES):
        indices = sorted(set([0, 1] + [int(round(i)) for i in np.linspace(2, len(DEFAULT_CANDIDATES) - 1, k_cand - 2)]))
        cand_list = [DEFAULT_CANDIDATES[i] for i in indices[:k_cand]]
    else:
        cand_list = list(DEFAULT_CANDIDATES)

    records: list[dict[str, Any]] = []
    for cid, desc, mp in cand_list:
        coords_m = _morph_pygem(base_mesh["coords"], mp)
        vol_m3 = _tet10_volume(base_mesh["node_tags"], coords_m, base_mesh["tet10_conn"])
        mass_kg = vol_m3 * mat["rho"]
        cost = estimate_unit_cost(mass_kg, n_bolts=4, mat_key=mat_key)
        freqs, steps = _run_ccx_pair(
            solver_dir,
            cid,
            base_mesh["node_tags"],
            coords_m,
            base_mesh["tet10_conn"],
            base_mesh["bolt_nodes"],
            base_mesh["load_nodes"],
            mat,
            load_n,
        )
        f1 = freqs[0] if freqs else 0.0
        peak_vm = max(s["max_vm_mpa"] for s in steps)
        sf = mat["sy_mpa"] / max(peak_vm, 1e-6)
        rv = _dirlik_rv_fatigue(peak_vm, freqs, mat, rv_fmax_hz=rv_fmax_hz)
        feasible = (
            peak_vm < mat["sy_mpa"]
            and f1 >= min_freq_hz
            and rv["life_cycles"] >= min_life_cycles
            and mass_kg <= max_weight_kg
            and cost["total_usd"] <= max_cost_usd
        )
        records.append(
            {
                "id": cid,
                "strategy": desc,
                "morph_params": mp,
                "mass_kg": round(mass_kg, 4),
                "cost_usd": round(cost["total_usd"], 2),
                "f1_hz": round(f1, 1),
                "modes_hz": [round(f, 1) for f in freqs[:6]],
                "peak_stress_mpa": round(peak_vm, 1),
                "yield_sf": round(sf, 2),
                "rv_life_cycles": float(rv["life_cycles"]),
                "rv_sigma_rms_mpa": rv["sigma_rms_mpa"],
                "rv_daf": rv["daf"],
                "axes": steps,
                "feasible": bool(feasible),
                "psd": {"freqs_hz": rv["freqs_hz"], "psd_mpa2_hz": rv["psd_mpa2_hz"]},
            }
        )

    pareto_ids = _find_pareto(records)
    for r in records:
        r["pareto"] = r["id"] in pareto_ids

    # Select balanced Pareto knee (minimum normalized distance to Utopia in mass & stress)
    pareto_recs = [r for r in records if r["pareto"]]
    pool = pareto_recs or records
    m_vals = np.array([r["mass_kg"] for r in pool])
    s_vals = np.array([r["peak_stress_mpa"] for r in pool])
    m_norm = (m_vals - m_vals.min()) / max(float(m_vals.max() - m_vals.min()), 1e-9)
    s_norm = (s_vals - s_vals.min()) / max(float(s_vals.max() - s_vals.min()), 1e-9)
    best = pool[int(np.argmin(np.hypot(m_norm, s_norm)))]

    # Rebuild clean OpenCASCADE CAD & C3D10 remesh for selected Pareto knee
    mp_best = best["morph_params"]
    final_geom = {
        **base_geom,
        "Lb": round(base_geom["Lb"] * mp_best["scale_x"], 4),
        "Hv": round(base_geom["Hv"] * mp_best["scale_z"], 4),
        "W": round(base_geom["W"] * mp_best["scale_y"], 4),
        "tb": round(base_geom["tb"] * mp_best["scale_z"], 4),
        "tv": round(base_geom["tv"] * mp_best["scale_x"], 4),
        "tg": round(base_geom["tg"] * mp_best["scale_y"], 4),
        "lg": round(base_geom["lg"] * mp_best["scale_x"] + max(0.0, mp_best["ffd_gusset_x"]), 4),
        "hg": round(base_geom["hg"] * mp_best["scale_z"] + max(0.0, mp_best["ffd_gusset_z"]), 4),
    }
    final_step = cad_dir / "optimized_bracket.step"
    final_stl = cad_dir / "optimized_bracket.stl"
    final_msh = mesh_dir / "optimized_bracket.msh"
    remesh = _build_l_bracket_mesh(final_geom, mesh_size=0.009, out_step=final_step, out_stl=final_stl, out_msh=final_msh)
    remesh_mass = remesh["cad_volume_m3"] * mat["rho"]
    remesh_cost = estimate_unit_cost(remesh_mass, n_bolts=4, mat_key=mat_key)
    r_freqs, r_steps = _run_ccx_pair(
        solver_dir,
        "Final_Remesh",
        remesh["node_tags"],
        remesh["coords"],
        remesh["tet10_conn"],
        remesh["bolt_nodes"],
        remesh["load_nodes"],
        mat,
        load_n,
    )
    r_f1 = r_freqs[0] if r_freqs else 0.0
    r_peak = max(s["max_vm_mpa"] for s in r_steps)
    r_sf = mat["sy_mpa"] / max(r_peak, 1e-6)
    r_rv = _dirlik_rv_fatigue(r_peak, r_freqs, mat, rv_fmax_hz=rv_fmax_hz)
    r_feasible = (
        r_peak < mat["sy_mpa"]
        and r_f1 >= min_freq_hz
        and r_rv["life_cycles"] >= min_life_cycles
        and remesh_mass <= max_weight_kg
        and remesh_cost["total_usd"] <= max_cost_usd
    )
    final_verified = {
        "id": "Final_Remesh",
        "mass_kg": round(remesh_mass, 4),
        "cost_usd": round(remesh_cost["total_usd"], 2),
        "cost_breakdown": remesh_cost,
        "f1_hz": round(r_f1, 1),
        "modes_hz": [round(f, 1) for f in r_freqs[:6]],
        "peak_stress_mpa": round(r_peak, 1),
        "yield_sf": round(r_sf, 2),
        "rv_life_cycles": float(r_rv["life_cycles"]),
        "rv_sigma_rms_mpa": r_rv["sigma_rms_mpa"],
        "rv_daf": r_rv["daf"],
        "axes": r_steps,
        "feasible": bool(r_feasible),
        "dimensions_mm": {k: round(v * 1000.0, 2) for k, v in final_geom.items()},
    }

    # Generate high-resolution Pareto & Stress/PSD charts
    pareto_png = post_dir / "pareto_front.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor="white")
    infeas = [r for r in records if not r["feasible"]]
    feas_dom = [r for r in records if r["feasible"] and not r["pareto"]]
    p_sorted = sorted(pareto_recs, key=lambda r: r["mass_kg"])

    if infeas:
        ax1.scatter([r["mass_kg"] for r in infeas], [r["peak_stress_mpa"] for r in infeas], marker="x", s=65, color="#dc2626", label="Infeasible")
    if feas_dom:
        ax1.scatter([r["mass_kg"] for r in feas_dom], [r["peak_stress_mpa"] for r in feas_dom], s=55, color="#64748b", alpha=0.75, label="Feasible (Dominated)")
    if p_sorted:
        ax1.plot([r["mass_kg"] for r in p_sorted], [r["peak_stress_mpa"] for r in p_sorted], "-o", lw=2.2, color="#1d4ed8", label="Pareto Frontier")
    ax1.scatter([best["mass_kg"]], [best["peak_stress_mpa"]], marker="*", s=220, color="#d97706", edgecolor="#0f172a", zorder=6, label=f"Selected Knee ({best['id']})")
    ax1.scatter([final_verified["mass_kg"]], [final_verified["peak_stress_mpa"]], marker="^", s=110, color="#059669", edgecolor="#0f172a", zorder=7, label="Clean CAD Remesh")
    ax1.axvline(max_weight_kg, color="#dc2626", ls="--", lw=1.2, alpha=0.8, label=f"Max Wt ({max_weight_kg} kg)")
    ax1.axhline(mat["sy_mpa"], color="#b45309", ls=":", lw=1.2, alpha=0.8, label=f"Yield ({mat['sy_mpa']:.0f} MPa)")
    ax1.set_xlabel("Bracket Mass (kg) [Minimize]")
    ax1.set_ylabel(f"Peak 3-Axis Stress under {load_kg:.0f} kg (MPa) [Minimize]")
    ax1.set_title("Multi-Objective Pareto Front (Mass vs. Stress)", fontweight="bold")
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(fontsize=7.5, loc="best")

    axes_names = [s["axis"] for s in r_steps]
    axes_stress = [s["max_vm_mpa"] for s in r_steps]
    bars = ax2.bar(axes_names, axes_stress, color=["#1d4ed8", "#0284c7", "#059669"], edgecolor="#0f172a", width=0.52)
    ax2.axhline(mat["sy_mpa"], color="#dc2626", ls="--", lw=1.3, label=f"Yield Limit ({mat['sy_mpa']:.0f} MPa)")
    for b, val in zip(bars, axes_stress):
        ax2.text(b.get_x() + b.get_width() / 2.0, val + 6, f"{val:.1f} MPa\nSF {mat['sy_mpa']/max(val,1e-6):.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, max(mat["sy_mpa"] * 1.15, max(axes_stress) * 1.25))
    ax2.set_ylabel("Peak von Mises Stress (MPa)")
    ax2.set_title(f"Final Remesh 3-Axis Verification (f1={r_f1:.0f} Hz, ${remesh_cost['total_usd']:.2f})", fontweight="bold")
    ax2.grid(True, axis="y", ls=":", alpha=0.5)
    ax2.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(pareto_png, dpi=160)
    plt.close(fig)

    # Save structured JSON
    summary_json = {
        "job_id": job_id,
        "material": mat["name"],
        "constraints": {
            "load_kg": load_kg,
            "min_freq_hz": min_freq_hz,
            "min_life_cycles": min_life_cycles,
            "max_weight_kg": max_weight_kg,
            "max_cost_usd": max_cost_usd,
            "rv_fmax_hz": rv_fmax_hz,
            "max_attachments": 4,
        },
        "selected_pareto_knee": best["id"],
        "pareto_count": len(pareto_recs),
        "feasible_count": sum(1 for r in records if r["feasible"]),
        "total_candidates": len(records),
        "final_verified": final_verified,
        "candidates": [{k: v for k, v in r.items() if k != "psd"} for r in records],
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (post_dir / "optimization_results.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    # Build Markdown + PDF report
    cand_rows = "\n".join(
        f"| `{r['id']}` | {r['strategy']} | {r['mass_kg']:.3f} | \\${r['cost_usd']:.2f} | {r['f1_hz']:.0f} | "
        f"{r['peak_stress_mpa']:.1f} | {r['yield_sf']:.2f} | `{r['rv_life_cycles']:.2e}` | "
        f"{'PASS' if r['feasible'] else 'FAIL'} | {'**Pareto**' if r['pareto'] else '—'} |"
        for r in records
    )
    md_report = f"""# 3D L-Bracket Multi-Objective CAE Optimization Report

> [!NOTE]
> **Agentic CAE Platform Run (`{job_id}`):** Optimized a 3D **{mat['name']}** twin-gusseted L-bracket across **{len(records)} PyGeM 3D FFD candidates** using **OpenCASCADE/Gmsh (`C3D10`)**, **CalculiX** (3-axis static + modal FEA), and **Dirlik/`pyLife` Random-Vibration Fatigue** (`0–{rv_fmax_hz:.0f} Hz`), followed by clean CAD rebuild & remesh verification.

## 1. Final Verified Design Scorecard

| Requirement | Target | Selected Pareto Knee (`{best['id']}`) | Clean CAD Remesh (`C3D10`) | Status |
| :--- | :---: | :---: | :---: | :---: |
| 3-Axis Load (`{load_kg:.0f} kg` = `{load_n:.0f} N`) | < {mat['sy_mpa']:.0f} MPa | {best['peak_stress_mpa']:.1f} MPa (SF {best['yield_sf']:.2f}) | **{final_verified['peak_stress_mpa']:.1f} MPa (SF {final_verified['yield_sf']:.2f})** | **{'PASS' if final_verified['peak_stress_mpa'] < mat['sy_mpa'] else 'FAIL'}** |
| First Natural Frequency (`f1`) | >= {min_freq_hz:.0f} Hz | {best['f1_hz']:.0f} Hz | **{final_verified['f1_hz']:.0f} Hz** | **{'PASS' if final_verified['f1_hz'] >= min_freq_hz else 'FAIL'}** |
| Random Vibration Fatigue (`0–{rv_fmax_hz:.0f} Hz`) | >= {min_life_cycles:,.0f} cyc | `{best['rv_life_cycles']:.2e}` | **`{final_verified['rv_life_cycles']:.2e}` cyc** | **{'PASS' if final_verified['rv_life_cycles'] >= min_life_cycles else 'FAIL'}** |
| Bracket Weight | <= {max_weight_kg:.2f} kg | {best['mass_kg']:.3f} kg | **{final_verified['mass_kg']:.3f} kg** | **{'PASS' if final_verified['mass_kg'] <= max_weight_kg else 'FAIL'}** |
| Estimated Unit Cost (10k/yr DFM) | <= \\${max_cost_usd:.2f} | \\${best['cost_usd']:.2f} | **\\${final_verified['cost_usd']:.2f}** | **{'PASS' if final_verified['cost_usd'] <= max_cost_usd else 'FAIL'}** |
| Attachment Points | <= 4 | 4 (`Ø9 mm`) | **4 (`Ø9 mm`)** | **PASS** |

![Pareto Frontier and 3-Axis Stress Verification]({pareto_png})

## 2. PyGeM Morphing Optimization History

| Design ID | Strategy | Mass (kg) | Cost | f1 (Hz) | Peak σ (MPa) | Yield SF | RV Life (cyc) | Feasible | Pareto |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{cand_rows}
| **`Final_Remesh`** | **Clean OpenCASCADE C3D10** | **{final_verified['mass_kg']:.3f}** | **\\${final_verified['cost_usd']:.2f}** | **{final_verified['f1_hz']:.0f}** | **{final_verified['peak_stress_mpa']:.1f}** | **{final_verified['yield_sf']:.2f}** | **`{final_verified['rv_life_cycles']:.2e}`** | **{'PASS' if final_verified['feasible'] else 'FAIL'}** | **Verified** |

## 3. Final Manufacturable Dimensions & Artifacts
- **Envelope:** `Lb = {final_verified['dimensions_mm']['Lb']} mm`, `Hv = {final_verified['dimensions_mm']['Hv']} mm`, `W = {final_verified['dimensions_mm']['W']} mm`
- **Wall / Gusset Thicknesses:** `tb = {final_verified['dimensions_mm']['tb']} mm`, `tv = {final_verified['dimensions_mm']['tv']} mm`, `tg = {final_verified['dimensions_mm']['tg']} mm`
- **Exported CAD:** `cad/optimized_bracket.step`, `cad/optimized_bracket.stl`
"""
    (post_dir / "optimization_report.md").write_text(md_report, encoding="utf-8")
    pdf_info = report_engine.generate_job_report_pdf(job_id=job_id, custom_markdown=md_report)

    job_store.update_stage(
        job_id,
        "optimization",
        {
            "material": mat["name"],
            "total_candidates": len(records),
            "feasible_count": summary_json["feasible_count"],
            "pareto_count": summary_json["pareto_count"],
            "selected_knee": best["id"],
            "pareto_plot": "post/pareto_front.png",
            "step_file": "cad/optimized_bracket.step",
            "stl_file": "cad/optimized_bracket.stl",
            "report_pdf": pdf_info["report_pdf"],
        },
        overall_status="completed",
        kpis={
            "final_mass_kg": final_verified["mass_kg"],
            "final_cost_usd": final_verified["cost_usd"],
            "final_f1_hz": final_verified["f1_hz"],
            "final_peak_stress_mpa": final_verified["peak_stress_mpa"],
            "final_yield_sf": final_verified["yield_sf"],
            "final_rv_life_cycles": round(final_verified["rv_life_cycles"], 1),
            "all_constraints_met": final_verified["feasible"],
        },
    )

    return {
        **summary_json,
        "artifacts": {
            "pareto_plot": "post/pareto_front.png",
            "report_pdf": pdf_info["report_pdf"],
            "step_file": "cad/optimized_bracket.step",
            "stl_file": "cad/optimized_bracket.stl",
            "results_json": "post/optimization_results.json",
        },
    }
