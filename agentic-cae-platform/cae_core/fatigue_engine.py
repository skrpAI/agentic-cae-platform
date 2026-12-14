"""pyLife-powered FEA fatigue solver for CalculiX (.frd) 6-component stress tensors.

Supports:
  - Equivalent stress reduction via Bosch Research `pyLife` (`signed_mises`, `mises`,
    `abs_max_principal`, `max_principal`, `tresca`).
  - Constant-amplitude cyclic loading (R-ratio) and variable-amplitude duty cycles
    via `pyLife` FourPoint Rainflow counting + residual half-cycle closure.
  - Mean-stress correction: FKM Goodman (`pylife.strength.meanstress.fkm_goodman`),
    Modified Goodman, Gerber, or None.
  - Wöhler S-N curve life & Palmgren-Miner damage (`original`, `elementary`, `haibach`).
  - Automated 3D hotspot life contour + Wöhler S-N operating-point plot (`post/fatigue_summary.png`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import job_store

SUPPORTED_EQUISTRESS = ("signed_mises", "mises", "abs_max_principal", "max_principal", "tresca")
SUPPORTED_MEANSTRESS = ("fkm_goodman", "goodman", "gerber", "none")
SUPPORTED_MINER = ("haibach", "elementary", "original")


def get_fatigue_info() -> dict[str, Any]:
    try:
        import pylife
        ver = getattr(pylife, "__version__", "installed")
        ok = True
    except ImportError:
        ver = None
        ok = False
    return {
        "engine": "pyLife (Bosch Research) — S-N / Wöhler / Rainflow / FKM Mean-Stress",
        "pylife_installed": ok,
        "pylife_version": ver,
        "equistress_methods": list(SUPPORTED_EQUISTRESS),
        "meanstress_methods": list(SUPPORTED_MEANSTRESS),
        "miner_rules": list(SUPPORTED_MINER),
    }


def parse_frd_stress_tensors(frd_path: Path, stress_unit: str = "Pa") -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Parse nodal coordinates and the final STRESS block (S11..S13) from a CalculiX ASCII .frd file.

    Returns:
        node_ids: (M,) int64 array of nodes present in the STRESS block
        coords: (M, 3) float64 array of node coordinates
        stress_df: DataFrame with columns ['S11', 'S22', 'S33', 'S12', 'S23', 'S13'] in MPa
    """
    if not frd_path.is_file():
        raise FileNotFoundError(f"FRD file not found: {frd_path}")

    scale = 1e-6 if stress_unit.strip().lower() == "pa" else 1.0

    coord_map: dict[int, tuple[float, float, float]] = {}
    in_nodes = False
    in_stress = False
    last_stress: dict[int, tuple[float, float, float, float, float, float]] = {}
    curr_stress: dict[int, tuple[float, float, float, float, float, float]] = {}

    with frd_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            if raw.startswith("    2C"):
                in_nodes = True
                continue
            if in_nodes:
                if raw.startswith(" -3"):
                    in_nodes = False
                elif raw.startswith(" -1"):
                    nid = int(raw[3:13])
                    coord_map[nid] = (float(raw[13:25]), float(raw[25:37]), float(raw[37:49]))
                continue

            if raw.startswith(" -4") and "STRESS" in raw:
                in_stress = True
                curr_stress = {}
                continue

            if in_stress:
                if raw.startswith(" -3"):
                    in_stress = False
                    if curr_stress:
                        last_stress = curr_stress
                elif raw.startswith(" -1"):
                    nid = int(raw[3:13])
                    # CalculiX FRD STRESS order: SXX, SYY, SZZ, SXY, SYZ, SZX
                    sxx = float(raw[13:25]) * scale
                    syy = float(raw[25:37]) * scale
                    szz = float(raw[37:49]) * scale
                    sxy = float(raw[49:61]) * scale
                    syz = float(raw[61:73]) * scale
                    szx = float(raw[73:85]) * scale
                    curr_stress[nid] = (sxx, syy, szz, sxy, syz, szx)

    if not last_stress:
        raise ValueError(f"No STRESS tensor block found in {frd_path.name}. Ensure *EL FILE -> S was requested.")

    nids = np.array(sorted(last_stress.keys()), dtype=np.int64)
    coords = np.array([coord_map.get(int(n), (0.0, 0.0, 0.0)) for n in nids], dtype=np.float64)
    rows = [last_stress[int(n)] for n in nids]
    # pyLife expects columns: S11, S22, S33, S12, S13, S23
    stress_df = pd.DataFrame(rows, columns=["S11", "S22", "S33", "S12", "S23", "S13"], index=nids)
    stress_df = stress_df[["S11", "S22", "S33", "S12", "S13", "S23"]]
    return nids, coords, stress_df


def _compute_equistress_mpa(stress_df: pd.DataFrame, method: str) -> np.ndarray:
    import pylife.stress.equistress  # noqa: F401 - registers pandas accessor

    m = method.strip().lower()
    if m == "signed_mises":
        return np.asarray(stress_df.equistress.signed_mises_abs_max_principal(), dtype=np.float64)
    if m == "mises":
        return np.asarray(stress_df.equistress.mises(), dtype=np.float64)
    if m == "abs_max_principal":
        return np.asarray(stress_df.equistress.abs_max_principal(), dtype=np.float64)
    if m == "max_principal":
        return np.asarray(stress_df.equistress.max_principal(), dtype=np.float64)
    if m == "tresca":
        return np.asarray(stress_df.equistress.tresca(), dtype=np.float64)
    raise ValueError(f"Unsupported equistress method {method!r}. Use one of {SUPPORTED_EQUISTRESS}.")


def _apply_meanstress(
    amp: np.ndarray,
    mean: np.ndarray,
    method: str,
    uts_mpa: float,
    fkm_m: float,
) -> np.ndarray:
    """Transform (amplitude, mean) MPa to equivalent fully-reversed (R=-1) stress amplitude."""
    m = method.strip().lower()
    if m == "none":
        return amp.copy()
    if m == "fkm_goodman":
        import pylife.strength.meanstress as ms

        transformed = ms.fkm_goodman(
            pd.Series(amp),
            pd.Series(mean),
            M=fkm_m,
            M2=fkm_m / 3.0,
            R_goal=-1.0,
        )
        return np.maximum(np.asarray(transformed, dtype=np.float64), 0.0)
    if m == "goodman":
        # Tensile mean stress reduces allowable amplitude; compressive mean treated conservatively as 0
        pos_mean = np.clip(mean, 0.0, uts_mpa * 0.999)
        return amp / (1.0 - pos_mean / uts_mpa)
    if m == "gerber":
        pos_mean = np.clip(mean, 0.0, uts_mpa * 0.999)
        return amp / (1.0 - (pos_mean / uts_mpa) ** 2)
    raise ValueError(f"Unsupported meanstress method {method!r}. Use one of {SUPPORTED_MEANSTRESS}.")


def _extract_rainflow_cycles(history: list[float]) -> list[tuple[float, float, float]]:
    """Extract (amplitude_factor, mean_factor, count) cycles using pyLife FourPointDetector + residual closure."""
    import pylife.stress.rainflow as rf

    arr = np.asarray(history, dtype=np.float64)
    if arr.size < 2:
        raise ValueError("load_history must contain at least 2 points.")

    # Use pyLife FourPointDetector on turning points
    det = rf.FourPointDetector(recorder=rf.FullRecorder())
    det.process(arr)
    cycles: list[tuple[float, float, float]] = []
    col = det.recorder.collective
    if len(col) > 0:
        for fr, to in zip(col["from"].to_numpy(), col["to"].to_numpy()):
            cycles.append((0.5 * abs(to - fr), 0.5 * (to + fr), 1.0))

    # Close open residual segments as half-cycles (ASTM E1049-85) so extreme peaks are never lost
    res = np.asarray(det.residuals, dtype=np.float64)
    for k in range(len(res) - 1):
        amp = 0.5 * abs(res[k + 1] - res[k])
        mean = 0.5 * (res[k + 1] + res[k])
        if amp > 0.0:
            cycles.append((amp, mean, 0.5))

    if not cycles:
        amp = 0.5 * float(arr.max() - arr.min())
        mean = 0.5 * float(arr.max() + arr.min())
        cycles.append((amp, mean, 1.0))
    return cycles


def _plot_fatigue_summary(
    coords: np.ndarray,
    life_cycles: np.ndarray,
    hotspot_idx: int,
    hotspot_amp_mpa: float,
    hotspot_life: float,
    sd_mpa: float,
    nd_cycles: float,
    k_1: float,
    miner_rule: str,
    design_life: float,
    is_block_life: bool,
    out_png: Path,
    job_id: str,
) -> None:
    fig = plt.figure(figsize=(12.5, 4.8), facecolor="white")

    # Left: 3D nodal log10(life) contour
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    cap_life = 1e9
    log_life = np.log10(np.clip(life_cycles, 1.0, cap_life))
    stride = max(1, len(coords) // 4500)
    sc = ax1.scatter(
        coords[::stride, 0],
        coords[::stride, 1],
        coords[::stride, 2],
        c=log_life[::stride],
        cmap="turbo_r",
        s=10,
        alpha=0.88,
        vmin=min(3.0, float(log_life.min())),
        vmax=9.0,
    )
    hs = coords[hotspot_idx]
    ax1.scatter([hs[0]], [hs[1]], [hs[2]], color="#DC2626", marker="*", s=160, edgecolor="black", zorder=10, label="Critical Hotspot")
    cbar = fig.colorbar(sc, ax=ax1, shrink=0.72, pad=0.08)
    unit_lbl = "Blocks" if is_block_life else "Cycles"
    cbar.set_label(f"log10({unit_lbl} to Failure)", fontsize=8.5)
    ax1.set_title(f"3D Fatigue Life Contour ({unit_lbl})\nMin Life = {hotspot_life:.3e} {unit_lbl.lower()}", fontweight="bold", fontsize=10)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.view_init(elev=24, azim=-52)
    ax1.legend(loc="upper left", fontsize=8)

    # Right: Wöhler S-N curve + hotspot operating point
    ax2 = fig.add_subplot(1, 2, 2)
    n_low = np.logspace(3, math.log10(nd_cycles), 60)
    s_low = sd_mpa * (nd_cycles / n_low) ** (1.0 / k_1)
    n_high = np.logspace(math.log10(nd_cycles), 9, 60)
    if miner_rule == "original":
        s_high = np.full_like(n_high, sd_mpa)
    elif miner_rule == "elementary":
        s_high = sd_mpa * (nd_cycles / n_high) ** (1.0 / k_1)
    else:  # haibach: k_2 = 2*k_1 - 1
        k_2 = 2.0 * k_1 - 1.0
        s_high = sd_mpa * (nd_cycles / n_high) ** (1.0 / k_2)

    ax2.loglog(n_low, s_low, color="#1D4ED8", lw=2.2, label=f"Wöhler S-N (k₁={k_1}, SD={sd_mpa} MPa @ ND={nd_cycles:.0e})")
    ax2.loglog(n_high, s_high, color="#1D4ED8", lw=2.0, linestyle="--", label=f"Miner {miner_rule.title()} extension")
    ax2.axvline(design_life, color="#059669", linestyle=":", lw=1.6, label=f"Design Target ({design_life:.0e})")
    ax2.scatter(
        [min(max(hotspot_life, 1e3), 1e9)],
        [max(hotspot_amp_mpa, 1.0)],
        color="#DC2626",
        marker="*",
        s=150,
        zorder=6,
        label=f"Hotspot (σa,eq={hotspot_amp_mpa:.1f} MPa)",
    )
    ax2.set_xlabel("Cycles to Failure N (log scale)")
    ax2.set_ylabel("Equivalent Stress Amplitude σa,eq (MPa)")
    ax2.set_title(f"Wöhler S-N Curve & Critical Hotspot — {job_id}", fontweight="bold", fontsize=10)
    ax2.grid(True, which="both", linestyle=":", alpha=0.5)
    ax2.legend(loc="lower left", fontsize=8)

    plt.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_fatigue_on_job(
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
    """Run pyLife stress-life fatigue evaluation directly on a completed CalculiX static FEA job.

    Args:
        job_id: Existing job ID containing a CalculiX `.frd` file with a STRESS block.
        sd_mpa: Endurance limit stress amplitude at knee point ND (MPa).
        nd_cycles: Wöhler knee cycle count ND.
        k_1: Wöhler S-N slope exponent above SD.
        uts_mpa: Ultimate tensile strength (MPa, used for Goodman/Gerber).
        fkm_m: FKM mean-stress sensitivity M (default 0.3 for steel).
        equistress_method: 'signed_mises', 'mises', 'abs_max_principal', 'max_principal', or 'tresca'.
        meanstress_method: 'fkm_goodman', 'goodman', 'gerber', or 'none'.
        miner_rule: 'haibach', 'elementary', or 'original'.
        load_ratio_r: Stress ratio R = sigma_min / sigma_max for constant-amplitude loading (ignored if load_history set).
        load_scale: Multiplier applied to FEA stress tensor (e.g., to evaluate a higher/lower load level without re-solving FEA).
        load_history: Optional variable-amplitude load-scale time series for pyLife Rainflow + Palmgren-Miner damage.
        design_life_cycles: Target cycles (or blocks) used to compute fatigue safety factor.
        stress_unit: Unit of stress in CalculiX .frd ('Pa' or 'MPa').
    """
    import pylife.materiallaws  # noqa: F401 - registers .woehler accessor

    if miner_rule not in SUPPORTED_MINER:
        raise ValueError(f"Unsupported miner_rule {miner_rule!r}. Use one of {SUPPORTED_MINER}.")

    job_dir = job_store.resolve_job_dir(job_id)
    solver_dir = job_dir / "solver"
    frd_files = sorted(solver_dir.glob("*.frd"))
    if not frd_files:
        raise FileNotFoundError(f"No CalculiX .frd file found in {solver_dir}. Run static FEA first.")
    frd_path = frd_files[0]

    nids, coords, stress_df = parse_frd_stress_tensors(frd_path, stress_unit=stress_unit)
    eq_unit_mpa = _compute_equistress_mpa(stress_df, equistress_method) * float(load_scale)

    # Configure pyLife WoehlerCurve with chosen Miner modification
    base_wc = pd.Series({"SD": float(sd_mpa), "ND": float(nd_cycles), "k_1": float(k_1)}).woehler
    if miner_rule == "haibach":
        wc = base_wc.miner_haibach()
    elif miner_rule == "elementary":
        wc = base_wc.miner_elementary()
    else:
        wc = base_wc.miner_original()

    allowable_design_mpa = float(wc.basquin_load(float(design_life_cycles)))
    if miner_rule == "original" and design_life_cycles >= nd_cycles:
        allowable_design_mpa = float(sd_mpa)

    is_block_life = bool(load_history is not None)
    rainflow_cycles_summary: list[dict[str, float]] | None = None

    if is_block_life:
        cycles = _extract_rainflow_cycles(load_history or [])
        rainflow_cycles_summary = [
            {"amp_factor": round(a, 5), "mean_factor": round(m, 5), "count": c} for a, m, c in cycles
        ]
        total_damage = np.zeros(len(nids), dtype=np.float64)
        peak_eq_amp = np.zeros(len(nids), dtype=np.float64)

        for amp_f, mean_f, count in cycles:
            s_amp = np.abs(eq_unit_mpa) * amp_f
            s_mean = eq_unit_mpa * mean_f
            s_eq_amp = _apply_meanstress(s_amp, s_mean, meanstress_method, uts_mpa, fkm_m)
            peak_eq_amp = np.maximum(peak_eq_amp, s_eq_amp)
            # Compute cycles to failure per node via pyLife WoehlerCurve
            n_fail = np.asarray(wc.cycles(pd.Series(np.maximum(s_eq_amp, 1e-9))), dtype=np.float64)
            n_fail = np.where(np.isfinite(n_fail) & (n_fail > 0), n_fail, np.inf)
            total_damage += count / n_fail

        life_arr = np.where(total_damage > 0.0, 1.0 / total_damage, np.inf)
        damage_arr = total_damage
        amp_ref_arr = peak_eq_amp
        # Block safety factor scaled against target blocks (`design_life_cycles`)
        # For damage scaling D ~ SF^(-k_1) -> SF ~ (1 / (design_blocks * D))^(1/k_1)
        sf_arr = np.where(
            damage_arr > 0.0,
            np.power(1.0 / np.maximum(design_life_cycles * damage_arr, 1e-30), 1.0 / k_1),
            np.inf,
        )
    else:
        # Constant-amplitude cyclic loading at stress ratio R = sigma_min / sigma_max
        s_max = eq_unit_mpa
        s_min = float(load_ratio_r) * s_max
        s_amp = 0.5 * np.abs(s_max - s_min)
        s_mean = 0.5 * (s_max + s_min)
        s_eq_amp = _apply_meanstress(s_amp, s_mean, meanstress_method, uts_mpa, fkm_m)
        n_fail = np.asarray(wc.cycles(pd.Series(np.maximum(s_eq_amp, 1e-9))), dtype=np.float64)
        life_arr = np.where(np.isfinite(n_fail) & (n_fail > 0), n_fail, np.inf)
        damage_arr = float(design_life_cycles) / life_arr
        amp_ref_arr = s_eq_amp
        sf_arr = np.where(s_eq_amp > 1e-9, allowable_design_mpa / s_eq_amp, np.inf)

    # Identify critical hotspot (highest damage / lowest life / highest equivalent amplitude)
    if np.any(damage_arr > 0):
        hotspot_idx = int(np.argmax(damage_arr))
    else:
        hotspot_idx = int(np.argmax(amp_ref_arr))

    hotspot_node = int(nids[hotspot_idx])
    hotspot_coords = [round(float(v), 6) for v in coords[hotspot_idx]]
    hotspot_amp = float(amp_ref_arr[hotspot_idx])
    hotspot_life = float(life_arr[hotspot_idx])
    hotspot_damage = float(damage_arr[hotspot_idx])
    hotspot_sf = float(sf_arr[hotspot_idx])

    fatigue_verdict = (
        "INFINITE_LIFE"
        if not math.isfinite(hotspot_life) or hotspot_life >= 1e9
        else ("PASS" if hotspot_life >= design_life_cycles else "FAIL")
    )

    post_dir = job_dir / "post"
    post_dir.mkdir(exist_ok=True)
    plot_path = post_dir / "fatigue_summary.png"
    _plot_fatigue_summary(
        coords=coords,
        life_cycles=life_arr,
        hotspot_idx=hotspot_idx,
        hotspot_amp_mpa=hotspot_amp,
        hotspot_life=hotspot_life,
        sd_mpa=sd_mpa,
        nd_cycles=nd_cycles,
        k_1=k_1,
        miner_rule=miner_rule,
        design_life=design_life_cycles,
        is_block_life=is_block_life,
        out_png=plot_path,
        job_id=job_id,
    )

    # Save top-10 critical nodes table
    top_order = np.argsort(-amp_ref_arr)[:10]
    top_hotspots = [
        {
            "node_id": int(nids[i]),
            "coords_m": [round(float(v), 5) for v in coords[i]],
            "eq_stress_amp_mpa": round(float(amp_ref_arr[i]), 3),
            "life": float(f"{life_arr[i]:.4e}") if math.isfinite(life_arr[i]) else None,
            "damage": float(f"{damage_arr[i]:.4e}"),
            "safety_factor": round(float(sf_arr[i]), 3) if math.isfinite(sf_arr[i]) else None,
        }
        for i in top_order
    ]

    result = {
        "job_id": job_id,
        "frd_file": str(frd_path.relative_to(job_dir)),
        "num_nodes_evaluated": int(len(nids)),
        "loading_mode": "variable_amplitude_rainflow" if is_block_life else "constant_amplitude",
        "parameters": {
            "sd_mpa": sd_mpa,
            "nd_cycles": nd_cycles,
            "k_1": k_1,
            "uts_mpa": uts_mpa,
            "fkm_m": fkm_m,
            "equistress_method": equistress_method,
            "meanstress_method": meanstress_method,
            "miner_rule": miner_rule,
            "load_ratio_r": None if is_block_life else load_ratio_r,
            "load_scale": load_scale,
            "design_life_cycles": design_life_cycles,
        },
        "rainflow_cycles": rainflow_cycles_summary,
        "verdict": fatigue_verdict,
        "hotspot": {
            "node_id": hotspot_node,
            "coords_m": hotspot_coords,
            "eq_stress_amp_mpa": round(hotspot_amp, 4),
            "min_life": hotspot_life if math.isfinite(hotspot_life) else None,
            "max_damage": hotspot_damage,
            "min_safety_factor": round(hotspot_sf, 4) if math.isfinite(hotspot_sf) else None,
        },
        "top_10_hotspots": top_hotspots,
        "summary_plot": str(plot_path.relative_to(job_dir)),
    }

    (post_dir / "fatigue_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    job_store.update_stage(
        job_id,
        "fatigue",
        result,
        kpis={
            "fatigue_verdict": fatigue_verdict,
            "fatigue_hotspot_node": hotspot_node,
            "fatigue_hotspot_amp_mpa": round(hotspot_amp, 3),
            "fatigue_min_life": hotspot_life if math.isfinite(hotspot_life) else "infinite",
            "fatigue_min_safety_factor": round(hotspot_sf, 3) if math.isfinite(hotspot_sf) else "infinite",
        },
    )
    return result
