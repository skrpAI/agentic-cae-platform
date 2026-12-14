"""Post-processing engine (Matplotlib/PyVista summary visuals + Google Drive archival)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import job_store


def generate_job_summary_plot(job_id: str) -> dict[str, Any]:
    """Generate an automated engineering summary PNG in `jobs/<job_id>/post/summary_plot.png`."""
    job_dir = job_store.resolve_job_dir(job_id)
    manifest = job_store.load_manifest(job_id)
    post_dir = job_dir / "post"
    post_dir.mkdir(exist_ok=True)
    out_png = post_dir / "summary_plot.png"

    solver_stage = manifest.get("stages", {}).get("solver", {})
    residuals_path = job_dir / "solver" / "residuals_history.json"

    if residuals_path.is_file():
        # CFD residual convergence plot
        res = json.loads(residuals_path.read_text(encoding="utf-8"))
        history = res.get("history", {})
        fig, ax = plt.subplots(figsize=(8.0, 4.4), facecolor="white")
        for field, entries in history.items():
            ts = [e["time"] for e in entries]
            vals = [max(e["initial"], 1e-16) for e in entries]
            ax.semilogy(ts, vals, lw=1.8, label=f"{field} (initial residual)")
        ax.set_xlabel("Simulation Time / Iteration")
        ax.set_ylabel("Initial Residual (log scale)")
        ax.set_title(f"OpenFOAM Residual Convergence — {job_id}", fontweight="bold")
        ax.grid(True, which="both", linestyle=":", alpha=0.5)
        ax.legend(fontsize=8.5)
        plt.tight_layout()
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
        plot_kind = "cfd_residuals"
    elif solver_stage.get("modes"):
        # FEA modal natural frequency bar chart
        modes = solver_stage["modes"]
        nums = [f"M{m['mode']}" for m in modes]
        freqs = [m["freq_hz"] for m in modes]
        fig, ax = plt.subplots(figsize=(8.0, 4.2), facecolor="white")
        bars = ax.bar(nums, freqs, color="#2563EB", edgecolor="#1E3A8A")
        for b, f in zip(bars, freqs):
            ax.text(b.get_x() + b.get_width() / 2, f, f"{f:.3f} Hz", ha="center", va="bottom", fontsize=8.5)
        ax.set_xlabel("Eigenmode")
        ax.set_ylabel("Natural Frequency (Hz)")
        ax.set_title(f"CalculiX Natural Frequencies — {job_id}", fontweight="bold")
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        plt.tight_layout()
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
        plot_kind = "fea_modal_frequencies"
    else:
        # Generic KPI summary card
        kpis = manifest.get("kpis", {})
        fig, ax = plt.subplots(figsize=(7.5, 3.6), facecolor="white")
        ax.axis("off")
        lines = [f"Job: {job_id}", f"Status: {manifest.get('status')}"] + [
            f"{k}: {v}" for k, v in kpis.items()
        ]
        ax.text(0.05, 0.92, "\n".join(lines), va="top", family="monospace", fontsize=10)
        plt.tight_layout()
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
        plot_kind = "kpi_summary"

    post_data = {
        "plot_kind": plot_kind,
        "summary_plot": str(out_png.relative_to(job_dir)),
    }
    job_store.update_stage(job_id, "post", post_data)
    return post_data


def archive_job_to_gdrive(job_id: str, parent_folder_id: str) -> dict[str, Any]:
    """Archive a completed job's key deliverables (manifest, CAD, mesh meta, logs, plots) to Google Drive."""
    if not shutil.which("gdrive"):
        raise FileNotFoundError("`gdrive` CLI is not installed or not on PATH.")
    job_dir = job_store.resolve_job_dir(job_id)

    def _run(args: list[str]) -> str:
        proc = subprocess.run(["gdrive", *args], capture_output=True, text=True, timeout=60, check=True)
        return proc.stdout.strip()

    mk_out = _run(["mutate", "mkdir", job_id, "--parent", parent_folder_id])
    import re
    m = re.search(r"\(ID:\s*([^)]+)\)", mk_out)
    if not m:
        raise RuntimeError(f"Could not parse Drive folder ID from: {mk_out}")
    drive_job_id = m.group(1)

    uploaded = []
    # Upload manifest + key artifacts (skip giant binary/mesh scratch if > 25 MB)
    for p in sorted(job_dir.rglob("*")):
        if not p.is_file() or p.stat().st_size > 25 * 1024 * 1024:
            continue
        if p.suffix in {".json", ".step", ".stl", ".inp", ".dat", ".log", ".png", ".gif", ".md"}:
            _run(["mutate", "upload", str(p), "--parent", drive_job_id])
            uploaded.append(str(p.relative_to(job_dir)))

    url = _run(["readonly", "url", drive_job_id])
    archive_info = {"drive_folder_id": drive_job_id, "drive_url": url, "uploaded_files": uploaded}
    job_store.update_stage(job_id, "archive", archive_info)
    return archive_info
