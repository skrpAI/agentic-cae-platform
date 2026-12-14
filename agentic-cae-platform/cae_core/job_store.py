"""Standardized CAE job workspace manager (`jobs/<job_id>/{job.json,cad,mesh,solver,post}`)."""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PLATFORM_ROOT = Path(__file__).resolve().parent.parent
JOBS_ROOT = Path(os.environ.get("CAE_JOBS_DIR", str(PLATFORM_ROOT / "jobs"))).resolve()
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")
SUBDIRS = ("cad", "mesh", "solver", "post")


def sanitize_name(name: str, default: str = "cae_job") -> str:
    cleaned = SAFE_NAME_RE.sub("_", (name or "").strip()).strip("_")
    return (cleaned or default)[:48]


def create_job(name: str = "cae_job", job_type: str = "workflow", metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """Create a new standardized job directory with `cad/`, `mesh/`, `solver/`, `post/` and `job.json`."""
    JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    stem = sanitize_name(name)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    job_id = f"{ts}_{stem}_{uuid.uuid4().hex[:6]}"
    job_dir = (JOBS_ROOT / job_id).resolve()
    job_dir.mkdir(parents=True, exist_ok=True)
    for sub in SUBDIRS:
        (job_dir / sub).mkdir(exist_ok=True)

    manifest: dict[str, Any] = {
        "job_id": job_id,
        "name": stem,
        "job_type": job_type,
        "status": "created",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "stages": {},
        "kpis": {},
        "metadata": metadata or {},
    }
    save_manifest(job_id, manifest)
    return manifest


def resolve_job_dir(job_id: str) -> Path:
    if not job_id or "/" in job_id or "\\" in job_id or ".." in job_id:
        raise ValueError(f"Invalid job_id: {job_id!r}")
    job_dir = (JOBS_ROOT / job_id).resolve()
    if job_dir.parent != JOBS_ROOT or not job_dir.is_dir():
        raise FileNotFoundError(f"Job not found: {job_id}")
    return job_dir


def safe_job_path(job_id: str, rel_path: str) -> Path:
    job_dir = resolve_job_dir(job_id)
    if not rel_path or rel_path.startswith("/") or "\\" in rel_path:
        raise ValueError(f"Invalid relative path: {rel_path!r}")
    target = (job_dir / rel_path).resolve()
    if job_dir not in target.parents:
        raise ValueError(f"Path escapes job directory: {rel_path!r}")
    return target


def load_manifest(job_id: str) -> dict[str, Any]:
    job_dir = resolve_job_dir(job_id)
    manifest_path = job_dir / "job.json"
    if not manifest_path.is_file():
        return {"job_id": job_id, "status": "unknown", "stages": {}, "kpis": {}}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def save_manifest(job_id: str, manifest: dict[str, Any]) -> dict[str, Any]:
    job_dir = resolve_job_dir(job_id)
    manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    (job_dir / "job.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def update_stage(
    job_id: str,
    stage: str,
    stage_data: dict[str, Any],
    overall_status: str | None = None,
    kpis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest = load_manifest(job_id)
    manifest.setdefault("stages", {})[stage] = {
        **stage_data,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if overall_status:
        manifest["status"] = overall_status
    if kpis:
        manifest.setdefault("kpis", {}).update(kpis)
    return save_manifest(job_id, manifest)


def list_jobs(limit: int = 25) -> list[dict[str, Any]]:
    if not JOBS_ROOT.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for child in sorted(JOBS_ROOT.iterdir(), reverse=True):
        if not child.is_dir():
            continue
        mp = child / "job.json"
        if mp.is_file():
            try:
                out.append(json.loads(mp.read_text(encoding="utf-8")))
                continue
            except Exception:
                pass
        out.append({"job_id": child.name, "status": "unknown"})
        if len(out) >= limit:
            break
    return out[:limit]


def list_job_files(job_id: str) -> list[dict[str, Any]]:
    job_dir = resolve_job_dir(job_id)
    files = []
    for p in sorted(job_dir.rglob("*")):
        if p.is_file():
            files.append(
                {
                    "rel_path": str(p.relative_to(job_dir)),
                    "size_bytes": p.stat().st_size,
                }
            )
    return files


def read_job_file(job_id: str, rel_path: str, max_chars: int = 25000) -> dict[str, Any]:
    target = safe_job_path(job_id, rel_path)
    if not target.is_file():
        raise FileNotFoundError(f"File '{rel_path}' not found in job '{job_id}'.")
    content = target.read_text(encoding="utf-8", errors="replace")
    truncated = len(content) > max_chars
    return {
        "job_id": job_id,
        "rel_path": rel_path,
        "size_bytes": target.stat().st_size,
        "truncated": truncated,
        "content": content[:max_chars] if truncated else content,
    }
