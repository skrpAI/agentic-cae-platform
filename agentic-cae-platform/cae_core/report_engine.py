"""Publication-grade HTML & PDF report generator for any CAE job.

Uses headless Chromium/Google Chrome when available (honoring CSS @page headers/footers),
with an automatic pure-Python Matplotlib multi-page PDF fallback so PDF generation works
inside minimal Docker containers too.
"""

from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import markdown
import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from . import job_store, post_engine


def _find_chrome_binary() -> str | None:
    for candidate in (
        "/usr/bin/google-chrome",
        "/usr/bin/google-chrome-stable",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ):
        if Path(candidate).is_file():
            return candidate
    for name in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _markdown_to_print_html(md_text: str, title: str, base_dir: Path | None = None) -> str:
    text = md_text.replace(r"\$", "$")

    # Render GitHub-style > [!NOTE] callouts with inner Markdown parsed
    def _callout(m: re.Match[str]) -> str:
        inner = m.group(1).replace("\n> ", " ")
        inner_html = markdown.markdown(inner, extensions=["tables", "fenced_code"])
        return f'<div class="callout">{inner_html}</div>'

    text = re.sub(r"^> \[!NOTE\]\n> (.*(?:\n> .*)*)", _callout, text, flags=re.MULTILINE)

    # Ensure blank line before list blocks following prose lines
    lines = text.splitlines()
    fixed: list[str] = []
    for line in lines:
        is_list = bool(re.match(r"^(?:- |\d+\. )", line))
        prev = fixed[-1] if fixed else ""
        prev_is_list = bool(re.match(r"^(?:- |\d+\. |\s+)", prev))
        if is_list and prev.strip() and not prev_is_list:
            fixed.append("")
        fixed.append(line)
    text = "\n".join(fixed)

    # Embed local PNG images as base64 data URIs
    def _embed_img(m: re.Match[str]) -> str:
        alt, raw_path = m.group(1), m.group(2)
        p = Path(raw_path)
        if not p.is_absolute() and base_dir is not None:
            p = (base_dir / raw_path).resolve()
        if p.is_file():
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            return f'<figure><img src="data:image/png;base64,{b64}" alt="{alt}" /><figcaption>{alt}</figcaption></figure>'
        return m.group(0)

    text = re.sub(r"!\[([^\]]*)\]\(([^)]+\.png)\)", _embed_img, text)
    body_html = markdown.markdown(text, extensions=["tables", "fenced_code"])
    body_html = re.sub(r"10\^\{?(\d+)\}?", r"10<sup>\1</sup>", body_html)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>{title}</title>
  <style>
    @page {{
      size: Letter;
      margin: 0.58in 0.58in 0.65in 0.58in;
      @bottom-left {{
        content: "Agentic CAE Platform — {title}";
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        font-size: 8pt;
        color: #64748b;
      }}
      @bottom-right {{
        content: "Page " counter(page) " of " counter(pages);
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        font-size: 8pt;
        color: #64748b;
      }}
    }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      font-size: 9.4pt;
      line-height: 1.46;
      color: #0f172a;
      margin: 0;
    }}
    h1 {{ font-size: 17pt; color: #0f172a; border-bottom: 2.5px solid #1d4ed8; padding-bottom: 6px; margin: 0 0 12px 0; }}
    h2 {{ font-size: 12pt; color: #1e3a8a; margin: 16px 0 7px 0; padding-bottom: 3px; border-bottom: 1px solid #cbd5e1; break-after: avoid; }}
    h3 {{ font-size: 10.2pt; color: #1e293b; margin: 11px 0 5px 0; break-after: avoid; }}
    p {{ margin: 5px 0 8px 0; }}
    ul, ol {{ margin: 4px 0 8px 0; padding-left: 18px; }}
    li {{ margin-bottom: 3px; }}
    .callout {{ background: #eff6ff; border-left: 4px solid #2563eb; padding: 9px 12px; border-radius: 4px; margin: 10px 0 12px 0; font-size: 9.2pt; color: #1e3a8a; break-inside: avoid; }}
    .callout p {{ margin: 0; }}
    .callout code {{ background: rgba(37, 99, 235, 0.12); color: #1e3a8a; }}
    code {{ font-family: "JetBrains Mono", Consolas, monospace; font-size: 8.3pt; background: #f1f5f9; padding: 1px 3.5px; border-radius: 3px; color: #0f172a; }}
    table {{ width: 100%; border-collapse: collapse; margin: 8px 0 12px 0; font-size: 8.1pt; break-inside: avoid; }}
    th {{ background: #1e3a8a; color: #ffffff; font-weight: 600; padding: 5.5px 6px; border: 1px solid #1e3a8a; text-align: center; }}
    th code {{ background: rgba(255, 255, 255, 0.16); color: #ffffff; }}
    td {{ padding: 4.5px 6px; border: 1px solid #cbd5e1; vertical-align: middle; }}
    tr:nth-child(even) td {{ background: #f8fafc; }}
    figure {{ margin: 10px 0 12px 0; text-align: center; break-inside: avoid; }}
    figure img {{ max-width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 4px; }}
    figcaption {{ margin-top: 4px; font-size: 8.2pt; color: #475569; font-style: italic; }}
  </style>
</head>
<body>
{body_html}
</body>
</html>
"""


def _fallback_matplotlib_pdf(title: str, md_text: str, image_paths: list[Path], out_pdf: Path) -> None:
    """Pure-Python multi-page PDF fallback when Chrome/Chromium is not installed."""
    plain = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", md_text)
    plain = re.sub(r"[#*`>]", "", plain)
    wrapped: list[str] = []
    for para in plain.splitlines():
        if not para.strip():
            wrapped.append("")
        else:
            wrapped.extend(textwrap.wrap(para, width=92))

    with PdfPages(out_pdf) as pdf:
        lines_per_page = 46
        for start in range(0, max(1, len(wrapped)), lines_per_page):
            chunk = wrapped[start : start + lines_per_page]
            fig = plt.figure(figsize=(8.5, 11.0), facecolor="white")
            fig.text(0.07, 0.94, title, fontsize=14, fontweight="bold", color="#1e3a8a")
            fig.text(0.07, 0.90, "\n".join(chunk), fontsize=8.5, va="top", family="monospace", color="#0f172a")
            fig.text(0.07, 0.03, "Generated by Agentic CAE Platform", fontsize=8, color="#64748b")
            pdf.savefig(fig)
            plt.close(fig)

        for img_path in image_paths:
            if not img_path.is_file():
                continue
            fig = plt.figure(figsize=(8.5, 11.0), facecolor="white")
            ax = fig.add_axes([0.06, 0.14, 0.88, 0.74])
            ax.imshow(mpimg.imread(img_path))
            ax.axis("off")
            fig.text(0.5, 0.09, img_path.stem.replace("_", " ").title(), ha="center", fontsize=10, color="#334155")
            fig.text(0.07, 0.03, "Generated by Agentic CAE Platform", fontsize=8, color="#64748b")
            pdf.savefig(fig)
            plt.close(fig)


def render_markdown_to_pdf(
    md_text: str,
    out_pdf: Path,
    title: str = "CAE Engineering Report",
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Render Markdown (+ embedded PNG figures) into a polished PDF."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    html_path = out_pdf.with_suffix(".html")
    html = _markdown_to_print_html(md_text, title=title, base_dir=base_dir)
    html_path.write_text(html, encoding="utf-8")

    chrome = _find_chrome_binary()
    renderer = "matplotlib_fallback"
    if chrome:
        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            html_path.as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        if proc.returncode == 0 and out_pdf.is_file() and out_pdf.stat().st_size > 1000:
            renderer = "headless_chrome"

    if renderer != "headless_chrome":
        img_paths: list[Path] = []
        for _, raw_p in re.findall(r"!\[([^\]]*)\]\(([^)]+\.png)\)", md_text):
            p = Path(raw_p)
            if not p.is_absolute() and base_dir is not None:
                p = (base_dir / raw_p).resolve()
            if p.is_file():
                img_paths.append(p)
        _fallback_matplotlib_pdf(title=title, md_text=md_text, image_paths=img_paths, out_pdf=out_pdf)

    return {
        "pdf_path": str(out_pdf),
        "html_path": str(html_path),
        "renderer": renderer,
        "size_kb": round(out_pdf.stat().st_size / 1024.0, 1),
    }


def generate_job_report_pdf(job_id: str, custom_markdown: str | None = None) -> dict[str, Any]:
    """Generate a full Markdown + HTML + PDF engineering report for an existing CAE job."""
    job_dir = job_store.resolve_job_dir(job_id)
    manifest = job_store.load_manifest(job_id)
    post_dir = job_dir / "post"
    post_dir.mkdir(exist_ok=True)

    # Ensure at least one summary figure exists if no plots were generated yet
    pngs = sorted(post_dir.glob("*.png"))
    if not pngs:
        try:
            post_engine.generate_job_summary_plot(job_id)
            pngs = sorted(post_dir.glob("*.png"))
        except Exception:
            pngs = []

    if custom_markdown:
        md_text = custom_markdown
    else:
        existing_md = post_dir / "optimization_report.md"
        if existing_md.is_file():
            md_text = existing_md.read_text(encoding="utf-8")
        else:
            kpis = manifest.get("kpis", {})
            stages = manifest.get("stages", {})
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            rows = "\n".join(f"| `{k}` | `{v}` |" for k, v in kpis.items()) or "| `status` | `completed` |"
            stage_lines = "\n".join(
                f"- **{st.upper()}:** `{json.dumps({k: v for k, v in data.items() if k != 'updated_at_utc' and not isinstance(v, list)})[:240]}`"
                for st, data in stages.items()
            )
            img_blocks = "\n\n".join(f"![{p.stem.replace('_', ' ').title()}]({p})" for p in pngs)
            md_text = (
                f"# Agentic CAE Platform — Engineering Simulation Report\n\n"
                f"> [!NOTE]\n"
                f"> **Job ID:** `{job_id}` | **Workflow:** `{manifest.get('name', 'cae_job')}` | "
                f"**Status:** `{manifest.get('status', 'unknown')}` | **Generated:** {ts}\n\n"
                f"## 1. Key Performance Indicators (KPIs)\n\n"
                f"| Metric | Value |\n| :--- | :--- |\n{rows}\n\n"
                f"## 2. Pipeline Stage Summary\n\n{stage_lines or '- No stage metadata recorded.'}\n\n"
                f"## 3. Simulation Visuals\n\n{img_blocks or '_No figures attached._'}\n"
            )

    md_path = post_dir / "report.md"
    md_path.write_text(md_text, encoding="utf-8")
    pdf_path = post_dir / "report.pdf"
    res = render_markdown_to_pdf(
        md_text=md_text,
        out_pdf=pdf_path,
        title=f"CAE Report — {manifest.get('name', job_id)}",
        base_dir=post_dir,
    )
    report_info = {
        "report_md": str(md_path.relative_to(job_dir)),
        "report_pdf": str(pdf_path.relative_to(job_dir)),
        "renderer": res["renderer"],
        "size_kb": res["size_kb"],
    }
    job_store.update_stage(job_id, "report", report_info)
    return {"job_id": job_id, **report_info}
