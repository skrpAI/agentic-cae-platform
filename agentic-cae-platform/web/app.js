/* Agentic CAE Platform Frontend Controller */
(() => {
  const $ = (id) => document.getElementById(id);

  const state = {
    sessionId: null,
    provider: sessionStorage.getItem("cae_provider") || "auto",
    model: sessionStorage.getItem("cae_model") || "",
    apiKey: sessionStorage.getItem("cae_api_key") || "",
    baseUrl: sessionStorage.getItem("cae_base_url") || "",
    busy: false,
    timerHandle: null,
  };

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatInline(text) {
    const codeTokens = [];
    let s = escapeHtml(text).replace(/`([^`]+)`/g, (_, code) => {
      const idx = codeTokens.push(`<code>${code}</code>`) - 1;
      return `\u0000CODE${idx}\u0000`;
    });
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    s = s.replace(/(^|[\s(])_([^_]+)_(?=[\s).,!?:;]|$)/g, "$1<em>$2</em>");
    s = s.replace(/\u0000CODE(\d+)\u0000/g, (_, idx) => codeTokens[Number(idx)]);
    return s;
  }

  /** Lightweight, XSS-safe Markdown renderer supporting headings, tables, lists, bold, and code */
  function renderMarkdown(md) {
    const lines = String(md || "").replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) {
        i++;
        continue;
      }
      // Markdown table
      if (line.trim().startsWith("|") && i + 1 < lines.length && lines[i + 1].includes("---")) {
        const headers = line.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim().startsWith("|")) {
          rows.push(lines[i].trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
          i++;
        }
        let html = "<table><thead><tr>" + headers.map((h) => `<th>${formatInline(h)}</th>`).join("") + "</tr></thead><tbody>";
        for (const r of rows) {
          html += "<tr>" + r.map((c) => `<td>${formatInline(c)}</td>`).join("") + "</tr>";
        }
        html += "</tbody></table>";
        out.push(html);
        continue;
      }
      // Headings
      const hm = line.match(/^(#{1,3})\s+(.*)$/);
      if (hm) {
        const lvl = hm[1].length;
        out.push(`<h${lvl}>${formatInline(hm[2])}</h${lvl}>`);
        i++;
        continue;
      }
      // Bullet list
      if (/^[-*]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^[-*]\s+/.test(lines[i])) {
          items.push(`<li>${formatInline(lines[i].replace(/^[-*]\s+/, ""))}</li>`);
          i++;
        }
        out.push(`<ul>${items.join("")}</ul>`);
        continue;
      }
      // Numbered list
      if (/^\d+\.\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\d+\.\s+/.test(lines[i])) {
          items.push(`<li>${formatInline(lines[i].replace(/^\d+\.\s+/, ""))}</li>`);
          i++;
        }
        out.push(`<ol>${items.join("")}</ol>`);
        continue;
      }
      // Paragraph
      const para = [];
      while (i < lines.length && lines[i].trim() && !/^(#{1,3}\s+|[-*]\s+|\d+\.\s+|\|)/.test(lines[i])) {
        para.push(lines[i]);
        i++;
      }
      out.push(`<p>${formatInline(para.join(" "))}</p>`);
    }
    return out.join("\n");
  }

  function updateProviderBadge() {
    const labels = {
      auto: "Mode: Auto (Built-in / Env Key)",
      builtin: "Mode: Built-in Engineering Agent",
      gemini: `Mode: Google Gemini (${state.model || "gemini-2.5-flash"})`,
      openai: `Mode: OpenAI-Compatible (${state.model || "gpt-4o-mini"})`,
    };
    $("provider-indicator").textContent = labels[state.provider] || labels.auto;
  }

  async function loadHealth() {
    const bar = $("solver-status-bar");
    try {
      const resp = await fetch("/health");
      const data = await resp.json();
      const chips = [
        ["Gmsh", Boolean(data.cad_mesh?.version)],
        ["PyGeM", Boolean(data.morph?.pygem_installed)],
        ["CalculiX", Boolean(data.fea?.binary || data.fea?.ccx_bin)],
        ["pyLife", Boolean(data.fatigue?.pylife_installed)],
        ["OpenFOAM", Boolean(data.cfd?.installed || data.cfd?.openfoam_installed)],
      ];
      bar.innerHTML = chips
        .map(([name, ok]) => `<span class="solver-chip ${ok ? "" : "off"}"><span class="dot"></span>${name}</span>`)
        .join("");
    } catch {
      bar.innerHTML = `<span class="solver-chip off"><span class="dot"></span>Offline</span>`;
    }
  }

  async function loadJobs() {
    const container = $("jobs-list");
    try {
      const resp = await fetch("/jobs?limit=10");
      const jobs = await resp.json();
      if (!Array.isArray(jobs) || jobs.length === 0) {
        container.innerHTML = `<p class="muted-note">No jobs yet. Launch a workflow above.</p>`;
        return;
      }
      container.innerHTML = "";
      for (const j of jobs) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "job-row";
        btn.innerHTML = `
          <div class="job-row-top">
            <span class="job-row-name">${escapeHtml(j.name || j.job_id)}</span>
            <span class="job-status">${escapeHtml(j.status || "done")}</span>
          </div>
          <span class="job-row-id">${escapeHtml(j.job_id)}</span>
        `;
        btn.addEventListener("click", () => inspectJob(j.job_id));
        container.appendChild(btn);
      }
    } catch {
      container.innerHTML = `<p class="muted-note">Could not load job history.</p>`;
    }
  }

  async function inspectJob(jobId) {
    try {
      const [mResp, fResp] = await Promise.all([
        fetch(`/jobs/${encodeURIComponent(jobId)}`),
        fetch(`/jobs/${encodeURIComponent(jobId)}/files`),
      ]);
      const manifest = await mResp.json();
      const files = await fResp.json();

      const kpiRows = Object.entries(manifest.kpis || {})
        .map(([k, v]) => `| \`${k}\` | \`${v}\` |`)
        .join("\n");
      const md =
        `### Job Inspection — \`${jobId}\`\n\n` +
        `- **Workflow:** \`${manifest.name || "cae_job"}\` | **Status:** \`${manifest.status}\`\n\n` +
        (kpiRows ? `| Metric | Value |\n| :--- | :--- |\n${kpiRows}` : "_No KPIs recorded yet._");

      const images = [];
      const downloads = [];
      for (const f of files) {
        const rel = f.rel_path;
        const low = rel.toLowerCase();
        const url = `/jobs/${encodeURIComponent(jobId)}/download/${rel}`;
        if (low.endsWith(".png")) {
          images.push({ url, caption: rel.split("/").pop() });
        } else if (low.endsWith(".pdf")) {
          downloads.push({ label: `PDF Report (${rel.split("/").pop()})`, url, kind: "pdf" });
        } else if (low.endsWith(".step") || low.endsWith(".stl")) {
          downloads.push({ label: `3D CAD (${rel.split("/").pop()})`, url, kind: "cad" });
        }
      }
      appendAssistantMessage({
        provider_used: "job-inspector",
        reply_markdown: md,
        tool_calls: [],
        images,
        downloads,
      });
    } catch (err) {
      appendAssistantMessage({
        provider_used: "error",
        reply_markdown: `Could not inspect job \`${jobId}\`: ${err}`,
        tool_calls: [],
        images: [],
        downloads: [],
      });
    }
  }

  function hideWelcome() {
    const w = $("welcome-panel");
    if (w) w.classList.add("hidden");
  }

  function appendUserMessage(text) {
    hideWelcome();
    const wrap = document.createElement("div");
    wrap.className = "msg msg-user";
    wrap.innerHTML = `<div class="msg-bubble">${escapeHtml(text)}</div>`;
    $("chat-messages").appendChild(wrap);
    $("chat-messages").scrollTop = $("chat-messages").scrollHeight;
  }

  function appendAssistantMessage(data) {
    hideWelcome();
    const wrap = document.createElement("div");
    wrap.className = "msg msg-assistant";

    const trace = data.tool_calls || [];
    let traceHtml = "";
    if (trace.length > 0) {
      const items = trace
        .map(
          (t) => `
          <li class="trace-item">
            <span class="trace-name">${escapeHtml(t.name)}</span>
            <span class="trace-summary">${escapeHtml(t.summary || t.status)}</span>
            <span class="trace-time">${escapeHtml(t.duration_s)}s</span>
          </li>`
        )
        .join("");
      traceHtml = `
        <details class="trace-details" open>
          <summary>Solver Execution Trace (${trace.length} tool call${trace.length > 1 ? "s" : ""})</summary>
          <ul class="trace-list">${items}</ul>
        </details>`;
    }

    const images = data.images || [];
    let mediaHtml = "";
    if (images.length > 0) {
      mediaHtml =
        `<div class="media-grid">` +
        images
          .map(
            (im) => `
          <div class="figure-card" data-src="${escapeHtml(im.url)}" data-caption="${escapeHtml(im.caption || "")}">
            <img src="${escapeHtml(im.url)}" alt="${escapeHtml(im.caption || "CAE plot")}" loading="lazy" />
            <div class="figure-caption">${escapeHtml(im.caption || "Simulation Plot")}</div>
          </div>`
          )
          .join("") +
        `</div>`;
    }

    const downloads = data.downloads || [];
    let dlHtml = "";
    if (downloads.length > 0) {
      dlHtml =
        `<div class="downloads-bar">` +
        downloads
          .map(
            (d) =>
              `<a class="download-btn kind-${escapeHtml(d.kind || "data")}" href="${escapeHtml(d.url)}" target="_blank" rel="noopener" download>${escapeHtml(d.label)}</a>`
          )
          .join("") +
        `</div>`;
    }

    wrap.innerHTML = `
      <div class="msg-bubble">
        <div class="msg-header">
          <span class="msg-role">Agentic CAE Platform</span>
          <span>${escapeHtml(data.provider_used || "builtin")}</span>
        </div>
        <div class="md-body">${renderMarkdown(data.reply_markdown)}</div>
        ${traceHtml}
        ${mediaHtml}
        ${dlHtml}
      </div>
    `;

    wrap.querySelectorAll(".figure-card").forEach((card) => {
      card.addEventListener("click", () => {
        $("lightbox-img").src = card.dataset.src;
        $("lightbox-caption").textContent = card.dataset.caption;
        $("lightbox-modal").classList.remove("hidden");
      });
    });

    $("chat-messages").appendChild(wrap);
    $("chat-messages").scrollTop = $("chat-messages").scrollHeight;
  }

  function setBusy(isBusy) {
    state.busy = isBusy;
    $("send-btn").disabled = isBusy;
    $("send-btn").textContent = isBusy ? "Solving…" : "Run Analysis";
    const timerEl = $("run-timer");
    if (isBusy) {
      const start = performance.now();
      timerEl.classList.remove("hidden");
      timerEl.textContent = "Running solvers… 0.0s";
      state.timerHandle = setInterval(() => {
        const s = ((performance.now() - start) / 1000).toFixed(1);
        timerEl.textContent = `Running solvers… ${s}s`;
      }, 150);
    } else {
      clearInterval(state.timerHandle);
      timerEl.classList.add("hidden");
    }
  }

  async function sendPrompt(text) {
    const prompt = text.trim();
    if (!prompt || state.busy) return;
    appendUserMessage(prompt);
    $("chat-input").value = "";
    setBusy(true);
    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: prompt,
          session_id: state.sessionId,
          provider: state.provider,
          model: state.model || null,
          api_key: state.apiKey || null,
          base_url: state.baseUrl || null,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || `HTTP ${resp.status}`);
      }
      state.sessionId = data.session_id;
      appendAssistantMessage(data);
      loadJobs();
    } catch (err) {
      appendAssistantMessage({
        provider_used: "error",
        reply_markdown: `**Request failed:** \`${err.message || err}\``,
        tool_calls: [],
        images: [],
        downloads: [],
      });
    } finally {
      setBusy(false);
    }
  }

  // Event bindings
  $("chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    sendPrompt($("chat-input").value);
  });

  $("chat-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendPrompt($("chat-input").value);
    }
  });

  document.querySelectorAll(".template-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const prompt = btn.dataset.prompt || "";
      $("chat-input").value = prompt;
      $("chat-input").focus();
      sendPrompt(prompt);
    });
  });

  $("refresh-jobs-btn").addEventListener("click", loadJobs);

  $("new-chat-btn").addEventListener("click", () => {
    state.sessionId = null;
    $("chat-messages").querySelectorAll(".msg").forEach((m) => m.remove());
    $("welcome-panel")?.classList.remove("hidden");
  });

  // Settings Modal
  $("settings-btn").addEventListener("click", () => {
    $("provider-select").value = state.provider;
    $("model-input").value = state.model;
    $("apikey-input").value = state.apiKey;
    $("baseurl-input").value = state.baseUrl;
    $("settings-modal").classList.remove("hidden");
  });

  $("close-settings-btn").addEventListener("click", () => $("settings-modal").classList.add("hidden"));

  $("save-settings-btn").addEventListener("click", () => {
    state.provider = $("provider-select").value;
    state.model = $("model-input").value.trim();
    state.apiKey = $("apikey-input").value.trim();
    state.baseUrl = $("baseurl-input").value.trim();
    sessionStorage.setItem("cae_provider", state.provider);
    sessionStorage.setItem("cae_model", state.model);
    sessionStorage.setItem("cae_api_key", state.apiKey);
    sessionStorage.setItem("cae_base_url", state.baseUrl);
    updateProviderBadge();
    $("settings-modal").classList.add("hidden");
  });

  $("clear-settings-btn").addEventListener("click", () => {
    state.provider = "auto";
    state.model = "";
    state.apiKey = "";
    state.baseUrl = "";
    sessionStorage.clear();
    updateProviderBadge();
    $("settings-modal").classList.add("hidden");
  });

  // Lightbox close
  $("close-lightbox-btn").addEventListener("click", () => $("lightbox-modal").classList.add("hidden"));
  $("lightbox-modal").addEventListener("click", (e) => {
    if (e.target === $("lightbox-modal")) $("lightbox-modal").classList.add("hidden");
  });

  // Init
  updateProviderBadge();
  loadHealth();
  loadJobs();
})();
