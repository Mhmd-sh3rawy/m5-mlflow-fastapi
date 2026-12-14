(() => {
  "use strict";

  const state = {
    useSample: false,
    salesFile: null,
    calendarFile: null,
    pricesFile: null,
    validation: null,
    jobId: null,
    pollTimer: null,
    modelInfo: null,
    groupBy: ["state_id"],
    timeGrain: "none",
    topN: 50,
    sortBy: "revenue_mean",
    sortAsc: false,
  };

  const COLUMN_LABELS = {
    state_id: "State",
    store_id: "Store / city",
    cat_id: "Category",
    dept_id: "Department",
    item_id: "Item",
    id: "Series ID",
    d: "Day code",
    date: "Date",
    wm_yr_wk: "Week",
    month: "Month",
    year: "Year",
    weekday: "Weekday",
    event_name_1: "Event name",
    event_type_1: "Event type",
    snap: "SNAP",
  };

  const COLUMN_TOOLTIPS = {
    store_id: "M5 has no city column; stores are CA_1…CA_4, TX_1…TX_3, WI_1…WI_3.",
  };

  const $ = (id) => document.getElementById(id);

  function fmtCurrency(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    return "$" + Number(val).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  }

  function fmtNumber(val, decimals = 1) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    return Number(val).toLocaleString(undefined, { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function initFormatGuide() {
    const details = $("format-guide");
    const saved = localStorage.getItem("m5_format_guide_open");
    if (saved === "false") details.open = false;
    details.addEventListener("toggle", () => {
      localStorage.setItem("m5_format_guide_open", details.open ? "true" : "false");
    });
  }

  async function loadModelInfo() {
    try {
      const res = await fetch("/api/model-info");
      if (!res.ok) throw new Error(await res.text());
      const info = await res.json();
      state.modelInfo = info;

      const badge = $("device-badge");
      if (info.cuda_available) {
        badge.textContent = `GPU: ${info.gpu_name || "CUDA"}`;
        badge.className = "badge badge-gpu";
        $("cpu-warning").classList.add("hidden");
      } else {
        badge.textContent = "Runtime: CPU";
        badge.className = "badge badge-cpu";
        $("cpu-warning").classList.remove("hidden");
      }

      renderPresets(info.grouping_presets || []);
      renderGroupByChips([
        ...(info.allowed_entity_cols || []),
        ...(info.allowed_time_cols || []),
      ]);
      renderFooter(info);
    } catch (err) {
      $("model-footer").textContent = "Model info unavailable: " + err.message;
    }
  }

  function renderFooter(info) {
    const members = (info.members || []).map((m) => `${m.name} (ctx=${m.ctx})`).join(", ");
    const src =
      info.source === "mlflow"
        ? `MLflow ${info.model_name}@${info.model_alias} (v${info.model_version})`
        : "Local ensemble.json";
    const valMetrics =
      info.val_wrmsse != null
        ? ` | Val WRMSSE: ${Number(info.val_wrmsse).toFixed(4)}, WSPL: ${Number(info.val_wspl).toFixed(4)}`
        : "";
    const testMetrics =
      info.test_metrics && info.test_metrics.ensemble_test_wrmsse != null
        ? ` | Test WRMSSE: ${Number(info.test_metrics.ensemble_test_wrmsse).toFixed(4)}, WSPL: ${Number(info.test_metrics.ensemble_test_wspl).toFixed(4)}`
        : "";
    $("model-footer").textContent = `Source: ${src} | Members: ${members}${valMetrics}${testMetrics}`;
  }

  function renderPresets(presets) {
    const wrap = $("preset-buttons");
    wrap.innerHTML = "";
    presets.forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.textContent = p.label;
      if (p.id === "store") btn.title = COLUMN_TOOLTIPS.store_id;
      btn.addEventListener("click", () => {
        state.groupBy = [...(p.group_by || [])];
        state.timeGrain = p.time || "none";
        $("time-grain").value = state.timeGrain;
        syncChipStyles();
        if (state.jobId) refreshRevenue();
      });
      wrap.appendChild(btn);
    });
  }

  function renderGroupByChips(cols) {
    const wrap = $("groupby-chips");
    wrap.innerHTML = "";
    cols.forEach((col) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip" + (state.groupBy.includes(col) ? " active" : "");
      btn.dataset.col = col;
      btn.textContent = COLUMN_LABELS[col] || col;
      if (COLUMN_TOOLTIPS[col]) btn.title = COLUMN_TOOLTIPS[col];
      btn.addEventListener("click", () => {
        if (state.groupBy.includes(col)) {
          state.groupBy = state.groupBy.filter((c) => c !== col);
        } else {
          state.groupBy = [...state.groupBy, col];
        }
        syncChipStyles();
        if (state.jobId) refreshRevenue();
      });
      wrap.appendChild(btn);
    });
  }

  function syncChipStyles() {
    document.querySelectorAll("#groupby-chips .chip").forEach((btn) => {
      btn.classList.toggle("active", state.groupBy.includes(btn.dataset.col));
    });
  }

  function updateShortHistoryWarning() {
    const val = $("history-days").value;
    const isShort = val !== "null" && Number(val) < 180;
    $("short-history-warn").classList.toggle("hidden", !isShort);
  }

  function buildFormData() {
    const fd = new FormData();
    if (state.useSample) {
      fd.append("use_sample", "true");
    } else if (state.salesFile) {
      fd.append("sales", state.salesFile);
    }
    if (state.calendarFile) fd.append("calendar", state.calendarFile);
    if (state.pricesFile) fd.append("prices", state.pricesFile);
    fd.append("history_days", $("history-days").value);
    const endDay = $("end-day").value.trim();
    if (endDay) fd.append("end_day", endDay);
    return fd;
  }

  async function runValidation() {
    updateShortHistoryWarning();
    if (!state.useSample && !state.salesFile) {
      state.validation = null;
      $("validation-box").classList.add("hidden");
      $("window-summary").classList.add("hidden");
      $("btn-forecast").disabled = true;
      return;
    }

    const box = $("validation-box");
    box.className = "validation-box val-warn";
    box.textContent = "Validating files...";
    box.classList.remove("hidden");

    try {
      const res = await fetch("/api/validate", { method: "POST", body: buildFormData() });
      const report = await res.json();
      state.validation = report;
      renderValidation(report);
    } catch (err) {
      box.className = "validation-box val-err";
      box.textContent = "Validation request failed: " + err.message;
      $("btn-forecast").disabled = true;
    }
  }

  function renderValidation(v) {
    const box = $("validation-box");
    const winBox = $("window-summary");

    if (v.history_start_date && v.forecast_end_date) {
      winBox.textContent = `Using ${v.history_start_date} → ${v.history_end_date}, forecasting ${v.forecast_start_date} → ${v.forecast_end_date} (28 days)`;
      winBox.classList.remove("hidden");
    } else {
      winBox.classList.add("hidden");
    }

    const hasErrors = !v.valid || (v.errors && v.errors.length > 0);
    const hasWarnings = v.warnings && v.warnings.length > 0;
    box.className =
      "validation-box " + (hasErrors ? "val-err" : hasWarnings ? "val-warn" : "val-ok");

    const stats = [];
    if (v.n_series) stats.push(`${v.n_series.toLocaleString()} series`);
    if (v.last_day) stats.push(`last day d_${v.last_day}`);
    if (v.history_days_available) stats.push(`${v.history_days_available} days available`);
    if (v.n_items) stats.push(`${v.n_items.toLocaleString()} items`);
    if (v.n_stores) stats.push(`${v.n_stores} stores (${(v.states || []).join(", ")})`);
    if (v.series_shorter_than_requested > 0) {
      stats.push(`${v.series_shorter_than_requested.toLocaleString()} shorter than requested history`);
    }

    let html = `<div><strong>${hasErrors ? "Validation failed" : hasWarnings ? "Valid with warnings" : "Ready to forecast"}</strong>`;
    if (stats.length) html += ` — ${escapeHtml(stats.join(" · "))}`;
    html += "</div>";

    if (v.errors && v.errors.length) {
      html += "<ul>" + v.errors.map((e) => `<li>${escapeHtml(e)}</li>`).join("") + "</ul>";
    }
    if (v.warnings && v.warnings.length) {
      html += "<ul>" + v.warnings.map((w) => `<li>${escapeHtml(w)}</li>`).join("") + "</ul>";
    }

    box.innerHTML = html;
    box.classList.remove("hidden");
    $("btn-forecast").disabled = hasErrors;
  }

  async function startForecast() {
    $("btn-forecast").disabled = true;
    const pBox = $("progress-box");
    pBox.classList.remove("hidden");
    $("progress-label").textContent = "Submitting forecast job...";
    $("progress-pct").textContent = "0%";
    $("progress-bar").style.width = "0%";

    try {
      const res = await fetch("/api/forecast", { method: "POST", body: buildFormData() });
      const data = await res.json();
      if (!res.ok) {
        const msg =
          data?.detail?.message ||
          (Array.isArray(data?.detail?.errors) ? data.detail.errors.join("; ") : null) ||
          JSON.stringify(data.detail || data);
        if (data?.detail?.validation) renderValidation(data.detail.validation);
        $("progress-label").textContent = "Error: " + msg;
        return;
      }
      state.jobId = data.job_id;
      if (state.pollTimer) clearInterval(state.pollTimer);
      state.pollTimer = setInterval(pollJob, 800);
      pollJob();
    } catch (err) {
      $("progress-label").textContent = "Request failed: " + err.message;
      $("btn-forecast").disabled = false;
    }
  }

  async function pollJob() {
    if (!state.jobId) return;
    try {
      const res = await fetch(`/api/jobs/${state.jobId}`);
      if (!res.ok) throw new Error(await res.text());
      const job = await res.json();
      const p = job.progress || {};
      const totalM = Math.max(1, p.total_members || 1);
      const mIdx = p.member_index || 0;
      const frac =
        job.status === "done"
          ? 1
          : p.batch_total > 0
          ? ((Math.max(0, mIdx - 1) + p.batch_done / p.batch_total) / totalM)
          : (Math.max(0, mIdx - 1) / totalM);
      const pct = Math.min(100, Math.round(frac * 100));

      $("progress-label").textContent = p.message || job.status;
      $("progress-pct").textContent = `${pct}%`;
      $("progress-bar").style.width = `${pct}%`;

      if (job.status === "done") {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        $("btn-forecast").disabled = false;
        showResults(job);
      } else if (job.status === "failed") {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        $("btn-forecast").disabled = false;
        $("progress-label").textContent = "Job failed: " + (job.error || "unknown error");
      }
    } catch (err) {
      $("progress-label").textContent = "Polling error: " + err.message;
    }
  }

  function showResults(job) {
    const meta = job.metadata || {};
    $("kpi-revenue").textContent = fmtCurrency(meta.total_revenue);
    $("kpi-units").textContent = fmtNumber(meta.total_units, 0);
    $("kpi-series").textContent = (meta.n_series || 0).toLocaleString();
    $("kpi-period").textContent = `${meta.forecast_start_date || "—"} → ${meta.forecast_end_date || "—"}`;
    $("results-section").classList.remove("hidden");
    refreshRevenue();
  }

  async function refreshRevenue() {
    if (!state.jobId) return;
    const params = new URLSearchParams();
    if (state.groupBy.length) params.set("group_by", state.groupBy.join(","));
    params.set("time", state.timeGrain);
    params.set("top", String(state.topN));
    params.set("sort_by", state.sortBy);
    params.set("ascending", state.sortAsc ? "true" : "false");

    const res = await fetch(`/api/jobs/${state.jobId}/revenue?${params.toString()}`);
    if (!res.ok) return;
    const data = await res.json();

    $("interval-note").textContent = data.interval_note || "";
    $("chart-meta").textContent = `${data.returned_rows} of ${data.total_groups} groups shown`;

    renderChart(data);
    renderTable(data);
  }

  function rowLabel(row, groupCols) {
    if (!groupCols.length) return "Total";
    return groupCols.map((c) => (row[c] == null ? "None" : String(row[c]))).join(" · ");
  }

  function renderChart(data) {
    const container = $("chart-container");
    const rows = data.rows || [];
    const groupCols = data.group_by || [];
    if (!rows.length) {
      container.innerHTML = "<p class='muted'>No rows to plot.</p>";
      return;
    }

    const isTimeLine =
      state.timeGrain !== "none" &&
      rows.length > 1 &&
      groupCols.every((c) => ["d", "date", "wm_yr_wk", "year", "month"].includes(c));

    const width = 560;
    if (isTimeLine) {
      $("chart-title").textContent = "Forecast Revenue Over Time";
      const ordered = [...rows].sort((a, b) =>
        rowLabel(a, groupCols).localeCompare(rowLabel(b, groupCols))
      );
      const height = 280;
      const pad = { top: 20, right: 20, bottom: 52, left: 72 };
      const pw = width - pad.left - pad.right;
      const ph = height - pad.top - pad.bottom;
      const vals = ordered.map((r) => Number(r.revenue_mean) || 0);
      const maxV = Math.max(...vals, 1e-6);
      const minV = Math.min(...vals, 0);
      const span = Math.max(maxV - minV, 1e-6);

      const pts = ordered.map((r, i) => {
        const x = pad.left + (ordered.length === 1 ? pw / 2 : (i / (ordered.length - 1)) * pw);
        const y = pad.top + ph - ((Number(r.revenue_mean) - minV) / span) * ph;
        return { x, y, label: rowLabel(r, groupCols), val: Number(r.revenue_mean) };
      });
      const poly = pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
      const step = Math.max(1, Math.ceil(pts.length / 7));

      let svg = `<svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}">`;
      svg += `<line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + ph}" stroke="#cbd5e1" />`;
      svg += `<line x1="${pad.left}" y1="${pad.top + ph}" x2="${pad.left + pw}" y2="${pad.top + ph}" stroke="#cbd5e1" />`;
      svg += `<text x="${pad.left - 8}" y="${pad.top + 8}" text-anchor="end" font-size="11" fill="#64748b">${escapeHtml(fmtCurrency(maxV))}</text>`;
      svg += `<text x="${pad.left - 8}" y="${pad.top + ph}" text-anchor="end" font-size="11" fill="#64748b">${escapeHtml(fmtCurrency(minV))}</text>`;
      svg += `<polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="${poly}" />`;
      pts.forEach((p, idx) => {
        svg += `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="3.5" fill="#1d4ed8"><title>${escapeHtml(p.label)}: ${escapeHtml(fmtCurrency(p.val))}</title></circle>`;
        if (idx % step === 0 || idx === pts.length - 1) {
          svg += `<text x="${p.x.toFixed(1)}" y="${pad.top + ph + 18}" text-anchor="middle" font-size="10" fill="#475569">${escapeHtml(p.label.slice(0, 12))}</text>`;
        }
      });
      svg += "</svg>";
      container.innerHTML = svg;
      return;
    }

    $("chart-title").textContent = "Top Groups by Forecast Revenue";
    const topRows = rows.slice(0, 15);
    const barH = 22;
    const gap = 8;
    const pad = { top: 10, right: 88, bottom: 16, left: 170 };
    const height = pad.top + pad.bottom + topRows.length * (barH + gap);
    const pw = width - pad.left - pad.right;
    const maxV = Math.max(...topRows.map((r) => Number(r.revenue_mean) || 0), 1e-6);

    let svg = `<svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}">`;
    topRows.forEach((r, i) => {
      const y = pad.top + i * (barH + gap);
      const val = Number(r.revenue_mean) || 0;
      const w = Math.max(2, (val / maxV) * pw);
      const lbl = rowLabel(r, groupCols);
      const shortLbl = lbl.length > 24 ? lbl.slice(0, 23) + "…" : lbl;
      svg += `<text x="${pad.left - 8}" y="${y + 15}" text-anchor="end" font-size="11" fill="#1e293b">${escapeHtml(shortLbl)}</text>`;
      svg += `<rect x="${pad.left}" y="${y}" width="${w.toFixed(1)}" height="${barH}" rx="4" fill="#2563eb"><title>${escapeHtml(lbl)}: ${escapeHtml(fmtCurrency(val))}</title></rect>`;
      svg += `<text x="${(pad.left + w + 6).toFixed(1)}" y="${y + 15}" font-size="11" fill="#334155">${escapeHtml(fmtCurrency(val))}</text>`;
    });
    svg += "</svg>";
    container.innerHTML = svg;
  }

  function renderTable(data) {
    const thead = $("revenue-table").querySelector("thead");
    const tbody = $("revenue-table").querySelector("tbody");
    const rows = data.rows || [];
    const groupCols = data.group_by || [];

    const metricCols = ["revenue_mean", "units_mean", "share_pct"];
    if (data.has_intervals) {
      metricCols.push("price", "revenue_p10", "revenue_p90");
    }
    const cols = [...groupCols, ...metricCols];

    const colTitles = {
      revenue_mean: "Revenue ($)",
      units_mean: "Units",
      share_pct: "Share %",
      price: "Price ($)",
      revenue_p10: "Rev p10 ($)",
      revenue_p90: "Rev p90 ($)",
    };

    thead.innerHTML =
      "<tr>" +
      cols
        .map((c) => {
          const isNum = metricCols.includes(c);
          const label = colTitles[c] || COLUMN_LABELS[c] || c;
          const arrow = state.sortBy === c ? (state.sortAsc ? " ▲" : " ▼") : "";
          return `<th data-col="${escapeHtml(c)}" class="${isNum ? "num" : ""}">${escapeHtml(label + arrow)}</th>`;
        })
        .join("") +
      "</tr>";

    thead.querySelectorAll("th").forEach((th) => {
      th.addEventListener("click", () => {
        const col = th.dataset.col;
        if (state.sortBy === col) {
          state.sortAsc = !state.sortAsc;
        } else {
          state.sortBy = col;
          state.sortAsc = !metricCols.includes(col);
        }
        if (["revenue_mean", "units_mean", "share_pct"].includes(state.sortBy)) {
          $("sort-by").value = state.sortBy;
        }
        $("sort-dir").value = state.sortAsc ? "asc" : "desc";
        refreshRevenue();
      });
    });

    tbody.innerHTML = rows
      .map((r) => {
        return (
          "<tr>" +
          cols
            .map((c) => {
              if (c === "revenue_mean" || c === "revenue_p10" || c === "revenue_p90" || c === "price") {
                return `<td class="num">${fmtCurrency(r[c])}</td>`;
              }
              if (c === "units_mean") {
                return `<td class="num">${fmtNumber(r[c], 1)}</td>`;
              }
              if (c === "share_pct") {
                return `<td class="num">${fmtNumber(r[c], 2)}%</td>`;
              }
              return `<td>${escapeHtml(r[c] == null ? "None" : String(r[c]))}</td>`;
            })
            .join("") +
          "</tr>"
        );
      })
      .join("");
  }

  function wireEvents() {
    const dz = $("dropzone");
    const fileInput = $("file-sales");

    dz.addEventListener("click", () => fileInput.click());
    dz.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });
    dz.addEventListener("dragover", (e) => {
      e.preventDefault();
      dz.classList.add("dragover");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      if (e.dataTransfer.files.length) {
        state.salesFile = e.dataTransfer.files[0];
        state.useSample = false;
        $("sales-file-label").textContent = `Selected: ${state.salesFile.name}`;
        $("sales-file-label").classList.remove("hidden");
        runValidation();
      }
    });

    fileInput.addEventListener("change", () => {
      if (fileInput.files.length) {
        state.salesFile = fileInput.files[0];
        state.useSample = false;
        $("sales-file-label").textContent = `Selected: ${state.salesFile.name}`;
        $("sales-file-label").classList.remove("hidden");
        runValidation();
      }
    });

    $("file-calendar").addEventListener("change", (e) => {
      state.calendarFile = e.target.files[0] || null;
      runValidation();
    });
    $("file-prices").addEventListener("change", (e) => {
      state.pricesFile = e.target.files[0] || null;
      runValidation();
    });

    $("btn-sample").addEventListener("click", () => {
      state.useSample = true;
      state.salesFile = null;
      $("sales-file-label").textContent = "Using bundled M5 sample (200 series)";
      $("sales-file-label").classList.remove("hidden");
      runValidation();
    });

    $("history-days").addEventListener("change", runValidation);
    $("end-day").addEventListener("change", runValidation);
    $("btn-validate").addEventListener("click", runValidation);
    $("btn-forecast").addEventListener("click", startForecast);

    $("time-grain").addEventListener("change", (e) => {
      state.timeGrain = e.target.value;
      if (state.jobId) refreshRevenue();
    });
    $("top-n").addEventListener("change", (e) => {
      state.topN = Number(e.target.value);
      if (state.jobId) refreshRevenue();
    });
    $("sort-by").addEventListener("change", (e) => {
      state.sortBy = e.target.value;
      if (state.jobId) refreshRevenue();
    });
    $("sort-dir").addEventListener("change", (e) => {
      state.sortAsc = e.target.value === "asc";
      if (state.jobId) refreshRevenue();
    });

    const downloadCsv = (kind) => {
      if (!state.jobId) return;
      const params = new URLSearchParams({ kind, time: state.timeGrain });
      if (state.groupBy.length) params.set("group_by", state.groupBy.join(","));
      window.location.href = `/api/jobs/${state.jobId}/download?${params.toString()}`;
    };
    $("btn-download-rev").addEventListener("click", () => downloadCsv("revenue"));
    $("btn-download-units").addEventListener("click", () => downloadCsv("units"));
  }

  initFormatGuide();
  wireEvents();
  updateShortHistoryWarning();
  loadModelInfo();
})();
