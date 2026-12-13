/**
 * Live Data Flow & Execution Log Stream Terminal
 * Displays synchronized logs across all Document Pipeline Agents (A1 -> A2 -> A3 -> A4).
 */

import { State } from "../state.js";

function formatAgentBadge(agentId) {
  const id = (agentId || "").toLowerCase();
  if (id.includes("agent_01")) {
    return { label: "A1: Ingestion", cls: "bg-teal-500/20 text-teal-300 border-teal-500/40" };
  }
  if (id.includes("agent_02")) {
    return { label: "A2: Clean & Enrich", cls: "bg-indigo-500/20 text-indigo-300 border-indigo-500/40" };
  }
  if (id.includes("agent_03")) {
    return { label: "A3: Chunking", cls: "bg-amber-500/20 text-amber-300 border-amber-500/40" };
  }
  if (id.includes("agent_04")) {
    return { label: "A4: Vector Index", cls: "bg-sky-500/20 text-sky-300 border-sky-500/40" };
  }
  return { label: "Pipeline", cls: "bg-slate-800 text-slate-300 border-slate-700" };
}

function escapeHtml(str) {
  if (!str) return "";
  return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

export const LogStreamComponent = {
  containerId: "logStreamContainer",

  render() {
    const container = document.getElementById(this.containerId);
    if (!container) return;

    container.innerHTML = `
      <div class="bg-dark-900 border border-slate-800 rounded-2xl p-5 shadow-xl">
        <div class="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-800 mb-3">
          <div class="flex items-center space-x-2">
            <span class="flex h-2 w-2 rounded-full bg-teal-400 animate-pulse"></span>
            <h3 class="text-xs font-bold text-slate-200 uppercase tracking-wider">Live Data Flow &amp; Document Pipeline Logs (A1 → A4)</h3>
            <span id="logCountBadge" class="text-[10px] font-mono px-1.5 py-0.2 rounded bg-slate-800 text-slate-400 border border-slate-700">${State.logs.length} Events</span>
          </div>

          <div class="flex items-center space-x-2 text-xs">
            <button onclick="window.filterLogs('all')" id="btnFilterAll" class="px-2 py-0.5 rounded font-mono font-bold bg-teal-500/20 text-teal-300 border border-teal-500/30">All</button>
            <button onclick="window.filterLogs('passed')" id="btnFilterPassed" class="px-2 py-0.5 rounded font-mono text-slate-400 hover:text-slate-200">Passed ✓</button>
            <button onclick="window.filterLogs('error')" id="btnFilterError" class="px-2 py-0.5 rounded font-mono text-slate-400 hover:text-slate-200">Errors Only ✕</button>
            <button onclick="window.clearLogsTerminal()" title="Clear logs" class="text-slate-500 hover:text-slate-300 ml-2">
              <i data-lucide="trash-2" class="w-3.5 h-3.5"></i>
            </button>
          </div>
        </div>

        <div id="logTerminalArea" class="h-64 sm:h-72 overflow-y-auto custom-scrollbar font-mono text-xs bg-dark-950/80 rounded-xl p-3.5 border border-slate-800/80 space-y-1.5 text-slate-300 selection:bg-teal-500 selection:text-white">
          <div id="emptyLogPlaceholder" class="text-slate-500 text-center py-8">No active pipeline logs. Upload a document or select a test scenario to inspect execution flow across Agents 01–04.</div>
        </div>
      </div>
    `;

    if (State.logs.length > 0) {
      const existing = [...State.logs];
      State.logs = [];
      existing.forEach(entry => this.appendLog(entry));
    }

    if (window.lucide) {
      window.lucide.createIcons();
    }
  },

  appendLog(entry) {
    const area = document.getElementById("logTerminalArea");
    State.addLog(entry);
    if (!area) return;

    const placeholder = document.getElementById("emptyLogPlaceholder");
    if (placeholder) placeholder.remove();

    const level = (entry.level || "INFO").toUpperCase();
    const badgeClass =
      level === "ERROR" || level === "FAILED"
        ? "bg-rose-500/20 text-rose-300 border-rose-500/30"
        : level === "PASSED" || level === "SUCCESS"
          ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/30"
          : "bg-slate-800 text-slate-300 border-slate-700";

    const agentMeta = formatAgentBadge(entry.agent_id);
    const filterKey = level === "ERROR" || level === "FAILED" ? "error" : (level === "PASSED" || level === "SUCCESS" ? "passed" : "info");

    const logRow = document.createElement("div");
    logRow.setAttribute("data-log-filter", filterKey);
    logRow.className = "log-stream-row flex items-start space-x-2 py-1 border-b border-slate-900/50";

    if (State.logFilter === "passed" && filterKey !== "passed") {
      logRow.classList.add("hidden");
    } else if (State.logFilter === "error" && filterKey !== "error") {
      logRow.classList.add("hidden");
    }

    const durHtml = entry.duration_ms ? `<span class="text-[10px] text-slate-500 shrink-0 font-mono">(${entry.duration_ms}ms)</span>` : "";

    logRow.innerHTML = `
      <span class="text-slate-500 text-[10px] select-none flex-shrink-0 pt-0.5">${escapeHtml(entry.timestamp || new Date().toISOString().substring(11, 23))}</span>
      <span class="text-[9px] px-1.5 py-0.5 rounded font-bold uppercase border flex-shrink-0 ${agentMeta.cls}">${escapeHtml(agentMeta.label)}</span>
      <span class="text-[9px] px-1.5 py-0.5 rounded font-bold uppercase border flex-shrink-0 ${badgeClass}">${escapeHtml(level)}</span>
      <span class="text-slate-200 font-sans text-xs break-words leading-relaxed">${escapeHtml(entry.message || "")}</span>
      ${durHtml}
    `;

    area.appendChild(logRow);
    area.scrollTop = area.scrollHeight;

    const countBadge = document.getElementById("logCountBadge");
    if (countBadge) countBadge.innerText = `${State.logs.length} Events`;
  },

  applyFilter(filter) {
    State.logFilter = filter || "all";
    document.querySelectorAll(".log-stream-row").forEach(row => {
      const k = row.getAttribute("data-log-filter");
      const show =
        State.logFilter === "all" ||
        (State.logFilter === "passed" && k === "passed") ||
        (State.logFilter === "error" && k === "error");
      row.classList.toggle("hidden", !show);
    });
  }
};
