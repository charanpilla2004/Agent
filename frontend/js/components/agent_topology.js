/**
 * Agent Topology & Multi-Agent Ecosystem Component
 */

import { AGENTS_REGISTRY, PIPELINE_TRACKS } from "../config.js";
import { ApiClient } from "../api.js";

export const AgentTopologyComponent = {
  containerId: "topologyGridContainer",

  render() {
    const container = document.getElementById(this.containerId);
    if (!container) return;

    const docAgents = AGENTS_REGISTRY.filter(a => a.track === "document");
    const queryAgents = AGENTS_REGISTRY.filter(a => a.track === "query");

    const renderAgentCard = (agent) => {
      const isLocked = agent.isLocked || agent.status === "locked";
      return `
      <div class="bg-dark-900 border ${isLocked ? 'border-slate-800/80 opacity-75' : 'border-slate-800 hover:border-teal-500/50'} rounded-2xl p-5 shadow-xl transition flex flex-col justify-between group">
        <div>
          <div class="flex items-center justify-between mb-3">
            <div class="h-10 w-10 rounded-xl bg-slate-800 flex items-center justify-center ${isLocked ? 'text-amber-400' : 'text-teal-400 group-hover:bg-teal-500/10'} transition">
              <i data-lucide="${isLocked ? 'lock' : agent.icon}" class="w-5 h-5"></i>
            </div>
            <span class="text-[10px] px-2 py-0.5 rounded-full font-bold ${isLocked ? 'bg-amber-500/10 text-amber-300 border border-amber-500/30' : agent.accentBg + ' ' + agent.accentText + ' border ' + agent.accentBorder}">
              ${isLocked ? 'LOCKED 🔒' : agent.badge}
            </span>
          </div>
          
          <h3 class="text-sm font-extrabold text-white">${agent.name}</h3>
          <p class="text-xs text-slate-400 mt-1 line-clamp-2 leading-relaxed">${isLocked ? agent.lockedMessage || 'Awaiting implementation.' : agent.role}</p>

          <div class="mt-4 pt-3 border-t border-slate-800/80 space-y-1.5 text-xs">
            <div class="flex items-center justify-between">
              <span class="text-slate-500 font-mono text-[10px] uppercase">Stages</span>
              <span class="font-bold ${isLocked ? 'text-slate-500' : 'text-slate-300'}">${agent.stages.length} Orchestration Stages</span>
            </div>
            ${agent.inputContract ? `
              <div class="flex items-center justify-between">
                <span class="text-slate-500 font-mono text-[10px] uppercase">Input Contract</span>
                <span class="font-mono text-[10px] text-indigo-400 font-bold">${agent.inputContract}</span>
              </div>
            ` : ''}
            ${agent.outputContract ? `
              <div class="flex items-center justify-between">
                <span class="text-slate-500 font-mono text-[10px] uppercase">Output Contract</span>
                <span class="font-mono text-[10px] text-teal-400 font-bold">${agent.outputContract}</span>
              </div>
            ` : ''}
          </div>
        </div>

        <div class="mt-5 pt-3 border-t border-slate-800 flex items-center justify-between">
          <span class="text-[10px] font-mono text-slate-500">ID: ${agent.id}</span>
          <button onclick="window.switchTab('ingestion'); window.switchActiveAgent('${agent.id}'); window.setOrchestrationMode('individual');"
            class="px-2.5 py-1 rounded-lg bg-dark-950 border border-slate-700 hover:border-teal-500 ${isLocked ? 'text-amber-400 hover:text-amber-300' : 'text-teal-400'} font-bold text-xs transition flex items-center space-x-1">
            ${isLocked ? '<i data-lucide="lock" class="w-3 h-3"></i><span>Inspect Lock →</span>' : '<span>Open Stepper →</span>'}
          </button>
        </div>
      </div>
    `;
    };

    container.innerHTML = `
      <div class="space-y-6">
        <!-- Track 1: Document Pipeline (A1-A4) -->
        <div class="p-5 rounded-2xl bg-dark-950/60 border border-teal-500/25 space-y-4">
          <div class="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-800">
            <div class="flex items-center space-x-2.5">
              <div class="h-8 w-8 rounded-lg bg-teal-500/15 text-teal-400 flex items-center justify-center border border-teal-500/30">
                <i data-lucide="database" class="w-4 h-4"></i>
              </div>
              <div>
                <h4 class="text-xs font-extrabold text-teal-300 uppercase tracking-wider">${PIPELINE_TRACKS.document.title}</h4>
                <p class="text-[11px] text-slate-400">${PIPELINE_TRACKS.document.subtitle}</p>
              </div>
            </div>
            <span class="text-[10px] font-mono px-2.5 py-1 rounded-full bg-teal-500/15 text-teal-300 border border-teal-500/30">${PIPELINE_TRACKS.document.badge}</span>
          </div>
          <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            ${docAgents.map(renderAgentCard).join("")}
          </div>
        </div>

        <!-- Connected Orchestration Bridge -->
        <div class="flex items-center justify-center">
          <div class="px-5 py-2 rounded-full bg-dark-950 border border-teal-500/30 text-xs font-mono text-slate-300 flex flex-wrap items-center justify-center gap-3 shadow-lg">
            <span class="text-sky-400 font-bold">A4: VectorIndexManifest</span>
            <i data-lucide="arrow-right-left" class="w-4 h-4 text-teal-400"></i>
            <span class="text-slate-400">Orchestration Handoff (ChromaDB Vector Store + BM25)</span>
            <i data-lucide="arrow-right-left" class="w-4 h-4 text-emerald-400"></i>
            <span class="text-emerald-400 font-bold">A5–A12: Query Understanding &amp; Retrieval</span>
          </div>
        </div>

        <!-- Track 2: Query Understanding & Retrieval Pipeline (8 Agents: A5-A12) -->
        <div class="p-5 rounded-2xl bg-dark-950/60 border border-emerald-500/25 space-y-4">
          <div class="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-800">
            <div class="flex items-center space-x-2.5">
              <div class="h-8 w-8 rounded-lg bg-emerald-500/15 text-emerald-400 flex items-center justify-center border border-emerald-500/30">
                <i data-lucide="message-square-code" class="w-4 h-4"></i>
              </div>
              <div>
                <h4 class="text-xs font-extrabold text-emerald-300 uppercase tracking-wider">${PIPELINE_TRACKS.query.title}</h4>
                <p class="text-[11px] text-slate-400">${PIPELINE_TRACKS.query.subtitle}</p>
              </div>
            </div>
            <span class="text-[10px] font-mono px-2.5 py-1 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">${PIPELINE_TRACKS.query.badge}</span>
          </div>
          <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            ${queryAgents.map(renderAgentCard).join("")}
          </div>
        </div>
      </div>
    `;

    if (window.lucide) {
      window.lucide.createIcons();
    }
  }
};

