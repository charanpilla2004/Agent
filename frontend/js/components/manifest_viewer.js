/**
 * Canonical Manifest & Multi-Agent Content Inspector Component
 * Displays real, original content from Agent 01 and semantically enriched metadata from Agent 02.
 */

import { ApiClient } from "../api.js";
import { State } from "../state.js";

export const ManifestViewerComponent = {
  containerId: "manifestContentArea",
  activeInspectorSubTab: "agent01_raw", // 'agent01_raw' | 'agent02_enriched' | 'raw_json'
  currentDocData: null,
  currentManifest: null,
  currentEnriched: null,

  async inspectDocument(docId) {
    const area = document.getElementById(this.containerId);
    if (!area) return;

    area.innerHTML = `
      <div class="text-center py-16 text-slate-400 font-mono text-xs flex flex-col items-center justify-center space-y-3">
        <div class="h-8 w-8 border-2 border-teal-400 border-t-transparent rounded-full animate-spin"></div>
        <p>Retrieving real extracted content and semantic enrichment for <span class="text-teal-300 font-bold">${docId}</span>...</p>
      </div>
    `;

    try {
      const [doc, manifest, enriched] = await Promise.all([
        ApiClient.getDocument(docId),
        ApiClient.getDocumentManifest(docId).catch(() => null),
        ApiClient.getEnrichedDocument(docId, State.activeTenant).catch(() => null),
      ]);

      if (!doc) {
        area.innerHTML = `<div class="text-rose-400 py-12 text-center text-xs font-mono">Document ${docId} not found in database.</div>`;
        return;
      }

      this.currentDocData = doc;
      this.currentManifest = manifest;
      this.currentEnriched = enriched;

      this.render();
    } catch (err) {
      area.innerHTML = `<div class="text-rose-400 py-12 text-center text-xs font-mono">Failed to inspect document: ${err.message}</div>`;
    }
  },

  setSubTab(tabName) {
    this.activeInspectorSubTab = tabName;
    this.render();
  },

  render() {
    const area = document.getElementById(this.containerId);
    if (!area || !this.currentDocData) return;

    const doc = this.currentDocData;
    const manifest = this.currentManifest;
    const enriched = this.currentEnriched;

    const elements = (manifest && manifest.elements) ? manifest.elements : [];
    const elementsCount = elements.length;
    const pagesCount = doc.total_pages || (manifest ? manifest.total_pages : 1);

    area.innerHTML = `
      <div class="space-y-5">
        
        <!-- Header Bar with Document Metadata -->
        <div class="flex flex-col md:flex-row md:items-center justify-between gap-3 bg-dark-950 p-4 rounded-xl border border-slate-800 text-xs">
          <div class="flex items-center space-x-3">
            <div class="h-9 w-9 rounded-lg bg-teal-500/10 text-teal-400 flex items-center justify-center flex-shrink-0">
              <i data-lucide="file-text" class="w-5 h-5"></i>
            </div>
            <div>
              <div class="flex items-center space-x-2">
                <span class="text-slate-400 text-[11px] uppercase tracking-wider font-mono">File:</span>
                <strong class="text-white text-sm">${doc.file_name}</strong>
                <span class="text-[10px] px-2 py-0.5 rounded-full font-bold bg-teal-500/20 text-teal-300 border border-teal-500/30 uppercase">${doc.status}</span>
              </div>
              <div class="text-slate-400 text-[11px] font-mono mt-0.5">
                ID: <span class="text-slate-300">${doc.document_id}</span> • MIME: <span class="text-indigo-400">${doc.mime_type}</span>
              </div>
            </div>
          </div>

          <div class="flex items-center space-x-4 text-xs font-mono self-end md:self-auto border-t md:border-t-0 pt-2 md:pt-0 border-slate-800">
            <div>
              <span class="text-slate-500 block text-[10px] uppercase">Elements</span>
              <span class="text-teal-400 font-bold">${elementsCount}</span>
            </div>
            <div>
              <span class="text-slate-500 block text-[10px] uppercase">Pages</span>
              <span class="text-indigo-400 font-bold">${pagesCount}</span>
            </div>
            <div>
              <span class="text-slate-500 block text-[10px] uppercase">Size</span>
              <span class="text-slate-300 font-bold">${(doc.file_size_bytes / 1024).toFixed(1)} KB</span>
            </div>
          </div>
        </div>

        <!-- Inspector Sub-Tabs -->
        <div class="flex items-center space-x-2 border-b border-slate-800 pb-2">
          <button onclick="window.setInspectorSubTab('agent01_raw')"
            class="px-3.5 py-1.5 rounded-xl text-xs font-bold transition flex items-center space-x-2 border ${
              this.activeInspectorSubTab === 'agent01_raw'
                ? 'bg-teal-500/20 text-teal-300 border-teal-500/40 shadow-sm'
                : 'text-slate-400 hover:text-slate-200 border-transparent hover:border-slate-800'
            }">
            <i data-lucide="layers" class="w-3.5 h-3.5"></i>
            <span>Agent 01: Original Ingested Content (${elementsCount})</span>
          </button>

          <button onclick="window.setInspectorSubTab('agent02_enriched')"
            class="px-3.5 py-1.5 rounded-xl text-xs font-bold transition flex items-center space-x-2 border ${
              this.activeInspectorSubTab === 'agent02_enriched'
                ? 'bg-indigo-500/20 text-indigo-300 border-indigo-500/40 shadow-sm'
                : 'text-slate-400 hover:text-slate-200 border-transparent hover:border-slate-800'
            }">
            <i data-lucide="sparkles" class="w-3.5 h-3.5"></i>
            <span>Agent 02: Semantic Enrichment & Entities ${enriched ? '✓' : ''}</span>
          </button>

          <button onclick="window.setInspectorSubTab('raw_json')"
            class="px-3.5 py-1.5 rounded-xl text-xs font-bold transition flex items-center space-x-2 border ${
              this.activeInspectorSubTab === 'raw_json'
                ? 'bg-slate-800 text-white border-slate-700 shadow-sm'
                : 'text-slate-400 hover:text-slate-200 border-transparent hover:border-slate-800'
            }">
            <i data-lucide="file-code" class="w-3.5 h-3.5"></i>
            <span>Raw Manifest JSON</span>
          </button>
        </div>

        <!-- TAB CONTENT 1: AGENT 01 ORIGINAL CONTENT -->
        ${this.activeInspectorSubTab === 'agent01_raw' ? `
          <div class="space-y-4">
            <div class="flex items-center justify-between">
              <h4 class="text-xs font-bold text-slate-300 uppercase tracking-wider flex items-center space-x-1.5">
                <i data-lucide="align-left" class="w-4 h-4 text-teal-400"></i>
                <span>Verbatim Extracted Content Elements (Canonical Flow)</span>
              </h4>
              <span class="text-[11px] font-mono text-slate-500">Pipeline: ${doc.pipeline_type || 'native'}</span>
            </div>

            ${elements.length > 0 ? `
              <div class="space-y-3 max-h-[550px] overflow-y-auto pr-2 custom-scrollbar">
                ${elements.map((el, i) => `
                  <div class="bg-dark-950 p-3.5 rounded-xl border border-slate-800/80 hover:border-slate-700 transition">
                    <div class="flex items-center justify-between text-[11px] font-mono text-slate-400 mb-2 pb-2 border-b border-slate-900">
                      <div class="flex items-center space-x-2">
                        <span class="px-2 py-0.5 rounded bg-slate-800 font-bold text-teal-300">#${el.reading_order_index != null ? el.reading_order_index : i}</span>
                        <span class="text-slate-300 uppercase font-semibold">${el.element_type || 'text'}</span>
                        <span class="text-slate-600">•</span>
                        <span>Page ${el.page_number}</span>
                      </div>
                      <div class="flex items-center space-x-2">
                        <span class="text-slate-500">Confidence:</span>
                        <span class="text-emerald-400 font-bold">${el.confidence ? (el.confidence * 100).toFixed(0) + '%' : '100%'}</span>
                      </div>
                    </div>
                    <div class="text-xs text-slate-200 font-sans whitespace-pre-wrap leading-relaxed select-text">${escapeHtml(el.text || '')}</div>
                  </div>
                `).join("")}
              </div>
            ` : `
              <div class="bg-dark-950 p-8 rounded-xl border border-slate-800 text-center text-slate-500 font-mono text-xs">
                No element breakdown available in manifest yet.
              </div>
            `}
          </div>
        ` : ''}

        <!-- TAB CONTENT 2: AGENT 02 SEMANTIC ENRICHMENT -->
        ${this.activeInspectorSubTab === 'agent02_enriched' ? `
          <div class="space-y-5">
            ${enriched ? `
              <!-- Taxonomy Classification & Quality Summary -->
              <div class="grid grid-cols-1 md:grid-cols-4 gap-3">
                <div class="bg-dark-950 p-3.5 rounded-xl border border-slate-800">
                  <span class="text-[10px] text-slate-500 font-mono uppercase block">Document Taxonomy</span>
                  <div class="flex items-center space-x-2 mt-1">
                    <span class="text-sm font-extrabold text-white capitalize">${enriched.classification?.document_type || 'Document'}</span>
                    <span class="text-[10px] px-2 py-0.5 rounded bg-indigo-500/20 text-indigo-300 font-mono">${enriched.classification?.confidence ? (enriched.classification.confidence * 100).toFixed(0) + '%' : ''}</span>
                  </div>
                </div>

                <div class="bg-dark-950 p-3.5 rounded-xl border border-slate-800">
                  <span class="text-[10px] text-slate-500 font-mono uppercase block">Domain</span>
                  <span class="text-sm font-extrabold text-emerald-400 capitalize block mt-1">${enriched.classification?.domain || 'General'}</span>
                </div>

                <div class="bg-dark-950 p-3.5 rounded-xl border border-slate-800">
                  <span class="text-[10px] text-slate-500 font-mono uppercase block">Factual Grounding Score</span>
                  <div class="flex items-center space-x-2 mt-1">
                    <span class="text-sm font-extrabold text-teal-400 font-mono">${((enriched.quality?.factual_consistency_score || 1.0) * 100).toFixed(0)}%</span>
                    <span class="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 font-bold uppercase">${enriched.quality?.validation_status || 'passed'}</span>
                  </div>
                </div>

                <div class="bg-dark-950 p-3.5 rounded-xl border border-slate-800">
                  <span class="text-[10px] text-slate-500 font-mono uppercase block">Noise Reduction</span>
                  <span class="text-sm font-extrabold text-slate-200 font-mono block mt-1">${(enriched.quality?.noise_reduction_percentage || 0).toFixed(1)}% stripped</span>
                </div>
              </div>

              <!-- Extracted Summary -->
              ${enriched.summary ? `
                <div class="bg-dark-950 p-4 rounded-xl border border-slate-800">
                  <span class="text-[10px] text-slate-500 font-mono uppercase tracking-wider block mb-1 flex items-center space-x-1">
                    <i data-lucide="sparkles" class="w-3.5 h-3.5 text-indigo-400"></i>
                    <span>Document Summary (Agent 02)</span>
                  </span>
                  <p class="text-xs text-slate-300 leading-relaxed font-sans">${escapeHtml(enriched.summary)}</p>
                </div>
              ` : ''}

              <!-- Extracted Business Entities Table -->
              <div class="bg-dark-950 rounded-xl border border-slate-800 overflow-hidden">
                <div class="p-3.5 border-b border-slate-800 flex items-center justify-between">
                  <h5 class="text-xs font-bold text-white flex items-center space-x-2">
                    <i data-lucide="tag" class="w-4 h-4 text-teal-400"></i>
                    <span>Extracted Entities (${(enriched.entities || []).length})</span>
                  </h5>
                  <span class="text-[10px] font-mono text-slate-500">Character Offset Grounding</span>
                </div>

                <div class="max-h-[300px] overflow-y-auto custom-scrollbar">
                  <table class="w-full text-left text-xs font-sans">
                    <thead class="bg-dark-900/80 text-[10px] font-mono text-slate-400 uppercase tracking-wider border-b border-slate-800">
                      <tr>
                        <th class="py-2.5 px-4">Entity Text</th>
                        <th class="py-2.5 px-4">Category</th>
                        <th class="py-2.5 px-4">Normalized Value</th>
                        <th class="py-2.5 px-4">Page / Offset</th>
                        <th class="py-2.5 px-4 text-right">Grounding Status</th>
                      </tr>
                    </thead>
                    <tbody class="divide-y divide-slate-800/60 font-mono text-[11px]">
                      ${(enriched.entities || []).map(ent => `
                        <tr class="hover:bg-slate-900/50 transition">
                          <td class="py-2.5 px-4 font-bold text-slate-200">${escapeHtml(ent.text)}</td>
                          <td class="py-2.5 px-4">
                            <span class="px-2 py-0.5 rounded font-bold text-[10px] ${
                              ent.type === 'INVOICE_NUMBER' ? 'bg-amber-500/10 text-amber-300 border border-amber-500/30' :
                              ent.type === 'ORGANIZATION' ? 'bg-indigo-500/10 text-indigo-300 border border-indigo-500/30' :
                              ent.type === 'MONEY' ? 'bg-emerald-500/10 text-emerald-300 border border-emerald-500/30' :
                              'bg-slate-800 text-slate-300 border border-slate-700'
                            }">${ent.type}</span>
                          </td>
                          <td class="py-2.5 px-4 text-slate-400">${escapeHtml(String(ent.normalized_value || ent.text))}</td>
                          <td class="py-2.5 px-4 text-slate-500">P.${ent.page || 1} [${ent.start ?? '?'}:${ent.end ?? '?'}]</td>
                          <td class="py-2.5 px-4 text-right">
                            <span class="text-[10px] font-bold px-1.5 py-0.5 rounded ${ent.verified ? 'bg-emerald-500/20 text-emerald-300' : 'bg-rose-500/20 text-rose-300'}">
                              ${ent.verified ? 'VERIFIED ✓' : 'UNVERIFIED ✕'}
                            </span>
                          </td>
                        </tr>
                      `).join("")}
                    </tbody>
                  </table>
                </div>
              </div>

              <!-- Cleaned Text Box -->
              <div class="bg-dark-950 p-4 rounded-xl border border-slate-800">
                <span class="text-[10px] text-slate-500 font-mono uppercase tracking-wider block mb-2 flex items-center space-x-1">
                  <i data-lucide="align-left" class="w-3.5 h-3.5 text-teal-400"></i>
                  <span>Cleaned Text Representation (Headers & Footers Stripped)</span>
                </span>
                <div class="p-3 bg-dark-900 rounded-lg border border-slate-800/80 text-xs text-slate-200 font-sans whitespace-pre-wrap max-h-48 overflow-y-auto custom-scrollbar select-text leading-relaxed">
                  ${escapeHtml(enriched.cleaned_content?.text || '')}
                </div>
              </div>
            ` : `
              <div class="bg-dark-950 p-8 rounded-xl border border-slate-800 text-center text-slate-400 font-mono text-xs space-y-2">
                <i data-lucide="clock" class="w-6 h-6 mx-auto text-amber-400"></i>
                <p>Enrichment contract not yet assembled for this document.</p>
                <p class="text-slate-500 text-[11px]">Upload a file to trigger the Agent 01 $\to$ Agent 02 enrichment pipeline.</p>
              </div>
            `}
          </div>
        ` : ''}

        <!-- TAB CONTENT 3: RAW JSON CONTRACT -->
        ${this.activeInspectorSubTab === 'raw_json' ? `
          <div class="space-y-2">
            <span class="text-[10px] text-slate-500 font-mono uppercase">Full Serialized Payload</span>
            <pre class="bg-dark-950 p-4 rounded-xl border border-slate-800 text-teal-300 font-mono text-[11px] overflow-x-auto max-h-[500px] custom-scrollbar">${escapeHtml(JSON.stringify(enriched || manifest || doc, null, 2))}</pre>
          </div>
        ` : ''}

      </div>
    `;

    if (window.lucide) {
      window.lucide.createIcons();
    }
  }
};

function escapeHtml(str) {
  if (!str) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

window.setInspectorSubTab = (tabName) => {
  ManifestViewerComponent.setSubTab(tabName);
};
