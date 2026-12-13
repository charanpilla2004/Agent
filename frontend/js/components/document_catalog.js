/**
 * Document Catalog & Ingested Files Viewer Component
 */

import { ApiClient } from "../api.js";
import { State } from "../state.js";

function escapeHtml(str) {
  if (!str) return "";
  return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

let activeBlobUrl = null;

export const DocumentCatalogComponent = {
  containerId: "documentsTableBody",

  async loadDocuments() {
    const tbody = document.getElementById(this.containerId);
    if (!tbody) return;

    tbody.innerHTML = `<tr><td colspan="7" class="text-center py-8 text-slate-500">Loading catalog from database...</td></tr>`;

    try {
      const docs = await ApiClient.listDocuments(State.activeTenant);
      const countBadge = document.getElementById("docCountBadge");
      if (countBadge) countBadge.innerText = docs.length;

      if (!docs || docs.length === 0) {
        tbody.innerHTML = `<tr><td colspan="7" class="text-center py-8 text-slate-500">No ingested documents found for company '${escapeHtml(State.activeTenant)}'.</td></tr>`;
        return;
      }

      tbody.innerHTML = docs.map(doc => {
        const docId = doc.document_id || doc.id || "";
        const safeName = escapeHtml(doc.file_name || "document");
        const sizeKb = doc.file_size_bytes != null ? `${(doc.file_size_bytes / 1024).toFixed(1)} KB` : "-";
        const isDone = (doc.status || "").toLowerCase() === "completed";

        return `
          <tr class="hover:bg-dark-850/60 border-b border-slate-800 transition">
            <td class="px-4 py-3 font-semibold text-white truncate max-w-[200px]" title="${safeName}">${safeName}</td>
            <td class="px-4 py-3 font-mono text-[11px] text-slate-400">${sizeKb}</td>
            <td class="px-4 py-3 text-slate-300 font-mono text-[11px]">${escapeHtml(doc.mime_type || "-")}</td>
            <td class="px-4 py-3">
              <span class="px-2 py-0.5 rounded-full text-[10px] font-bold ${
                isDone
                  ? "bg-emerald-500/10 text-emerald-400 border border-emerald-500/30"
                  : "bg-teal-500/10 text-teal-400 border border-teal-500/30"
              }">${escapeHtml(doc.status || "unknown")}</span>
            </td>
            <td class="px-4 py-3 font-mono text-[11px] text-indigo-400 truncate max-w-[120px]" title="${escapeHtml(docId)}">${escapeHtml(docId.substring(0, 8))}...</td>
            <td class="px-4 py-3 font-mono text-[10px] text-slate-500 truncate max-w-[220px]" title="${escapeHtml(doc.raw_storage_path || "")}">${escapeHtml(doc.raw_storage_path || "-")}</td>
            <td class="px-4 py-3 text-right whitespace-nowrap space-x-1.5">
              <button type="button" data-doc-id="${escapeHtml(docId)}" data-doc-name="${safeName}" data-doc-mime="${escapeHtml(doc.mime_type || "")}"
                onclick="window.openDocumentPreview(this.getAttribute('data-doc-id'), this.getAttribute('data-doc-name'), this.getAttribute('data-doc-mime'))"
                class="px-2.5 py-1 rounded-lg bg-teal-600/20 hover:bg-teal-600/35 border border-teal-500/40 text-teal-300 font-bold text-xs transition">
                Open File
              </button>
              <button type="button" data-doc-id="${escapeHtml(docId)}" data-doc-name="${safeName}"
                onclick="window.viewDocumentText(this.getAttribute('data-doc-id'), this.getAttribute('data-doc-name'))"
                class="px-2.5 py-1 rounded-lg bg-indigo-600/20 hover:bg-indigo-600/35 border border-indigo-500/30 text-indigo-300 font-bold text-xs transition">
                View Text
              </button>
              <button type="button" onclick="window.inspectDocument('${escapeHtml(docId)}')"
                class="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 font-semibold text-xs transition">
                Manifest
              </button>
              <button type="button" data-doc-id="${escapeHtml(docId)}" data-doc-name="${safeName}"
                onclick="window.deleteCompanyDocument(this.getAttribute('data-doc-id'), this.getAttribute('data-doc-name'))"
                class="px-2.5 py-1 rounded-lg bg-rose-600/20 hover:bg-rose-600/35 border border-rose-500/40 text-rose-300 font-bold text-xs transition">
                Delete
              </button>
            </td>
          </tr>
        `;
      }).join("");

    } catch (err) {
      tbody.innerHTML = `<tr><td colspan="7" class="text-center py-8 text-rose-400">Failed to load documents: ${escapeHtml(err.message)}</td></tr>`;
    }
  },

  async openDocumentPreview(docId, fileName = "Document", mimeType = "") {
    const modal = document.getElementById("documentViewerModal");
    const titleEl = document.getElementById("docViewerTitle");
    const subEl = document.getElementById("docViewerSubtitle");
    const bodyEl = document.getElementById("docViewerBody");
    const newTabBtn = document.getElementById("docViewerNewTabBtn");
    const downloadBtn = document.getElementById("docViewerDownloadBtn");

    if (!modal || !bodyEl) return;

    if (activeBlobUrl) {
      URL.revokeObjectURL(activeBlobUrl);
      activeBlobUrl = null;
    }

    if (titleEl) titleEl.innerText = fileName || "Document";
    if (subEl) subEl.innerText = `Document ID: ${docId} ${mimeType ? `• ${mimeType}` : ""}`;
    bodyEl.innerHTML = `<div class="p-10 text-center text-xs text-slate-400 font-mono">Loading document file...</div>`;
    if (newTabBtn) newTabBtn.classList.add("hidden");
    if (downloadBtn) downloadBtn.classList.add("hidden");
    modal.classList.remove("hidden");
    if (window.lucide) window.lucide.createIcons();

    try {
      const { blob, contentType } = await ApiClient.fetchDocumentFileBlob(docId, false);
      const effectiveType = (contentType || mimeType || "").toLowerCase();
      activeBlobUrl = URL.createObjectURL(blob);

      if (newTabBtn) {
        newTabBtn.classList.remove("hidden");
        newTabBtn.onclick = () => window.open(activeBlobUrl, "_blank", "noopener");
      }
      if (downloadBtn) {
        downloadBtn.classList.remove("hidden");
        downloadBtn.onclick = async () => {
          const dl = await ApiClient.fetchDocumentFileBlob(docId, true);
          const url = URL.createObjectURL(dl.blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = fileName || "document";
          a.click();
          setTimeout(() => URL.revokeObjectURL(url), 1000);
        };
      }

      if (effectiveType.includes("pdf")) {
        bodyEl.innerHTML = `<iframe src="${activeBlobUrl}" class="w-full h-full min-h-[68vh] rounded-xl border border-slate-800 bg-white"></iframe>`;
      } else if (effectiveType.startsWith("image/")) {
        bodyEl.innerHTML = `<div class="flex items-center justify-center h-full"><img src="${activeBlobUrl}" alt="${escapeHtml(fileName)}" class="max-w-full max-h-[72vh] rounded-xl border border-slate-800 shadow-lg" /></div>`;
      } else if (effectiveType.startsWith("text/") || effectiveType.includes("json") || effectiveType.includes("csv") || effectiveType.includes("xml")) {
        const text = await blob.text();
        bodyEl.innerHTML = `<pre class="p-4 rounded-xl bg-dark-900 border border-slate-800 text-xs text-slate-200 font-mono whitespace-pre-wrap leading-relaxed">${escapeHtml(text)}</pre>`;
      } else {
        bodyEl.innerHTML = `
          <div class="p-10 text-center space-y-3">
            <p class="text-xs text-slate-300">Inline browser preview is not supported for <code>${escapeHtml(effectiveType || "this file type")}</code>.</p>
            <p class="text-xs text-slate-400">Use <strong>Open in New Tab</strong> or <strong>Download</strong> above, or switch to <strong>View Text</strong> to read extracted content.</p>
          </div>
        `;
      }
    } catch (err) {
      bodyEl.innerHTML = `<div class="p-6 rounded-xl bg-rose-500/10 border border-rose-500/30 text-xs text-rose-300">${escapeHtml(err.message)}</div>`;
    }
  },

  async viewDocumentText(docId, fileName = "Document") {
    const modal = document.getElementById("documentViewerModal");
    const titleEl = document.getElementById("docViewerTitle");
    const subEl = document.getElementById("docViewerSubtitle");
    const bodyEl = document.getElementById("docViewerBody");
    const newTabBtn = document.getElementById("docViewerNewTabBtn");
    const downloadBtn = document.getElementById("docViewerDownloadBtn");

    if (!modal || !bodyEl) return;

    if (titleEl) titleEl.innerText = `${fileName} — Extracted Text`;
    if (subEl) subEl.innerText = `Document ID: ${docId}`;
    if (newTabBtn) newTabBtn.classList.add("hidden");
    if (downloadBtn) downloadBtn.classList.add("hidden");
    bodyEl.innerHTML = `<div class="p-10 text-center text-xs text-slate-400 font-mono">Loading extracted text elements...</div>`;
    modal.classList.remove("hidden");
    if (window.lucide) window.lucide.createIcons();

    try {
      const elements = await ApiClient.getDocumentElements(docId);
      if (!elements || !elements.length) {
        bodyEl.innerHTML = `<div class="p-8 text-center text-xs text-slate-400">No extracted text elements found yet for this document.</div>`;
        return;
      }

      bodyEl.innerHTML = `
        <div class="space-y-2.5">
          ${elements.map(el => `
            <div class="p-3 rounded-xl bg-dark-900 border border-slate-800 space-y-1">
              <div class="flex items-center justify-between text-[10px] font-mono text-slate-500">
                <span class="text-teal-400 font-bold uppercase">${escapeHtml(el.element_type || "text")}</span>
                <span>Page ${el.page_number || 1}</span>
              </div>
              <p class="text-xs text-slate-200 whitespace-pre-wrap leading-relaxed">${escapeHtml(el.text || "")}</p>
            </div>
          `).join("")}
        </div>
      `;
    } catch (err) {
      bodyEl.innerHTML = `<div class="p-6 rounded-xl bg-rose-500/10 border border-rose-500/30 text-xs text-rose-300">${escapeHtml(err.message)}</div>`;
    }
  },

  closeViewerModal() {
    const modal = document.getElementById("documentViewerModal");
    const bodyEl = document.getElementById("docViewerBody");
    if (modal) modal.classList.add("hidden");
    if (bodyEl) bodyEl.innerHTML = "";
    if (activeBlobUrl) {
      URL.revokeObjectURL(activeBlobUrl);
      activeBlobUrl = null;
    }
  }
};
