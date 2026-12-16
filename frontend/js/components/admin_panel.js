/**
 * Company Admin Panel Component
 * Scoped strictly to the authenticated Admin's business tenant:
 * - Manage Company Invite Code
 * - Provision & toggle connected tenant Users
 * - Quick jump to Company Document Upload & Company Chatbot
 */
import { ApiClient } from "../api.js";
import { State } from "../state.js";

export const AdminPanelComponent = {
  containerId: "adminPanelContainer",

  async render() {
    const container = document.getElementById(this.containerId);
    if (!container) return;

    const user = State.currentUser;
    if (!user || (user.role !== "admin" && user.role !== "super_admin")) {
      container.innerHTML = `<div class="p-8 text-center text-xs text-slate-400">Company Admin access required.</div>`;
      return;
    }

    container.innerHTML = `<div class="p-8 text-center text-xs text-slate-400 font-mono">Loading company workspace...</div>`;

    try {
      const targetTenant = user.role === "super_admin" ? State.activeTenant : null;
      const [ws, companyDocs] = await Promise.all([
        ApiClient.getAdminWorkspace(targetTenant),
        ApiClient.listDocuments(targetTenant || user.tenant_id),
      ]);
      if (!ws) throw new Error("Workspace unavailable");

      container.innerHTML = `
        <div class="space-y-6">
          <!-- Company Header & Invite Code Card -->
          <div class="bg-dark-900 border border-slate-800 rounded-2xl p-5 shadow-xl flex flex-col lg:flex-row lg:items-center justify-between gap-4">
            <div class="space-y-1">
              <div class="flex items-center space-x-2">
                <span class="px-2 py-0.5 rounded-full text-[10px] font-bold bg-indigo-500/20 text-indigo-300 border border-indigo-500/30">COMPANY ADMIN PANEL</span>
                <span class="text-xs font-mono text-teal-400 font-bold">Tenant: ${escapeHtml(ws.tenant_id)}</span>
              </div>
              <h3 class="text-base font-extrabold text-white">${escapeHtml(ws.company_name)}</h3>
              <p class="text-xs text-slate-400">Upload documents for your company and share your Invite Code so employees can query them.</p>
            </div>

            <div class="flex flex-wrap items-center gap-2.5">
              <div class="px-3.5 py-2 rounded-xl bg-dark-950 border border-teal-500/30 flex items-center space-x-2.5">
                <div>
                  <span class="text-[9px] uppercase font-mono text-slate-500 block">Company Invite Code</span>
                  <span id="adminInviteCodeText" class="text-xs font-mono font-bold text-teal-300">${escapeHtml(ws.invite_code || "N/A")}</span>
                </div>
                <button type="button" onclick="window.copyCompanyInviteCode('${escapeHtml(ws.invite_code || "")}', this)" class="px-2 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-[10px] font-bold text-slate-200 transition">Copy</button>
                <button onclick="window.rotateCompanyInviteCode()" class="px-2 py-1 rounded-lg bg-indigo-600/20 hover:bg-indigo-600/30 border border-indigo-500/30 text-[10px] font-bold text-indigo-300 transition">Rotate</button>
              </div>

              <button onclick="window.switchTab('ingestion')" class="px-3.5 py-2.5 rounded-xl bg-teal-600 hover:bg-teal-500 text-white text-xs font-bold transition flex items-center space-x-1.5 shadow-lg shadow-teal-500/20">
                <i data-lucide="upload-cloud" class="w-4 h-4"></i>
                <span>Upload Company Docs</span>
              </button>
              <button onclick="window.switchTab('chat')" class="px-3.5 py-2.5 rounded-xl bg-dark-950 hover:bg-dark-850 border border-slate-700 text-slate-200 text-xs font-bold transition flex items-center space-x-1.5">
                <i data-lucide="bot" class="w-4 h-4 text-emerald-400"></i>
                <span>Company Chatbot</span>
              </button>
            </div>
          </div>

          <!-- Stats Row -->
          <div class="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div class="bg-dark-900 border border-slate-800 rounded-2xl p-4">
              <span class="text-[10px] font-mono uppercase text-slate-500">Connected Users</span>
              <p class="text-2xl font-black text-white mt-1">${ws.stats.total_users}</p>
            </div>
            <div class="bg-dark-900 border border-slate-800 rounded-2xl p-4">
              <span class="text-[10px] font-mono uppercase text-slate-500">Company Documents</span>
              <p class="text-2xl font-black text-teal-400 mt-1">${ws.stats.total_documents}</p>
            </div>
            <div class="bg-dark-900 border border-slate-800 rounded-2xl p-4">
              <span class="text-[10px] font-mono uppercase text-slate-500">Active Indexed Vectors</span>
              <p class="text-2xl font-black text-sky-400 mt-1">${ws.stats.active_vectors}</p>
            </div>
            <div class="bg-dark-900 border border-slate-800 rounded-2xl p-4">
              <span class="text-[10px] font-mono uppercase text-slate-500">Tenant Conversations</span>
              <p class="text-2xl font-black text-emerald-400 mt-1">${ws.stats.total_conversations}</p>
            </div>
          </div>

          <!-- Provision User + Connected Users Table -->
          <div class="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div class="lg:col-span-4 bg-dark-900 border border-slate-800 rounded-2xl p-5 space-y-4">
              <div>
                <h4 class="text-xs font-extrabold text-white uppercase tracking-wider">Add Company User</h4>
                <p class="text-[11px] text-slate-400 mt-0.5">Creates a user bound strictly to <code>${escapeHtml(ws.tenant_id)}</code> for Chatbot &amp; History access.</p>
              </div>
              <form onsubmit="event.preventDefault(); window.adminCreateUser();" class="space-y-3">
                <input id="adminNewFullName" type="text" placeholder="Full Name" class="w-full bg-dark-950 border border-slate-800 rounded-xl px-3 py-2 text-xs text-white focus:outline-none focus:border-teal-500" />
                <input id="adminNewUsername" type="text" required placeholder="Username *" class="w-full bg-dark-950 border border-slate-800 rounded-xl px-3 py-2 text-xs text-white focus:outline-none focus:border-teal-500" />
                <input id="adminNewEmail" type="email" required placeholder="Email Address *" class="w-full bg-dark-950 border border-slate-800 rounded-xl px-3 py-2 text-xs text-white focus:outline-none focus:border-teal-500" />
                <input id="adminNewPassword" type="password" required minlength="6" placeholder="Initial Password (min 6 chars) *" class="w-full bg-dark-950 border border-slate-800 rounded-xl px-3 py-2 text-xs text-white focus:outline-none focus:border-teal-500" />
                <button type="submit" class="w-full py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-bold transition">Create Connected User</button>
              </form>
              <div id="adminCreateUserMsg" class="text-[11px]"></div>
            </div>

            <div class="lg:col-span-8 bg-dark-900 border border-slate-800 rounded-2xl p-5">
              <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-3 border-b border-slate-800 mb-3">
                <h4 class="text-xs font-extrabold text-white uppercase tracking-wider">Connected Company Users (${ws.users.length})</h4>
                <div class="flex items-center space-x-2">
                  <input type="text" oninput="window.filterAdminTable(this, 'adminUsersTbody')" placeholder="Filter users..."
                    class="bg-dark-950 border border-slate-800 rounded-lg px-2.5 py-1 text-[11px] text-slate-200 placeholder-slate-500 focus:outline-none focus:border-teal-500 transition w-40" />
                  <button onclick="window.refreshAdminPanel()" class="text-xs text-teal-400 hover:text-teal-300 font-semibold px-2 py-1 rounded-lg hover:bg-teal-500/10 transition">Refresh</button>
                </div>
              </div>
              <div class="overflow-x-auto">
                <table class="w-full text-left text-xs text-slate-300">
                  <thead class="text-[10px] font-mono uppercase text-slate-500 border-b border-slate-800">
                    <tr>
                      <th class="py-2 pr-3">User</th>
                      <th class="py-2 pr-3">Email</th>
                      <th class="py-2 pr-3">Role</th>
                      <th class="py-2 pr-3">Status</th>
                      <th class="py-2 text-right">Action</th>
                    </tr>
                  </thead>
                  <tbody id="adminUsersTbody" class="divide-y divide-slate-800/60">
                    ${ws.users.map(u => `
                      <tr class="hover:bg-dark-850/60 transition">
                        <td class="py-2.5 pr-3 font-semibold text-white">${escapeHtml(u.full_name || u.username)} <span class="text-[10px] text-slate-500 font-mono">(@${escapeHtml(u.username)})</span></td>
                        <td class="py-2.5 pr-3 text-slate-400">${escapeHtml(u.email)}</td>
                        <td class="py-2.5 pr-3"><span class="px-2 py-0.5 rounded text-[10px] font-mono font-bold ${u.role === 'admin' ? 'bg-indigo-500/20 text-indigo-300' : 'bg-emerald-500/15 text-emerald-300'}">${escapeHtml(u.role.toUpperCase())}</span></td>
                        <td class="py-2.5 pr-3">${u.is_active ? '<span class="text-emerald-400 font-bold">Active</span>' : '<span class="text-rose-400 font-bold">Disabled</span>'}</td>
                        <td class="py-2.5 text-right">
                          ${u.id !== user.id ? `
                            <button onclick="window.toggleCompanyUser('${u.id}', ${!u.is_active})" class="px-2.5 py-1 rounded-lg bg-dark-950 border border-slate-700 hover:border-teal-500 hover:bg-slate-800 text-[10px] font-bold text-slate-300 transition">
                              ${u.is_active ? 'Disable' : 'Enable'}
                            </button>
                          ` : '<span class="text-[10px] text-slate-500 font-mono">You</span>'}
                        </td>
                      </tr>
                    `).join("")}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          <!-- Uploaded Company Documents (View & Open directly from Admin Panel) -->
          <div class="bg-dark-900 border border-slate-800 rounded-2xl p-5 space-y-3">
            <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-3 border-b border-slate-800">
              <div>
                <h4 class="text-xs font-extrabold text-white uppercase tracking-wider">Uploaded Company Documents (${(companyDocs || []).length})</h4>
                <p class="text-[11px] text-slate-400 mt-0.5">Open original files, read extracted content, or inspect manifests for <code>${escapeHtml(ws.tenant_id)}</code>.</p>
              </div>
              <div class="flex items-center space-x-2">
                <input type="text" oninput="window.filterAdminTable(this, 'adminDocsTbody')" placeholder="Filter documents..."
                  class="bg-dark-950 border border-slate-800 rounded-lg px-2.5 py-1 text-[11px] text-slate-200 placeholder-slate-500 focus:outline-none focus:border-teal-500 transition w-44" />
                <button onclick="window.switchTab('documents')" class="text-xs text-teal-400 hover:text-teal-300 font-semibold whitespace-nowrap">Full Catalog →</button>
              </div>
            </div>
            <div class="overflow-x-auto">
              <table class="w-full text-left text-xs text-slate-300">
                <thead class="text-[10px] font-mono uppercase text-slate-500 border-b border-slate-800">
                  <tr>
                    <th class="py-2 pr-3">File Name</th>
                    <th class="py-2 pr-3">Type</th>
                    <th class="py-2 pr-3">Size</th>
                    <th class="py-2 pr-3">Status</th>
                    <th class="py-2 text-right">View / Open</th>
                  </tr>
                </thead>
                <tbody id="adminDocsTbody" class="divide-y divide-slate-800/60">
                  ${(companyDocs && companyDocs.length) ? companyDocs.map(doc => {
                    const docId = doc.document_id || doc.id || "";
                    const safeName = escapeHtml(doc.file_name || "document");
                    const isDone = (doc.status || "").toLowerCase() === "completed";
                    return `
                      <tr class="hover:bg-dark-850/60 transition">
                        <td class="py-2.5 pr-3 font-semibold text-white truncate max-w-[260px]" title="${safeName}">${safeName}</td>
                        <td class="py-2.5 pr-3 font-mono text-[11px] text-slate-400">${escapeHtml(doc.mime_type || "-")}</td>
                        <td class="py-2.5 pr-3 font-mono text-[11px] text-slate-400">${doc.file_size_bytes != null ? (doc.file_size_bytes / 1024).toFixed(1) + ' KB' : '-'}</td>
                        <td class="py-2.5 pr-3">
                          <span class="px-2 py-0.5 rounded-full text-[10px] font-bold ${isDone ? 'bg-emerald-500/15 text-emerald-400' : 'bg-teal-500/15 text-teal-300'}">${escapeHtml(doc.status || 'unknown')}</span>
                        </td>
                        <td class="py-2.5 text-right whitespace-nowrap space-x-1.5">
                          <button type="button" data-doc-id="${escapeHtml(docId)}" data-doc-name="${safeName}" data-doc-mime="${escapeHtml(doc.mime_type || "")}"
                            onclick="window.openDocumentPreview(this.getAttribute('data-doc-id'), this.getAttribute('data-doc-name'), this.getAttribute('data-doc-mime'))"
                            class="px-2.5 py-1 rounded-lg bg-teal-600/20 hover:bg-teal-600/35 border border-teal-500/40 text-teal-300 text-[11px] font-bold">
                            Open File
                          </button>
                          <button type="button" data-doc-id="${escapeHtml(docId)}" data-doc-name="${safeName}"
                            onclick="window.viewDocumentText(this.getAttribute('data-doc-id'), this.getAttribute('data-doc-name'))"
                            class="px-2.5 py-1 rounded-lg bg-indigo-600/20 hover:bg-indigo-600/35 border border-indigo-500/30 text-indigo-300 text-[11px] font-bold">
                            View Text
                          </button>
                          <button type="button" data-doc-id="${escapeHtml(docId)}" data-doc-name="${safeName}"
                            onclick="window.deleteCompanyDocument(this.getAttribute('data-doc-id'), this.getAttribute('data-doc-name'))"
                            class="px-2.5 py-1 rounded-lg bg-rose-600/20 hover:bg-rose-600/35 border border-rose-500/40 text-rose-300 text-[11px] font-bold">
                            Delete
                          </button>
                        </td>
                      </tr>
                    `;
                  }).join("") : `<tr><td colspan="5" class="py-6 text-center text-slate-500">No documents uploaded yet. Click <strong>Upload Company Docs</strong> above to add files.</td></tr>`}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      `;

      if (window.lucide) window.lucide.createIcons();
    } catch (err) {
      container.innerHTML = `<div class="p-6 rounded-2xl bg-rose-500/10 border border-rose-500/30 text-xs text-rose-300">Failed to load Company Admin Panel: ${escapeHtml(err.message)}</div>`;
    }
  }
};

function escapeHtml(str) {
  if (!str) return "";
  return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
