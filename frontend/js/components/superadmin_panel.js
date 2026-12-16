/**
 * Super Admin Panel Component
 * Platform-wide oversight across all business tenants, users, documents, jobs, and full pipeline access.
 */
import { ApiClient } from "../api.js";
import { State } from "../state.js";

export const SuperAdminPanelComponent = {
  containerId: "superAdminPanelContainer",

  async render() {
    const container = document.getElementById(this.containerId);
    if (!container) return;

    const user = State.currentUser;
    if (!user || user.role !== "super_admin") {
      container.innerHTML = `<div class="p-8 text-center text-xs text-slate-400">Platform Super Admin privileges required.</div>`;
      return;
    }

    container.innerHTML = `<div class="p-8 text-center text-xs text-slate-400 font-mono">Loading multi-tenant platform overview...</div>`;

    try {
      const overview = await ApiClient.getSuperAdminOverview();
      if (!overview) throw new Error("Overview unavailable");

      // Sync header Super Admin tenant switcher dynamically
      const saSelect = document.getElementById("superAdminTenantSelect");
      if (saSelect) {
        const currentVal = State.activeTenant;
        const options = overview.tenants.map(
          t => `<option value="${escapeHtml(t.tenant_id)}" class="bg-dark-900 text-white">${escapeHtml(t.company_name)} (${escapeHtml(t.tenant_id)})</option>`
        );
        saSelect.innerHTML = `<option value="platform_admin" class="bg-dark-900 text-white">All / platform_admin</option>` + options.join("");
        if (currentVal && [...saSelect.options].some(o => o.value === currentVal)) {
          saSelect.value = currentVal;
        }
      }

      container.innerHTML = `
        <div class="space-y-6">
          <div class="bg-dark-900 border border-indigo-500/30 rounded-2xl p-5 shadow-xl flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div>
              <span class="px-2 py-0.5 rounded-full text-[10px] font-bold bg-indigo-500/20 text-indigo-300 border border-indigo-500/30">SUPER ADMIN CONSOLE</span>
              <h3 class="text-base font-extrabold text-white mt-1.5">Platform Multi-Tenant Directory &amp; Full Orchestration</h3>
              <p class="text-xs text-slate-400 mt-0.5">Inspect every registered business tenant, user directory, ingestion jobs, and all platform capabilities.</p>
            </div>
            <button onclick="window.refreshSuperAdminPanel()" class="px-3.5 py-2 rounded-xl bg-dark-950 border border-slate-700 hover:border-teal-500 text-teal-400 text-xs font-bold transition self-start sm:self-auto">
              Refresh Platform
            </button>
          </div>

          <!-- Platform Stats -->
          <div class="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div class="bg-dark-900 border border-slate-800 rounded-2xl p-4">
              <span class="text-[10px] font-mono uppercase text-slate-500">Registered Tenants</span>
              <p class="text-2xl font-black text-teal-400 mt-1">${overview.platform_stats.total_tenants}</p>
            </div>
            <div class="bg-dark-900 border border-slate-800 rounded-2xl p-4">
              <span class="text-[10px] font-mono uppercase text-slate-500">Platform Users</span>
              <p class="text-2xl font-black text-white mt-1">${overview.platform_stats.total_users}</p>
            </div>
            <div class="bg-dark-900 border border-slate-800 rounded-2xl p-4">
              <span class="text-[10px] font-mono uppercase text-slate-500">Total Documents</span>
              <p class="text-2xl font-black text-sky-400 mt-1">${overview.platform_stats.total_documents}</p>
            </div>
            <div class="bg-dark-900 border border-slate-800 rounded-2xl p-4">
              <span class="text-[10px] font-mono uppercase text-slate-500">Recent Pipeline Jobs</span>
              <p class="text-2xl font-black text-indigo-400 mt-1">${overview.platform_stats.total_recent_jobs}</p>
            </div>
          </div>

          <!-- All Business Tenants Table -->
          <div class="bg-dark-900 border border-slate-800 rounded-2xl p-5 space-y-3">
            <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-2 border-b border-slate-800">
              <h4 class="text-xs font-extrabold text-white uppercase tracking-wider">All Business Tenants (${overview.tenants.length})</h4>
              <input type="text" oninput="window.filterAdminTable(this, 'superAdminTenantsTbody')" placeholder="Search tenants..."
                class="bg-dark-950 border border-slate-800 rounded-lg px-2.5 py-1 text-[11px] text-slate-200 placeholder-slate-500 focus:outline-none focus:border-teal-500 transition w-48" />
            </div>
            <div class="overflow-x-auto">
              <table class="w-full text-left text-xs text-slate-300">
                <thead class="text-[10px] font-mono uppercase text-slate-500 border-b border-slate-800">
                  <tr>
                    <th class="py-2 pr-3">Company</th>
                    <th class="py-2 pr-3">Tenant ID</th>
                    <th class="py-2 pr-3">Invite Code</th>
                    <th class="py-2 pr-3">Users</th>
                    <th class="py-2 pr-3">Docs</th>
                    <th class="py-2 pr-3">Vectors</th>
                    <th class="py-2 pr-3">Chats</th>
                    <th class="py-2 text-right">Inspect</th>
                  </tr>
                </thead>
                <tbody id="superAdminTenantsTbody" class="divide-y divide-slate-800/60">
                  ${overview.tenants.length ? overview.tenants.map(t => `
                    <tr class="hover:bg-dark-850/60 transition">
                      <td class="py-2.5 pr-3 font-bold text-white">${escapeHtml(t.company_name)}</td>
                      <td class="py-2.5 pr-3 font-mono text-teal-400">${escapeHtml(t.tenant_id)}</td>
                      <td class="py-2.5 pr-3 font-mono text-slate-400">${escapeHtml(t.invite_code || "-")}</td>
                      <td class="py-2.5 pr-3">${t.users_count}</td>
                      <td class="py-2.5 pr-3">${t.documents_count}</td>
                      <td class="py-2.5 pr-3">${t.active_vectors}</td>
                      <td class="py-2.5 pr-3">${t.conversations_count}</td>
                      <td class="py-2.5 text-right whitespace-nowrap space-x-1.5">
                        <button onclick="window.superAdminInspectTenant('${escapeHtml(t.tenant_id)}', 'admin')" class="px-2.5 py-1 rounded-lg bg-emerald-600/20 hover:bg-emerald-600/30 border border-emerald-500/30 text-emerald-300 text-[10px] font-bold transition">
                          Admin →
                        </button>
                        <button onclick="window.superAdminInspectTenant('${escapeHtml(t.tenant_id)}', 'documents')" class="px-2.5 py-1 rounded-lg bg-teal-600/20 hover:bg-teal-600/30 border border-teal-500/30 text-teal-300 text-[10px] font-bold transition">
                          Docs →
                        </button>
                        <button onclick="window.superAdminInspectTenant('${escapeHtml(t.tenant_id)}', 'ingestion')" class="px-2.5 py-1 rounded-lg bg-indigo-600/20 hover:bg-indigo-600/30 border border-indigo-500/30 text-indigo-300 text-[10px] font-bold transition">
                          Pipeline →
                        </button>
                      </td>
                    </tr>
                  `).join("") : `<tr><td colspan="8" class="py-6 text-center text-slate-500">No business tenants registered yet.</td></tr>`}
                </tbody>
              </table>
            </div>
          </div>

          <!-- All Platform Users -->
          <div class="bg-dark-900 border border-slate-800 rounded-2xl p-5 space-y-3">
            <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-2 border-b border-slate-800">
              <h4 class="text-xs font-extrabold text-white uppercase tracking-wider">All Platform Users (${overview.users.length})</h4>
              <input type="text" oninput="window.filterAdminTable(this, 'superAdminUsersTbody')" placeholder="Search users or tenants..."
                class="bg-dark-950 border border-slate-800 rounded-lg px-2.5 py-1 text-[11px] text-slate-200 placeholder-slate-500 focus:outline-none focus:border-teal-500 transition w-48" />
            </div>
            <div class="overflow-x-auto">
              <table class="w-full text-left text-xs text-slate-300">
                <thead class="text-[10px] font-mono uppercase text-slate-500 border-b border-slate-800">
                  <tr>
                    <th class="py-2 pr-3">Username</th>
                    <th class="py-2 pr-3">Email</th>
                    <th class="py-2 pr-3">Tenant ID</th>
                    <th class="py-2 pr-3">Role</th>
                    <th class="py-2">Status</th>
                  </tr>
                </thead>
                <tbody id="superAdminUsersTbody" class="divide-y divide-slate-800/60">
                  ${overview.users.map(u => `
                    <tr class="hover:bg-dark-850/60 transition">
                      <td class="py-2 pr-3 font-semibold text-white">${escapeHtml(u.username)}</td>
                      <td class="py-2 pr-3 text-slate-400">${escapeHtml(u.email)}</td>
                      <td class="py-2 pr-3 font-mono text-teal-400">${escapeHtml(u.tenant_id)}</td>
                      <td class="py-2 pr-3"><span class="px-2 py-0.5 rounded text-[10px] font-mono font-bold bg-slate-800 text-slate-200">${escapeHtml(u.role.toUpperCase())}</span></td>
                      <td class="py-2">${u.is_active ? '<span class="text-emerald-400">Active</span>' : '<span class="text-rose-400">Disabled</span>'}</td>
                    </tr>
                  `).join("")}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      `;

      if (window.lucide) window.lucide.createIcons();
    } catch (err) {
      container.innerHTML = `<div class="p-6 rounded-2xl bg-rose-500/10 border border-rose-500/30 text-xs text-rose-300">Failed to load Super Admin Console: ${escapeHtml(err.message)}</div>`;
    }
  }
};

function escapeHtml(str) {
  if (!str) return "";
  return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
