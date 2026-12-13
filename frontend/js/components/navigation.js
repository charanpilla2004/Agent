/**
 * Navigation & Header Component
 */

import { State } from "../state.js";

const ALL_TABS = ["superadmin", "admin", "ingestion", "documents", "inspector", "topology", "chat"];

const BASE_INACTIVE_TAB_CLASSES =
  "tab-btn flex items-center space-x-2 py-3 border-b-2 border-transparent text-slate-400 hover:text-slate-200 transition whitespace-nowrap";
const BASE_ACTIVE_TAB_CLASSES =
  "tab-btn flex items-center space-x-2 py-3 border-b-2 border-teal-500 text-teal-400 font-bold transition whitespace-nowrap";

export const NavigationComponent = {
  init() {
    this.updateUserAuthUI();
  },

  getAllowedTabsForRole(role) {
    const r = (role || "").toLowerCase();
    if (r === "super_admin") {
      return ["superadmin", "admin", "ingestion", "documents", "inspector", "topology", "chat"];
    }
    if (r === "admin" || r === "editor") {
      return ["admin", "ingestion", "documents", "inspector", "chat"];
    }
    if (r === "user" || r === "viewer") {
      return ["chat"];
    }
    return [];
  },

  getLandingTabForRole(role) {
    const r = (role || "").toLowerCase();
    if (r === "super_admin") return "superadmin";
    if (r === "admin" || r === "editor") return "admin";
    return "chat";
  },

  switchTab(tabId) {
    const user = State.currentUser;
    const token = localStorage.getItem("auth_token");
    if (!user || !token) {
      this.applyAuthGateUI(false);
      return;
    }

    const allowed = this.getAllowedTabsForRole(user.role);
    const targetTab = allowed.includes(tabId) ? tabId : this.getLandingTabForRole(user.role);
    State.setActiveTab(targetTab);

    ALL_TABS.forEach(id => {
      const btn = document.getElementById(`tabBtn-${id}`);
      if (!btn) return;
      const isAllowed = allowed.includes(id);
      if (!isAllowed) {
        btn.className = `${BASE_INACTIVE_TAB_CLASSES} hidden`;
      } else if (id === targetTab) {
        btn.className = BASE_ACTIVE_TAB_CLASSES;
      } else {
        btn.className = BASE_INACTIVE_TAB_CLASSES;
      }
    });

    // Toggle Tab Contents
    document.querySelectorAll(".tab-content-pane").forEach(pane => {
      pane.classList.add("hidden");
    });

    const activePane = document.getElementById(`tabContent-${targetTab}`);
    if (activePane) {
      activePane.classList.remove("hidden");
    }

    // Trigger tab-specific refreshes
    if (targetTab === "documents" && window.refreshDocumentsCatalog) {
      window.refreshDocumentsCatalog();
    } else if (targetTab === "topology" && window.refreshTopologyGrid) {
      window.refreshTopologyGrid();
    } else if (targetTab === "admin" && window.refreshAdminPanel) {
      window.refreshAdminPanel();
    } else if (targetTab === "superadmin" && window.refreshSuperAdminPanel) {
      window.refreshSuperAdminPanel();
    } else if (targetTab === "chat" && window.refreshChatAssistant) {
      window.refreshChatAssistant();
    }
  },

  applyAuthGateUI(isAuthenticated) {
    const navBar = document.getElementById("mainNavTabsBar");
    const authPanel = document.getElementById("authRequiredPanel");
    if (navBar) {
      navBar.classList.toggle("hidden", !isAuthenticated);
    }
    if (authPanel) {
      authPanel.classList.toggle("hidden", isAuthenticated);
    }
    if (!isAuthenticated) {
      document.querySelectorAll(".tab-content-pane").forEach(pane => {
        pane.classList.add("hidden");
      });
    }
  },

  updateUserAuthUI() {
    const user = State.currentUser;
    const token = localStorage.getItem("auth_token");
    const loginBtn = document.getElementById("loginBtnLink");
    const userPill = document.getElementById("userProfilePill");
    const lockedTenantLabel = document.getElementById("lockedTenantLabel");
    const tenantLockPill = document.getElementById("tenantLockPill");
    const saWrap = document.getElementById("superAdminTenantSelectorWrap");
    const agentPill = document.getElementById("headerActiveAgentPill");
    const orchChain = document.getElementById("headerOrchestrationChain");
    const brandTitle = document.getElementById("headerBrandTitle");
    const brandSubtitle = document.getElementById("headerBrandSubtitle");

    if (user && user.username && token) {
      const role = (user.role || "user").toLowerCase();
      const isSuperAdmin = role === "super_admin";
      const isEndUser = role === "user" || role === "viewer";

      // Never expose internal orchestration pills or agent pipeline status to standard users
      if (agentPill) agentPill.style.display = isEndUser ? "none" : "";
      if (orchChain) orchChain.style.display = isEndUser ? "none" : "";
      if (brandTitle) {
        brandTitle.innerText = isEndUser ? "Company Knowledge Assistant" : "Multi-Agent RAG";
      }
      if (brandSubtitle) {
        brandSubtitle.innerText = isEndUser
          ? "Answers grounded strictly in your company's documents"
          : "Multimodal Parsing, Layout Preservation & Manifest Assembly";
      }

      // Bind activeTenant strictly for users & company admins; allow inspection selector for super_admin
      if (!isSuperAdmin) {
        State.setTenant(user.tenant_id);
      } else if (!State.activeTenant) {
        State.setTenant(user.tenant_id || "platform_admin");
      }

      if (tenantLockPill) {
        tenantLockPill.classList.toggle("hidden", isSuperAdmin);
        if (!isSuperAdmin) {
          tenantLockPill.className =
            "flex items-center space-x-1.5 bg-dark-950 border border-teal-500/40 rounded-lg px-2.5 py-1 text-xs";
        }
      }
      if (saWrap) {
        saWrap.classList.toggle("hidden", !isSuperAdmin);
        saWrap.classList.toggle("flex", isSuperAdmin);
      }
      if (lockedTenantLabel) lockedTenantLabel.innerText = user.tenant_id;

      if (loginBtn) loginBtn.style.display = "none";
      if (userPill) {
        userPill.style.display = "flex";
        const initialEl = document.getElementById("userInitial");
        const nameEl = document.getElementById("userNameLabel");
        const roleEl = document.getElementById("userRoleBadge");

        if (initialEl) initialEl.innerText = (user.full_name || user.username).charAt(0).toUpperCase();
        if (nameEl) nameEl.innerText = user.full_name || user.username;
        if (roleEl) roleEl.innerText = role.toUpperCase();
      }

      this.applyAuthGateUI(true);
      const allowed = this.getAllowedTabsForRole(role);
      const initialTab = allowed.includes(State.activeTab)
        ? State.activeTab
        : this.getLandingTabForRole(role);
      this.switchTab(initialTab);
    } else {
      if (agentPill) agentPill.style.display = "none";
      if (orchChain) orchChain.style.display = "none";
      if (lockedTenantLabel) lockedTenantLabel.innerText = "Sign in required";
      if (tenantLockPill) {
        tenantLockPill.className =
          "flex items-center space-x-1.5 bg-dark-950 border border-amber-500/30 rounded-lg px-2.5 py-1 text-xs";
      }
      if (saWrap) {
        saWrap.classList.add("hidden");
        saWrap.classList.remove("flex");
      }
      if (loginBtn) loginBtn.style.display = "flex";
      if (userPill) userPill.style.display = "none";
      this.applyAuthGateUI(false);
    }
  }
};

