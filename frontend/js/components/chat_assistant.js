/**
 * Interactive Company Knowledge Chatbot & Conversation History Component
 * - Responsive & flexible sizing (collapsible sidebar, auto-expanding composer, fullscreen expand mode)
 * - Hides internal agent orchestration telemetry from standard Users
 * - Interactive quick prompts, source citation cards, suggested follow-ups, copy button & history search
 */
import { ApiClient } from "../api.js";
import { State } from "../state.js";

export const ChatAssistantComponent = {
  containerId: "chatMessagesArea",
  historyListId: "conversationHistoryList",
  _conversations: [],
  _isSending: false,
  _isExpanded: false,
  _sidebarHidden: false,

  async render() {
    const area = document.getElementById(this.containerId);
    const user = State.currentUser;
    const token = localStorage.getItem("auth_token");

    if (!area) return;

    const scopeBadge = document.getElementById("chatTenantScopeBadge");
    if (scopeBadge && user?.tenant_id) {
      scopeBadge.innerText = `Company: ${user.tenant_id}`;
    }

    if (!user || !token) {
      area.innerHTML = "";
      this.appendMessage(
        "assistant",
        `Authentication required: Please <a href="/login" class="underline text-teal-400 font-bold">Sign In</a> to ask questions and view your conversation history.`
      );
      return;
    }

    await this.loadConversationHistoryList();

    if (area.children.length === 0) {
      if (State.activeConversationId) {
        await this.loadConversation(State.activeConversationId);
      } else {
        this.appendWelcomeBanner(user);
      }
    }
  },

  appendWelcomeBanner(user) {
    const isEndUser = !user || ["user", "viewer"].includes((user.role || "").toLowerCase());
    const name = escapeHtml(user?.full_name || user?.username || "there");
    const tenant = escapeHtml(user?.tenant_id || "your company");
    const subtitle = isEndUser
      ? `Welcome, <strong>${name}</strong>. Ask anything about <strong>${tenant}</strong>'s uploaded policies, guides, or documents.`
      : `Signed in as <strong>${name}</strong> (${escapeHtml((user?.role || "").toUpperCase())}) in company workspace <code>${tenant}</code>. Ask a question to retrieve relevant documents.`;

    this.appendMessage("assistant", subtitle);
  },

  async loadConversationHistoryList() {
    const listEl = document.getElementById(this.historyListId);
    if (!listEl || !localStorage.getItem("auth_token")) return;

    try {
      const convs = await ApiClient.listConversations();
      this._conversations = Array.isArray(convs) ? convs : [];
      this.renderHistoryItems(this._conversations);
    } catch (err) {
      listEl.innerHTML = `<p class="text-[11px] text-slate-500 p-2">History unavailable.</p>`;
    }
  },

  filterHistory() {
    const q = (document.getElementById("historySearchInput")?.value || "").trim().toLowerCase();
    if (!q) {
      this.renderHistoryItems(this._conversations);
      return;
    }
    const filtered = this._conversations.filter(
      c =>
        (c.title || "").toLowerCase().includes(q) ||
        (c.conversation_id || "").toLowerCase().includes(q)
    );
    this.renderHistoryItems(filtered, q);
  },

  renderHistoryItems(convs, searchTerm = "") {
    const listEl = document.getElementById(this.historyListId);
    if (!listEl) return;

    if (!convs.length) {
      listEl.innerHTML = searchTerm
        ? `<p class="text-[11px] text-slate-500 p-2">No conversations matching "${escapeHtml(searchTerm)}".</p>`
        : `<p class="text-[11px] text-slate-500 p-2">No conversations yet. Click <strong>New Chat</strong> to start.</p>`;
      return;
    }

    listEl.innerHTML = convs
      .map(c => {
        const active = c.conversation_id === State.activeConversationId;
        const when = c.updated_at || c.created_at;
        const timeLabel = when ? new Date(when).toLocaleDateString() : "";
        return `
          <button onclick="window.openChatConversation('${escapeHtml(c.conversation_id)}')"
            class="w-full text-left px-3 py-2 rounded-xl border text-xs transition group ${
              active
                ? "bg-teal-500/15 border-teal-500/40 text-teal-300 font-bold shadow-sm"
                : "bg-dark-950/60 border-slate-800/80 text-slate-300 hover:border-slate-700 hover:bg-dark-900/80"
            }">
            <div class="truncate">${escapeHtml(c.title || "Conversation")}</div>
            <div class="flex items-center justify-between text-[9px] font-mono text-slate-500 mt-0.5">
              <span class="truncate">${escapeHtml(c.conversation_id)}</span>
              ${timeLabel ? `<span class="shrink-0 ml-1">${escapeHtml(timeLabel)}</span>` : ""}
            </div>
          </button>
        `;
      })
      .join("");
  },

  async startNewConversation() {
    if (!localStorage.getItem("auth_token")) return;
    const conv = await ApiClient.createConversation(`Chat ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`);
    State.activeConversationId = conv.conversation_id;
    State.activeSessionId = conv.session_id;
    localStorage.setItem("active_conversation_id", conv.conversation_id);
    localStorage.setItem("active_session_id", conv.session_id);

    const area = document.getElementById(this.containerId);
    if (area) {
      area.innerHTML = "";
      this.appendWelcomeBanner(State.currentUser);
    }
    const bar = document.getElementById("chatQuickPromptsBar");
    if (bar) bar.classList.remove("hidden");

    await this.loadConversationHistoryList();
    document.getElementById("chatInputBox")?.focus();
  },

  async loadConversation(conversationId) {
    const area = document.getElementById(this.containerId);
    if (!area) return;

    const history = await ApiClient.getConversationMessages(conversationId);
    if (!history) return;

    State.activeConversationId = conversationId;
    localStorage.setItem("active_conversation_id", conversationId);

    area.innerHTML = "";
    if (!history.messages.length) {
      this.appendWelcomeBanner(State.currentUser);
    } else {
      history.messages.forEach(m => {
        const meta = m.metadata || {};
        this.appendMessage(
          m.role,
          escapeHtml(m.content),
          m.role === "assistant"
            ? {
                rawText: m.content,
                sources: Array.isArray(meta.sources) ? meta.sources : [],
                timestamp: m.created_at,
              }
            : { timestamp: m.created_at }
        );
      });
    }
    this.filterHistory();
  },

  toggleHistorySidebar() {
    const sidebar = document.getElementById("chatHistorySidebar");
    if (!sidebar) return;
    this._sidebarHidden = !this._sidebarHidden;
    sidebar.classList.toggle("hidden", this._sidebarHidden);
  },

  toggleExpandMode() {
    const card = document.getElementById("chatShellCard");
    const btn = document.getElementById("chatExpandToggleBtn");
    if (!card) return;

    this._isExpanded = !this._isExpanded;
    if (this._isExpanded) {
      card.classList.add("fixed", "inset-3", "sm:inset-5", "z-50", "!h-auto", "!max-h-none");
      card.classList.remove("h-[calc(100vh-10.25rem)]", "min-h-[480px]", "max-h-[920px]");
      if (btn) {
        btn.innerHTML = `<i data-lucide="minimize-2" class="w-3.5 h-3.5"></i><span class="hidden sm:inline">Compact</span>`;
      }
    } else {
      card.classList.remove("fixed", "inset-3", "sm:inset-5", "z-50", "!h-auto", "!max-h-none");
      card.classList.add("h-[calc(100vh-10.25rem)]", "min-h-[480px]", "max-h-[920px]");
      if (btn) {
        btn.innerHTML = `<i data-lucide="maximize-2" class="w-3.5 h-3.5"></i><span class="hidden sm:inline">Expand</span>`;
      }
    }
    if (window.lucide) window.lucide.createIcons();
  },

  autoResizeInput(el) {
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 144)}px`;
  },

  handleInputKeydown(event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      this.sendMessage();
    }
  },

  useQuickPrompt(text) {
    const input = document.getElementById("chatInputBox");
    if (!input || this._isSending) return;
    input.value = text;
    this.autoResizeInput(input);
    this.sendMessage();
  },

  async sendMessage() {
    if (this._isSending) return;
    const input = document.getElementById("chatInputBox");
    const sendBtn = document.getElementById("chatSendBtn");
    if (!input) return;

    const query = input.value.trim();
    if (!query) return;

    const token = localStorage.getItem("auth_token");
    if (!token) {
      this.appendMessage("assistant", `Please <a href="/login" class="underline text-teal-400 font-bold">Sign In</a> first.`);
      return;
    }

    this._isSending = true;
    if (sendBtn) sendBtn.disabled = true;

    input.value = "";
    this.autoResizeInput(input);
    this.appendMessage("user", escapeHtml(query), { timestamp: new Date().toISOString() });

    const loadingId = this.appendLoadingIndicator();

    try {
      if (!State.activeConversationId || !State.activeSessionId) {
        const conv = await ApiClient.createConversation(query.slice(0, 48));
        State.activeConversationId = conv.conversation_id;
        State.activeSessionId = conv.session_id;
        localStorage.setItem("active_conversation_id", conv.conversation_id);
        localStorage.setItem("active_session_id", conv.session_id);
      }

      // Route query directly through Agent 05 -> Tenant Retrieval & Execution
      let resp;
      try {
        resp = await ApiClient.sendChatMessage(
          query,
          State.activeConversationId,
          State.activeSessionId
        );
      } catch (valErr) {
        if (/session|conversation|denied|expired|revoked|not_found/i.test(valErr.message)) {
          const conv = await ApiClient.createConversation(query.slice(0, 48));
          State.activeConversationId = conv.conversation_id;
          State.activeSessionId = conv.session_id;
          localStorage.setItem("active_conversation_id", conv.conversation_id);
          localStorage.setItem("active_session_id", conv.session_id);
          resp = await ApiClient.sendChatMessage(
            query,
            State.activeConversationId,
            State.activeSessionId
          );
        } else {
          throw valErr;
        }
      }
      this.removeLoadingIndicator(loadingId);

      const answerText = resp.reply || resp.response || "No answer generated.";
      this.appendMessage("assistant", escapeHtml(answerText), {
        rawText: answerText,
        sources: Array.isArray(resp.sources) ? resp.sources : [],
        followups: Array.isArray(resp.suggested_followups) ? resp.suggested_followups : [],
        latencyMs: resp.latency_ms,
        timestamp: new Date().toISOString(),
      });
      await this.loadConversationHistoryList();
    } catch (err) {
      this.removeLoadingIndicator(loadingId);
      this.appendMessage("assistant", `Unable to process question: ${escapeHtml(err.message)}`);
    } finally {
      this._isSending = false;
      if (sendBtn) sendBtn.disabled = false;
      input.focus();
    }
  },

  appendMessage(role, htmlOrText, opts = {}) {
    const area = document.getElementById(this.containerId);
    if (!area) return;

    const isUser = role === "user";
    const isEndUserRole = ["user", "viewer"].includes((State.currentUser?.role || "").toLowerCase());
    const msgDiv = document.createElement("div");
    msgDiv.className = `flex items-start gap-2.5 sm:gap-3 ${isUser ? "justify-end" : ""}`;

    const sources = Array.isArray(opts.sources) ? opts.sources : [];
    const followups = Array.isArray(opts.followups) ? opts.followups : [];
    const sourcesHtml = sources.length
      ? `
        <details class="mt-3 pt-2.5 border-t border-slate-800/80 group">
          <summary class="cursor-pointer list-none flex items-center justify-between text-[11px] font-semibold text-teal-400 hover:text-teal-300 select-none">
            <span class="flex items-center space-x-1.5">
              <i data-lucide="file-text" class="w-3.5 h-3.5"></i>
              <span>${sources.length} Company Document Source${sources.length > 1 ? "s" : ""}</span>
            </span>
            <span class="text-[10px] font-mono text-slate-500 group-open:hidden">Show</span>
            <span class="text-[10px] font-mono text-slate-500 hidden group-open:inline">Hide</span>
          </summary>
          <div class="mt-2 space-y-1.5">
            ${sources
              .map(
                s => `
                  <div class="p-2 rounded-lg bg-dark-950/80 border border-slate-800 text-[11px]">
                    <div class="flex items-center justify-between text-teal-300 font-semibold">
                      <span class="truncate">${escapeHtml(s.file_name || "Company Document")}</span>
                      <span class="font-mono text-[10px] text-slate-400 shrink-0 ml-2">Page ${s.page_number || 1}</span>
                    </div>
                    ${
                      s.snippet
                        ? `<p class="text-slate-400 mt-1 line-clamp-3 leading-snug">${escapeHtml(s.snippet)}</p>`
                        : ""
                    }
                  </div>
                `
              )
              .join("")}
          </div>
        </details>
      `
      : "";

    const followupsHtml = followups.length
      ? `
        <div class="mt-2.5 pt-2 border-t border-slate-800/60 flex flex-wrap gap-1.5">
          ${followups
            .slice(0, 3)
            .map(
              f => `
                <button type="button" data-followup="${escapeHtml(f)}"
                  onclick="window.useQuickChatPrompt(this.getAttribute('data-followup'))"
                  class="px-2.5 py-1 rounded-full bg-dark-950 hover:bg-teal-500/15 border border-slate-800 hover:border-teal-500/40 text-[10px] text-slate-300 hover:text-teal-300 transition text-left">
                  ${escapeHtml(f)}
                </button>
              `
            )
            .join("")}
        </div>
      `
      : "";

    const timeStr = opts.timestamp
      ? new Date(opts.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
      : "";

    const footerActionsHtml = !isUser && opts.rawText
      ? `
        <div class="mt-2 flex items-center justify-between text-[10px] text-slate-500">
          <div class="flex items-center space-x-2">
            ${timeStr ? `<span>${escapeHtml(timeStr)}</span>` : ""}
            ${!isEndUserRole && opts.latencyMs ? `<span class="font-mono">${Math.round(opts.latencyMs)} ms</span>` : ""}
          </div>
          <button type="button" onclick="window.copyChatMessageText(this)"
            data-copy-text="${escapeHtml(opts.rawText)}"
            class="px-2 py-0.5 rounded bg-dark-950 hover:bg-slate-800 border border-slate-800 text-slate-400 hover:text-teal-300 transition">
            Copy
          </button>
        </div>
      `
      : timeStr && isUser
        ? `<div class="mt-1 text-[10px] text-teal-100/75 text-right">${escapeHtml(timeStr)}</div>`
        : "";

    msgDiv.innerHTML = `
      ${!isUser ? `
        <div class="h-8 w-8 rounded-xl bg-teal-600 flex items-center justify-center text-white flex-shrink-0 shadow-sm shadow-teal-500/20">
          <i data-lucide="bot" class="w-4 h-4"></i>
        </div>
      ` : ""}
      <div class="max-w-[90%] sm:max-w-[82%] rounded-2xl px-3.5 py-3 text-xs sm:text-[13px] leading-relaxed break-words ${
        isUser
          ? "bg-teal-600 text-white rounded-tr-none whitespace-pre-wrap shadow-md shadow-teal-500/10"
          : "bg-dark-900 border border-slate-800 text-slate-200 rounded-tl-none shadow-md"
      }">
        <div class="whitespace-pre-wrap">${htmlOrText}</div>
        ${sourcesHtml}
        ${followupsHtml}
        ${footerActionsHtml}
      </div>
      ${isUser ? `
        <div class="h-8 w-8 rounded-xl bg-indigo-600 flex items-center justify-center text-white flex-shrink-0 shadow-sm shadow-indigo-500/20">
          <i data-lucide="user" class="w-4 h-4"></i>
        </div>
      ` : ""}
    `;

    area.appendChild(msgDiv);
    area.scrollTop = area.scrollHeight;
    if (window.lucide) window.lucide.createIcons();
  },

  appendLoadingIndicator() {
    const area = document.getElementById(this.containerId);
    if (!area) return null;

    const id = `loading-${Date.now()}`;
    const loader = document.createElement("div");
    loader.id = id;
    loader.className = "flex items-center space-x-2.5 text-slate-400 text-xs py-2";
    loader.innerHTML = `
      <div class="h-7 w-7 rounded-lg bg-teal-500/20 text-teal-400 flex items-center justify-center">
        <i data-lucide="loader-2" class="w-3.5 h-3.5 animate-spin"></i>
      </div>
      <span>Searching your company's documents...</span>
    `;
    area.appendChild(loader);
    area.scrollTop = area.scrollHeight;
    if (window.lucide) window.lucide.createIcons();
    return id;
  },

  removeLoadingIndicator(id) {
    if (!id) return;
    const el = document.getElementById(id);
    if (el) el.remove();
  }
};

function escapeHtml(str) {
  if (!str) return "";
  return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
