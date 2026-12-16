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
  _abortController: null,
  _userAborted: false,
  _activeLoadingId: null,
  _deletingId: null,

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
        : `
          <div class="p-3 text-center space-y-2">
            <p class="text-[11px] text-slate-500">No conversations yet. Click <strong>New Chat</strong> to start.</p>
            <button type="button" onclick="window.startNewChatConversation()" class="px-2.5 py-1 rounded-lg bg-teal-600/20 hover:bg-teal-600/30 border border-teal-500/30 text-[11px] text-teal-300 font-semibold transition">
              + Start a Chat
            </button>
          </div>
        `;
      return;
    }

    listEl.innerHTML = convs
      .map(c => {
        const active = c.conversation_id === State.activeConversationId;
        const when = c.updated_at || c.created_at;
        const timeLabel = when ? new Date(when).toLocaleDateString() : "";
        const safeId = escapeHtml(c.conversation_id);
        const safeTitle = escapeHtml(c.title || "Conversation");
        const isDeleting = this._deletingId === c.conversation_id;
        return `
          <div class="group w-full flex items-center gap-1.5 px-2.5 py-2 rounded-xl border text-xs transition ${
            active
              ? "bg-teal-500/15 border-teal-500/40 text-teal-300 shadow-sm"
              : "bg-dark-950/60 border-slate-800/80 text-slate-300 hover:border-slate-700 hover:bg-dark-900/80"
          }">
            <button type="button" onclick="window.openChatConversation('${safeId}')" class="flex-1 min-w-0 text-left">
              <div class="truncate ${active ? "font-bold text-teal-200" : "font-medium text-slate-200"}">${safeTitle}</div>
              <div class="flex items-center justify-between text-[9px] font-mono text-slate-500 mt-0.5">
                <span class="truncate">${safeId}</span>
                ${timeLabel ? `<span class="shrink-0 ml-1">${escapeHtml(timeLabel)}</span>` : ""}
              </div>
            </button>
            <button type="button"
              onclick="event.stopPropagation(); window.deleteChatConversation('${safeId}')"
              ${isDeleting ? "disabled" : ""}
              title="Delete conversation"
              aria-label="Delete conversation ${safeTitle}"
              class="p-1.5 rounded-lg text-slate-500 hover:text-rose-300 hover:bg-rose-500/15 focus:outline-none focus:ring-1 focus:ring-rose-500/40 transition shrink-0 opacity-75 group-hover:opacity-100 disabled:opacity-40">
              <i data-lucide="${isDeleting ? "loader-2" : "trash-2"}" class="w-3.5 h-3.5 ${isDeleting ? "animate-spin" : ""}"></i>
            </button>
          </div>
        `;
      })
      .join("");
    if (window.lucide) window.lucide.createIcons();
  },

  async deleteConversation(conversationId) {
    if (!conversationId || this._deletingId) return;
    this._deletingId = conversationId;
    this.filterHistory();

    try {
      if (this._isSending && State.activeConversationId === conversationId) {
        this.stopGeneration(true);
      }

      await ApiClient.deleteConversation(conversationId);
      this._conversations = this._conversations.filter(c => c.conversation_id !== conversationId);

      if (State.activeConversationId === conversationId) {
        State.activeConversationId = null;
        State.activeSessionId = null;
        localStorage.removeItem("active_conversation_id");
        localStorage.removeItem("active_session_id");

        const area = document.getElementById(this.containerId);
        if (area) {
          area.innerHTML = "";
          this.appendWelcomeBanner(State.currentUser);
          this.appendStatusNotice("Conversation deleted.");
        }
      }
      this.filterHistory();
    } catch (err) {
      this.appendStatusNotice(`Could not delete conversation: ${err.message || "Unknown error"}`, true);
    } finally {
      this._deletingId = null;
      this.filterHistory();
    }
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
    State.activeSessionId = null;
    localStorage.setItem("active_conversation_id", conversationId);
    localStorage.removeItem("active_session_id");

    area.innerHTML = "";
    if (!history.messages.length) {
      this.appendWelcomeBanner(State.currentUser);
    } else {
      history.messages.forEach(m => {
        const meta = m.metadata || {};
        const sources = Array.isArray(m.citations) && m.citations.length
          ? m.citations
          : Array.isArray(meta.sources) ? meta.sources : [];
        this.appendMessage(
          m.role,
          escapeHtml(m.content),
          m.role === "assistant"
            ? {
                rawText: m.content,
                sources,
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
      card.classList.remove("h-[calc(100vh-9.5rem)]", "min-h-[500px]");
      if (btn) {
        btn.innerHTML = `<i data-lucide="minimize-2" class="w-3.5 h-3.5"></i><span class="hidden sm:inline">Compact</span>`;
      }
    } else {
      card.classList.remove("fixed", "inset-3", "sm:inset-5", "z-50", "!h-auto", "!max-h-none");
      card.classList.add("h-[calc(100vh-9.5rem)]", "min-h-[500px]");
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

  setSendingState(isSending) {
    this._isSending = isSending;
    const sendBtn = document.getElementById("chatSendBtn");
    const stopBtn = document.getElementById("chatStopBtn");
    const quickBar = document.getElementById("chatQuickPromptsBar");
    if (sendBtn) {
      sendBtn.disabled = isSending;
      sendBtn.classList.toggle("hidden", isSending);
    }
    if (stopBtn) {
      stopBtn.classList.toggle("hidden", !isSending);
    }
    if (quickBar) {
      quickBar.querySelectorAll("button").forEach(b => {
        b.disabled = isSending;
        b.classList.toggle("opacity-50", isSending);
        b.classList.toggle("pointer-events-none", isSending);
      });
    }
    if (window.lucide) window.lucide.createIcons();
  },

  stopGeneration(silent = false) {
    if (!this._isSending && !this._abortController) return;
    this._userAborted = true;
    try {
      this._abortController?.abort();
    } catch (_) {
      // ignore abort errors
    }
    this._abortController = null;
    this.removeLoadingIndicator(this._activeLoadingId);
    this._activeLoadingId = null;
    this.setSendingState(false);
    if (!silent) {
      this.appendStatusNotice("Query execution stopped.");
    }
    document.getElementById("chatInputBox")?.focus();
  },

  appendStatusNotice(text, isError = false) {
    const area = document.getElementById(this.containerId);
    if (!area) return;
    const notice = document.createElement("div");
    notice.className = `flex items-center space-x-2 text-[11px] py-1.5 px-3 rounded-xl border w-fit ${
      isError
        ? "bg-rose-500/10 border-rose-500/30 text-rose-300"
        : "bg-slate-800/60 border-slate-700/70 text-slate-300"
    }`;
    notice.innerHTML = `<i data-lucide="${isError ? "alert-circle" : "square"}" class="w-3 h-3 shrink-0"></i><span>${escapeHtml(text)}</span>`;
    area.appendChild(notice);
    area.scrollTop = area.scrollHeight;
    if (window.lucide) window.lucide.createIcons();
  },

  async sendMessage() {
    if (this._isSending) return;
    const input = document.getElementById("chatInputBox");
    if (!input) return;

    const query = input.value.trim();
    if (!query) return;

    const token = localStorage.getItem("auth_token");
    if (!token) {
      this.appendMessage("assistant", `Please <a href="/login" class="underline text-teal-400 font-bold">Sign In</a> first.`);
      return;
    }

    const controller = new AbortController();
    this._abortController = controller;
    this._userAborted = false;
    this.setSendingState(true);

    input.value = "";
    this.autoResizeInput(input);
    this.appendMessage("user", escapeHtml(query), { timestamp: new Date().toISOString() });

    const loadingId = this.appendLoadingIndicator();
    this._activeLoadingId = loadingId;

    try {
      if (!State.activeConversationId || !State.activeSessionId) {
        const conv = await ApiClient.createConversation(query.slice(0, 48), controller.signal);
        State.activeConversationId = conv.conversation_id;
        State.activeSessionId = conv.session_id;
        localStorage.setItem("active_conversation_id", conv.conversation_id);
        localStorage.setItem("active_session_id", conv.session_id);
      }

      if (controller.signal.aborted) {
        throw new DOMException("Aborted", "AbortError");
      }

      // Route query directly through Agent 05 -> Tenant Retrieval & Execution
      let resp;
      try {
        resp = await ApiClient.sendChatMessage(
          query,
          State.activeConversationId,
          State.activeSessionId,
          controller.signal
        );
      } catch (valErr) {
        if (valErr.name === "AbortError" || this._userAborted || controller.signal.aborted) {
          throw valErr;
        }
        if (/session|conversation|denied|expired|revoked|not_found/i.test(valErr.message)) {
          const conv = await ApiClient.createConversation(query.slice(0, 48), controller.signal);
          State.activeConversationId = conv.conversation_id;
          State.activeSessionId = conv.session_id;
          localStorage.setItem("active_conversation_id", conv.conversation_id);
          localStorage.setItem("active_session_id", conv.session_id);
          resp = await ApiClient.sendChatMessage(
            query,
            State.activeConversationId,
            State.activeSessionId,
            controller.signal
          );
        } else {
          throw valErr;
        }
      }

      if (controller.signal.aborted || this._userAborted) {
        return;
      }

      this.removeLoadingIndicator(loadingId);
      this._activeLoadingId = null;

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
      this._activeLoadingId = null;
      if (err?.name === "AbortError" || this._userAborted || controller.signal.aborted) {
        await this.loadConversationHistoryList().catch(() => {});
        return;
      }
      this.appendMessage("assistant", `Unable to process question: ${escapeHtml(err.message)}`);
    } finally {
      if (this._abortController === controller) {
        this._abortController = null;
      }
      this._activeLoadingId = null;
      this.setSendingState(false);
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

    const bubbleClasses = isUser
      ? "max-w-[85%] sm:max-w-[72%] bg-gradient-to-br from-teal-600 to-emerald-600 text-white rounded-2xl rounded-tr-sm px-4 py-2.5 text-xs sm:text-[13px] leading-relaxed break-words shadow-md shadow-teal-500/15"
      : "max-w-[92%] sm:max-w-[84%] bg-dark-900 border border-slate-800 text-slate-200 rounded-2xl rounded-tl-sm px-4 py-3 text-xs sm:text-[13px] leading-relaxed break-words shadow-md";

    msgDiv.innerHTML = `${!isUser ? `<div class="h-8 w-8 rounded-xl bg-teal-600 flex items-center justify-center text-white flex-shrink-0 shadow-sm shadow-teal-500/20"><i data-lucide="bot" class="w-4 h-4"></i></div>` : ""}<div class="${bubbleClasses}"><div class="whitespace-pre-wrap">${htmlOrText}</div>${sourcesHtml}${followupsHtml}${footerActionsHtml}</div>${isUser ? `<div class="h-8 w-8 rounded-xl bg-indigo-600 flex items-center justify-center text-white flex-shrink-0 shadow-sm shadow-indigo-500/20"><i data-lucide="user" class="w-4 h-4"></i></div>` : ""}`;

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
    loader.className = "flex items-center justify-between gap-3 bg-dark-900/70 border border-slate-800 rounded-2xl px-3.5 py-2.5 text-slate-300 text-xs w-fit max-w-full";
    loader.innerHTML = `
      <div class="flex items-center space-x-2.5">
        <div class="h-7 w-7 rounded-lg bg-teal-500/20 text-teal-400 flex items-center justify-center shrink-0">
          <i data-lucide="loader-2" class="w-3.5 h-3.5 animate-spin"></i>
        </div>
        <span>Searching your company's documents...</span>
      </div>
      <button type="button" onclick="window.stopChatGeneration()" class="px-2.5 py-1 rounded-lg bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/35 text-rose-300 text-[11px] font-bold flex items-center space-x-1 transition shrink-0">
        <i data-lucide="square" class="w-2.5 h-2.5 fill-current"></i>
        <span>Stop</span>
      </button>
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
