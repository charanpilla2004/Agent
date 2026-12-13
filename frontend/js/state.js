/**
 * Reactive State Management for Multi-Agent UI
 */

export const State = {
  activeTab: "ingestion",
  activeAgentId: "agent_01_document_ingestion",
  orchestrationViewMode: "individual", // "individual" (one-by-one) | "pipeline" (end-to-end)
  selectedStepId: 1, // Currently selected step node for deep inspection
  stepDetailViewMode: "output", // "output" (view step output artifact) | "telemetry" (metrics) | "logs" (execution log)
  modalActiveAgentId: "agent_01_document_ingestion", // Active agent in "View All Step Outputs" modal
  activeTenant: (JSON.parse(localStorage.getItem("auth_user") || "null")?.tenant_id) || localStorage.getItem("auth_tenant") || "default_tenant",
  activeConversationId: localStorage.getItem("active_conversation_id") || null,
  activeSessionId: localStorage.getItem("active_session_id") || null,
  selectedFile: null,
  currentJobId: null,
  jobTelemetry: null,
  latestJobData: null,
  latestEnrichedData: null,
  latestChunksData: null,
  latestIndexData: null,
  isProcessing: false,
  startTime: null,
  timerInterval: null,
  pollingInterval: null,
  logs: [],
  streamedBackendLogCount: 0,
  logFilter: "all",
  currentUser: JSON.parse(localStorage.getItem("auth_user") || "null"),

  listeners: [],

  subscribe(listener) {
    this.listeners.push(listener);
    return () => {
      this.listeners = this.listeners.filter(l => l !== listener);
    };
  },

  notify(event, data) {
    this.listeners.forEach(l => l(event, data, this));
  },

  setTenant(tenant) {
    this.activeTenant = tenant;
    localStorage.setItem("auth_tenant", tenant);
    this.notify("tenant_changed", tenant);
  },

  setActiveTab(tab) {
    this.activeTab = tab;
    this.notify("tab_changed", tab);
  },

  setActiveAgent(agentId) {
    this.activeAgentId = agentId;
    this.selectedStepId = 1; // reset to first step when switching agents
    this.notify("agent_switched", agentId);
  },

  setSelectedStep(stepId) {
    this.selectedStepId = stepId;
    this.notify("step_selected", stepId);
  },

  setStepDetailTab(tab) {
    this.stepDetailViewMode = tab;
    this.notify("step_detail_tab_changed", tab);
  },

  setModalAgent(agentId) {
    this.modalActiveAgentId = agentId;
    this.notify("modal_agent_switched", agentId);
  },

  setOrchestrationViewMode(mode) {
    this.orchestrationViewMode = mode;
    this.notify("view_mode_changed", mode);
  },

  addLog(entry) {
    this.logs.push(entry);
    this.notify("log_added", entry);
  },

  clearLogs() {
    this.logs = [];
    this.streamedBackendLogCount = 0;
    this.notify("logs_cleared");
  }
};

