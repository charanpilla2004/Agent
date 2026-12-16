/**
 * Main Application Lifecycle Orchestrator
 */

import { AGENTS_REGISTRY, getAgentById } from "./config.js";
import { State } from "./state.js";
import { ApiClient } from "./api.js";
import { NavigationComponent } from "./components/navigation.js";
import { OrchestrationComponent } from "./components/orchestration.js";
import { DropzoneComponent } from "./components/dropzone.js";
import { LogStreamComponent } from "./components/log_stream.js";
import { DocumentCatalogComponent } from "./components/document_catalog.js";
import { ManifestViewerComponent } from "./components/manifest_viewer.js";
import { AgentTopologyComponent } from "./components/agent_topology.js";
import { ChatAssistantComponent } from "./components/chat_assistant.js";
import { AdminPanelComponent } from "./components/admin_panel.js";
import { SuperAdminPanelComponent } from "./components/superadmin_panel.js";

// Global Window Bindings for HTML Template Events
window.switchTab = (tabId) => NavigationComponent.switchTab(tabId);
window.switchActiveAgent = (agentId) => {
  State.setActiveAgent(agentId);
  const docId = State.latestJobData?.document_id || State.jobTelemetry?.document_id;
  if (docId) {
    if ((agentId === "agent_02_document_cleaning_enrichment" || agentId === "agent_02_chunking_enrichment") && !State.latestEnrichedData) {
      ApiClient.getEnrichedDocument(docId, State.activeTenant).then(enr => {
        if (enr) {
          State.latestEnrichedData = enr;
          OrchestrationComponent.render();
        }
      }).catch(() => { });
    }
    if (agentId === "agent_03_intelligent_chunking" && !State.latestChunksData) {
      ApiClient.getChunkManifest(docId, State.activeTenant).then(chks => {
        if (chks) {
          State.latestChunksData = chks;
          OrchestrationComponent.render();
        }
      }).catch(() => { });
    }
    if (agentId === "agent_04_indexing_embedding" && !State.latestIndexData) {
      ApiClient.getIndexManifest(docId, State.activeTenant).then(idx => {
        if (idx) {
          State.latestIndexData = idx;
          OrchestrationComponent.render();
        }
      }).catch(() => { });
    }
  }
  OrchestrationComponent.render();
};
window.setOrchestrationMode = (mode) => {
  State.setOrchestrationViewMode(mode);
  OrchestrationComponent.render();
};
window.selectStepDetails = (stepId) => OrchestrationComponent.selectStep(stepId);
window.setStepDetailTab = (tab) => {
  State.setStepDetailTab(tab);
  OrchestrationComponent.renderStepDetails();
};
window.openAllStepOutputsModal = () => OrchestrationComponent.openAllOutputsModal();
window.closeAllStepOutputsModal = () => OrchestrationComponent.closeAllOutputsModal();
window.switchModalAgent = (agentId) => OrchestrationComponent.switchModalAgent(agentId);
window.toggleAllStepAccordions = (expand) => OrchestrationComponent.toggleAllAccordions(expand);
window.copyStepOutput = (stepKey) => OrchestrationComponent.copyStepOutput(stepKey);
window.downloadStepOutput = (stepKey) => OrchestrationComponent.downloadStepOutput(stepKey);
window.downloadAllStepOutputs = () => OrchestrationComponent.downloadAllOutputs();
window.toggleAccordionItem = (id) => OrchestrationComponent.toggleAccordionItem(id);
window.resetStepper = () => OrchestrationComponent.resetStepper();
window.resetOrchestrationPipeline = () => {
  State.latestJobData = null;
  State.jobTelemetry = null;
  State.latestEnrichedData = null;
  State.latestChunksData = null;
  State.latestElementsData = null;
  State.latestManifestData = null;
  State.selectedFile = null;
  State.currentJobId = null;
  State.clearLogs();
  LogStreamComponent.render();
  OrchestrationComponent.resetStepper();
  OrchestrationComponent.render();
  DropzoneComponent.render();
  LogStreamComponent.appendLog({
    level: "INFO",
    message: "Pipeline state reset to initial idle state. Ready for new document upload.",
  });
};
window.onTenantChange = () => {
  // Tenant is strictly bound to verified authenticated business user; ignore arbitrary switching
  if (State.currentUser && State.currentUser.tenant_id) {
    State.setTenant(State.currentUser.tenant_id);
  }
  DocumentCatalogComponent.loadDocuments();
};
window.onSuperAdminTenantChange = () => {
  const saSelect = document.getElementById("superAdminTenantSelect");
  if (!saSelect || !State.currentUser || State.currentUser.role !== "super_admin") return;
  const selected = saSelect.value || "platform_admin";
  State.setTenant(selected);
  DocumentCatalogComponent.loadDocuments();
  if (State.activeTab === "admin") {
    AdminPanelComponent.render();
  }
};
window.superAdminInspectTenant = (tenantId, targetTab = "documents") => {
  if (!State.currentUser || State.currentUser.role !== "super_admin") return;
  State.setTenant(tenantId);
  const saSelect = document.getElementById("superAdminTenantSelect");
  if (saSelect && [...saSelect.options].some(o => o.value === tenantId)) {
    saSelect.value = tenantId;
  }
  NavigationComponent.switchTab(targetTab);
  DocumentCatalogComponent.loadDocuments();
};
window.refreshAdminPanel = () => AdminPanelComponent.render();
window.refreshSuperAdminPanel = () => SuperAdminPanelComponent.render();
window.refreshChatAssistant = () => ChatAssistantComponent.render();
window.startNewChatConversation = () => ChatAssistantComponent.startNewConversation();
window.openChatConversation = (conversationId) => ChatAssistantComponent.loadConversation(conversationId);
window.deleteChatConversation = (conversationId) => ChatAssistantComponent.deleteConversation(conversationId);
window.stopChatGeneration = () => ChatAssistantComponent.stopGeneration();
window.filterChatHistory = () => ChatAssistantComponent.filterHistory();
window.toggleChatHistorySidebar = () => ChatAssistantComponent.toggleHistorySidebar();
window.toggleChatExpandMode = () => ChatAssistantComponent.toggleExpandMode();
window.autoResizeChatInput = (el) => ChatAssistantComponent.autoResizeInput(el);
window.handleChatInputKeydown = (e) => ChatAssistantComponent.handleInputKeydown(e);
window.useQuickChatPrompt = (text) => ChatAssistantComponent.useQuickPrompt(text);
window.copyChatMessageText = async (btn) => {
  const txt = btn?.getAttribute("data-copy-text") || "";
  if (!txt) return;
  try {
    await navigator.clipboard.writeText(txt);
    const prev = btn.innerText;
    btn.innerText = "Copied";
    setTimeout(() => {
      btn.innerText = prev;
    }, 1500);
  } catch (e) {
    // ignore clipboard errors
  }
};
window.copyCompanyInviteCode = async (code, btn = null) => {
  if (!code) return;
  try {
    await navigator.clipboard.writeText(code);
    if (btn) {
      const prev = btn.innerText;
      btn.innerText = "Copied!";
      setTimeout(() => {
        btn.innerText = prev;
      }, 1500);
    }
  } catch (e) {
    // ignore clipboard failures in restricted contexts
  }
};
window.filterAdminTable = (inputEl, tbodyId) => {
  const tbody = document.getElementById(tbodyId);
  if (!tbody) return;
  const term = (inputEl?.value || "").trim().toLowerCase();
  tbody.querySelectorAll("tr").forEach(row => {
    const text = (row.textContent || "").toLowerCase();
    row.style.display = !term || text.includes(term) ? "" : "none";
  });
};
window.rotateCompanyInviteCode = async () => {
  try {
    const res = await ApiClient.rotateInviteCode(
      State.currentUser?.role === "super_admin" ? State.activeTenant : null
    );
    const el = document.getElementById("adminInviteCodeText");
    if (el && res?.invite_code) el.innerText = res.invite_code;
    AdminPanelComponent.render();
  } catch (err) {
    alert(err.message || "Failed to rotate invite code");
  }
};
window.adminCreateUser = async () => {
  const msgEl = document.getElementById("adminCreateUserMsg");
  const fullName = document.getElementById("adminNewFullName")?.value?.trim() || "";
  const username = document.getElementById("adminNewUsername")?.value?.trim() || "";
  const email = document.getElementById("adminNewEmail")?.value?.trim() || "";
  const password = document.getElementById("adminNewPassword")?.value || "";
  try {
    if (msgEl) msgEl.innerHTML = `<span class="text-slate-400">Creating user...</span>`;
    await ApiClient.createCompanyUser(
      { username, email, password, full_name: fullName },
      State.currentUser?.role === "super_admin" ? State.activeTenant : null
    );
    if (msgEl) msgEl.innerHTML = `<span class="text-emerald-400">User created and connected to tenant.</span>`;
    AdminPanelComponent.render();
  } catch (err) {
    if (msgEl) msgEl.innerHTML = `<span class="text-rose-400">${err.message || "Failed to create user"}</span>`;
  }
};
window.toggleCompanyUser = async (userId, isActive) => {
  try {
    await ApiClient.toggleCompanyUserStatus(
      userId,
      isActive,
      State.currentUser?.role === "super_admin" ? State.activeTenant : null
    );
    AdminPanelComponent.render();
  } catch (err) {
    alert(err.message || "Failed to update user status");
  }
};
window.logoutUser = async () => {
  await ApiClient.logout();
  localStorage.removeItem("auth_token");
  localStorage.removeItem("auth_user");
  localStorage.removeItem("auth_tenant");
  localStorage.removeItem("active_conversation_id");
  localStorage.removeItem("active_session_id");
  window.location.href = "/login";
};
window.refreshDocumentsCatalog = () => DocumentCatalogComponent.loadDocuments();
window.openDocumentPreview = (docId, fileName, mimeType) => DocumentCatalogComponent.openDocumentPreview(docId, fileName, mimeType);
window.viewDocumentText = (docId, fileName) => DocumentCatalogComponent.viewDocumentText(docId, fileName);
window.closeDocumentViewerModal = () => DocumentCatalogComponent.closeViewerModal();
window.deleteCompanyDocument = async (docId, fileName = "this document") => {
  if (!docId) return;
  if (!confirm(`Delete '${fileName}' permanently? This removes the document, chunks, and indexed vectors for your company.`)) {
    return;
  }
  try {
    await ApiClient.deleteDocument(docId);
    if (State.latestJobData?.document_id === docId) {
      State.latestJobData = null;
      State.jobTelemetry = null;
      State.latestEnrichedData = null;
      State.latestChunksData = null;
      State.latestIndexData = null;
      State.latestElementsData = null;
      State.latestManifestData = null;
      OrchestrationComponent.render();
    }
    DocumentCatalogComponent.closeViewerModal();
    await DocumentCatalogComponent.loadDocuments();
    if (State.currentUser?.role === "admin") {
      AdminPanelComponent.render();
    } else if (State.currentUser?.role === "super_admin") {
      SuperAdminPanelComponent.render();
      if (State.activeTab === "admin") AdminPanelComponent.render();
    }
    LogStreamComponent.appendLog({
      level: "INFO",
      agent_id: "agent_01_document_ingestion",
      message: `Deleted document '${fileName}' (${docId}) and its indexed artifacts.`,
    });
  } catch (err) {
    alert(err.message || "Failed to delete document");
  }
};
window.refreshTopologyGrid = () => AgentTopologyComponent.render();
window.inspectDocument = async (docId) => {
  NavigationComponent.switchTab("inspector");
  ManifestViewerComponent.inspectDocument(docId);
  try {
    const [enr, chks, elems, manifest, doc, job] = await Promise.all([
      ApiClient.getEnrichedDocument(docId, State.activeTenant),
      ApiClient.getChunkManifest(docId, State.activeTenant),
      ApiClient.getDocumentElements(docId),
      ApiClient.getDocumentManifest(docId),
      ApiClient.getDocument(docId),
      ApiClient.getJobByDocumentId(docId)
    ]);
    if (enr) State.latestEnrichedData = enr;
    if (chks) State.latestChunksData = chks;
    if (elems) State.latestElementsData = elems;
    if (manifest) State.latestManifestData = manifest;
    if (job) {
      State.latestJobData = job;
      State.jobTelemetry = job;
    } else if (doc) {
      State.latestJobData = {
        document_id: docId,
        document_info: doc,
        status: doc.status || "completed",
        progress_percentage: 100,
        step_telemetry: doc.custom_metadata?.step_telemetry || {}
      };
    }
    OrchestrationComponent.render();
  } catch (err) {
    console.warn("inspectDocument sync error:", err);
  }
};
window.sendChatMessage = () => ChatAssistantComponent.sendMessage();
window.clearLogsTerminal = () => {
  State.clearLogs();
  LogStreamComponent.render();
};

window.filterLogs = (filter) => {
  State.logFilter = filter;
  document.querySelectorAll("#btnFilterAll, #btnFilterPassed, #btnFilterError").forEach(btn => {
    btn.className = "px-2 py-0.5 rounded font-mono text-slate-400 hover:text-slate-200";
  });
  const activeBtn = document.getElementById(`btnFilter${filter.charAt(0).toUpperCase() + filter.slice(1)}`);
  if (activeBtn) activeBtn.className = "px-2 py-0.5 rounded font-mono font-bold bg-teal-500/20 text-teal-300 border border-teal-500/30";
  LogStreamComponent.applyFilter(filter);
};

// File Selection & Drag-and-Drop Handlers
window.handleDragOver = (e) => {
  e.preventDefault();
  const area = document.getElementById("dropZoneArea");
  if (area) area.classList.add("dropzone-active");
};

window.handleDragLeave = (e) => {
  e.preventDefault();
  const area = document.getElementById("dropZoneArea");
  if (area) area.classList.remove("dropzone-active");
};

window.handleFileDrop = (e) => {
  e.preventDefault();
  const area = document.getElementById("dropZoneArea");
  if (area) area.classList.remove("dropzone-active");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    setStagedFile(e.dataTransfer.files[0]);
  }
};

window.handleFileInputChange = (e) => {
  if (e.target.files && e.target.files[0]) {
    setStagedFile(e.target.files[0]);
  }
};

window.clearSelectedFile = (e) => {
  if (e) e.stopPropagation();
  State.selectedFile = null;
  const card = document.getElementById("selectedFileCard");
  const input = document.getElementById("hiddenFileInput");
  const btn = document.getElementById("btnInitiateIngestion");
  if (card) card.classList.add("hidden");
  if (input) input.value = "";
  if (btn) {
    btn.disabled = true;
    btn.className = "w-full py-2.5 px-4 rounded-xl text-xs font-bold transition flex items-center justify-center space-x-2 bg-slate-800 text-slate-500 cursor-not-allowed";
  }
};

function setStagedFile(file) {
  State.selectedFile = file;
  const errBanner = document.getElementById("uploadRuleErrorBanner");
  if (errBanner) {
    errBanner.classList.add("hidden");
    errBanner.innerHTML = "";
  }
  const card = document.getElementById("selectedFileCard");
  const nameEl = document.getElementById("selectedFileName");
  const sizeEl = document.getElementById("selectedFileSize");
  const btn = document.getElementById("btnInitiateIngestion");

  if (card && nameEl && sizeEl) {
    nameEl.innerText = file.name;
    sizeEl.innerText = `${(file.size / 1024).toFixed(1)} KB`;
    card.classList.remove("hidden");
  }

  if (btn) {
    btn.disabled = false;
    btn.className = "w-full py-2.5 px-4 rounded-xl text-xs font-bold transition flex items-center justify-center space-x-2 bg-teal-600 hover:bg-teal-500 text-white shadow-lg shadow-teal-500/25 cursor-pointer";
  }

  LogStreamComponent.appendLog({
    level: "INFO",
    message: `Staged file '${file.name}' (${file.size} bytes). Ready to trigger Agent 01 Ingestion.`,
  });
}

// Upload & Real-time Polling Trigger
window.triggerDocumentUpload = async () => {
  if (!State.selectedFile) return;

  // Clear previous execution data & log stream
  State.latestJobData = null;
  State.jobTelemetry = null;
  State.latestEnrichedData = null;
  State.latestChunksData = null;
  State.latestIndexData = null;
  State.latestElementsData = null;
  State.latestManifestData = null;
  State.clearLogs();
  LogStreamComponent.render();

  // Reset stepper to initial 0% state
  OrchestrationComponent.resetStepper();
  OrchestrationComponent.render();

  const btn = document.getElementById("btnInitiateIngestion");
  const btnText = document.getElementById("btnUploadText");
  if (btn) btn.disabled = true;
  if (btnText) btnText.innerText = "Dispatching to Agent 01...";

  State.isProcessing = true;
  State.startTime = Date.now();
  startDurationTimer();

  LogStreamComponent.appendLog({
    level: "INFO",
    message: `HTTP POST /api/v1/upload for '${State.selectedFile.name}' under tenant '${State.activeTenant}'.`,
  });

  try {
    const resp = await ApiClient.uploadFile(State.selectedFile, State.activeTenant);
    State.currentJobId = resp.job_id || resp.id;

    LogStreamComponent.appendLog({
      level: "PASSED",
      message: `Document registered (doc_id=${resp.document_id || resp.id}, status=${resp.status}). Background job enqueued.`,
    });

    // Start Telemetry Polling Loop
    startJobPolling(State.currentJobId);

  } catch (err) {
    State.isProcessing = false;
    stopDurationTimer();
    OrchestrationComponent.updateProgress(0, "Rule Check Rejected", false, true);
    LogStreamComponent.appendLog({
      level: "ERROR",
      agent_id: "agent_01_document_ingestion",
      message: `Upload rejected by validation rule: ${err.message}`,
    });
    const errBanner = document.getElementById("uploadRuleErrorBanner");
    if (errBanner) {
      errBanner.classList.remove("hidden");
      errBanner.innerHTML = `<strong>Upload Blocked:</strong> ${String(err.message).replace(/</g, "&lt;")}`;
    }
    if (btn) btn.disabled = false;
    if (btnText) btnText.innerText = "Initiate Agent 01 Ingestion Pipeline";
  }
};

// Simulation scenario runners
window.runScenario = async (type) => {
  let fileContent = "";
  let fileName = "";
  let mimeType = "";

  if (type === "annual_report") {
    fileContent = "<html><body><h1>Annual Report 2026</h1><p>Revenue grew 45% YoY with positive operating margin.</p></body></html>";
    fileName = "Annual_Report_2026.html";
    mimeType = "text/html";
  } else if (type === "gst_invoice") {
    fileContent = "ABC TECHNOLOGIES PVT LTD INVOICE\nInvoice Number: INV-2026-105 Date: 12 November 2026\nABC TECHNOLOGIES PVT LTD Hyderabad, Telangana\nBill To: XYZ Solutions Pvt Ltd\nItem: Software Development Quantity: 2 Price: 50000 GST: 18% Total: 118000\nPage 1 of 2\nABC TECHNOLOGIES PVT LTD";
    fileName = "Tax_Invoice_INV2026_105.txt";
    mimeType = "text/plain";
  } else if (type === "csv_dataset") {
    fileContent = "Quarter,Revenue_M,Operating_Margin\nQ1_2026,145.2,28.5%\nQ2_2026,168.9,31.2%\nQ3_2026,192.4,33.0%";
    fileName = "Quarterly_Results_2026.csv";
    mimeType = "text/csv";
  } else if (type === "invalid_ext") {
    fileContent = "Binary executable shell script content";
    fileName = "malicious_payload.exe";
    mimeType = "application/x-msdownload";
  } else if (type === "corrupt_stream") {
    fileContent = "%PDF-1.4\ncorrupted bytes truncated";
    fileName = "corrupt_document.pdf";
    mimeType = "application/pdf";
  }

  const blob = new Blob([fileContent], { type: mimeType });
  const file = new File([blob], fileName, { type: mimeType });
  setStagedFile(file);
  await window.triggerDocumentUpload();
};

function startDurationTimer() {
  const timerPill = document.getElementById("liveTimerPill");
  const durationText = document.getElementById("pipelineDuration");
  if (timerPill) timerPill.classList.remove("hidden");

  clearInterval(State.timerInterval);
  State.timerInterval = setInterval(() => {
    if (State.startTime && durationText) {
      const elapsed = Date.now() - State.startTime;
      durationText.innerText = `${elapsed}ms`;
    }
  }, 100);
}

function stopDurationTimer() {
  clearInterval(State.timerInterval);
}

function startJobPolling(jobId) {
  clearInterval(State.pollingInterval);

  let currentStageIdx = 1;
  const agent = getAgentById(State.activeAgentId);

  State.pollingInterval = setInterval(async () => {
    try {
      const job = jobId ? await ApiClient.getJobTelemetry(jobId) : await ApiClient.getLatestJob(State.activeTenant);

      if (!job) return;

      const progress = job.progress_percentage || job.progress || 0;
      const stepName = job.current_step || job.stage || "Processing";
      const isComplete = job.status === "completed" || job.status === "COMPLETED";
      const isFailed = job.status === "failed" || job.status === "FAILED";

      State.jobTelemetry = job;
      State.latestJobData = job;

      // Only fetch enriched document once enrichment has actually executed
      const hasEnrichmentFinished = isComplete || Boolean(job.step_telemetry && job.step_telemetry.agent_02_enrichment);
      if (hasEnrichmentFinished && job.document_id && (!State.latestEnrichedData || State.latestEnrichedData.document_id !== job.document_id)) {
        ApiClient.getEnrichedDocument(job.document_id, State.activeTenant)
          .then(enr => {
            if (enr) {
              State.latestEnrichedData = enr;
              OrchestrationComponent.renderStepDetails();
            }
          })
          .catch(() => { });
      }

      // Sync stage states
      if (agent && agent.stages) {
        agent.stages.forEach(stg => {
          if (progress >= stg.weight) {
            OrchestrationComponent.setStageState(stg.id, "completed");
          } else if (progress > (stg.weight - 15)) {
            OrchestrationComponent.setStageState(stg.id, "active");
          } else {
            OrchestrationComponent.setStageState(stg.id, "pending");
          }
        });
      }

      OrchestrationComponent.updateProgress(progress, stepName, isComplete, isFailed);

      // Stream backend execution logs across all Document Pipeline Agents (A1 -> A4)
      if (job.execution_logs && job.execution_logs.length > State.streamedBackendLogCount) {
        const newLogs = job.execution_logs.slice(State.streamedBackendLogCount);
        newLogs.forEach(entry => LogStreamComponent.appendLog(entry));
        State.streamedBackendLogCount = job.execution_logs.length;
        if (State.stepDetailViewMode === "logs") {
          OrchestrationComponent.renderStepDetails();
        }
      }

      if (isComplete || isFailed) {
        clearInterval(State.pollingInterval);
        stopDurationTimer();
        State.isProcessing = false;

        const btn = document.getElementById("btnInitiateIngestion");
        const btnText = document.getElementById("btnUploadText");
        if (btn) btn.disabled = false;
        if (btnText) btnText.innerText = "Initiate Agent 01 Ingestion Pipeline";

        if (isComplete) {
          LogStreamComponent.appendLog({
            level: "SUCCESS",
            agent_id: "agent_04_indexing_embedding",
            message: `All Document Pipeline Agents (A1 Ingestion -> A2 Clean & Enrich -> A3 Chunking -> A4 Vector Index) finished.`,
          });

          DocumentCatalogComponent.loadDocuments();

          // Fetch full canonical elements, enriched, chunk, and index manifests for Orchestration view
          if (job.document_id) {
            Promise.all([
              ApiClient.getEnrichedDocument(job.document_id, State.activeTenant),
              ApiClient.getChunkManifest(job.document_id, State.activeTenant),
              ApiClient.getIndexManifest(job.document_id, State.activeTenant),
              ApiClient.getDocumentElements(job.document_id),
              ApiClient.getDocumentManifest(job.document_id)
            ]).then(([enr, chks, idx, elems, manifest]) => {
              if (enr) State.latestEnrichedData = enr;
              if (chks) State.latestChunksData = chks;
              if (idx) State.latestIndexData = idx;
              if (elems) State.latestElementsData = elems;
              if (manifest) State.latestManifestData = manifest;
              OrchestrationComponent.render();
            }).catch(() => { });
          }
        }
      }

    } catch (e) {
      console.warn("Polling error:", e);
    }
  }, 1000);
}

// Application Startup Bootstrap
document.addEventListener("DOMContentLoaded", async () => {
  // 1. Initialize Header, Role Tabs & Navigation Gate
  NavigationComponent.init();

  const token = localStorage.getItem("auth_token");
  const user = State.currentUser;

  if (token && user) {
    const role = (user.role || "user").toLowerCase();

    // 2. Render Core Role-Scoped Components
    if (role === "super_admin" || role === "admin" || role === "editor") {
      OrchestrationComponent.render();
      DropzoneComponent.render();
      LogStreamComponent.render();
      DocumentCatalogComponent.loadDocuments();
      if (role === "super_admin") {
        AgentTopologyComponent.render();
        SuperAdminPanelComponent.render();
      } else {
        AdminPanelComponent.render();
      }

      // Connect to active or latest job telemetry & stream all A1-A4 logs
      try {
        const latest = await ApiClient.getLatestJob(State.activeTenant);
        if (latest && latest.job_id) {
          State.latestJobData = latest;
          State.jobTelemetry = latest;
          if (Array.isArray(latest.execution_logs) && latest.execution_logs.length > 0) {
            latest.execution_logs.forEach(entry => LogStreamComponent.appendLog(entry));
            State.streamedBackendLogCount = latest.execution_logs.length;
          }
          OrchestrationComponent.render();
          if (
            latest.status === "running" ||
            latest.status === "queued" ||
            latest.status === "in_progress" ||
            latest.status === "transforming" ||
            latest.status === "extracting"
          ) {
            startJobPolling(latest.job_id);
          }
        }
      } catch (err) {
        // Silent fail on fresh database
      }
    }

    // All authenticated roles have access to scoped Chatbot & History
    ChatAssistantComponent.render();
  }

  if (window.lucide) {
    window.lucide.createIcons();
  }
});

