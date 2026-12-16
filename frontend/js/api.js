/**
 * Unified Backend REST API Client
 */

import { State } from "./state.js";

export const ApiClient = {
  getAuthHeaders() {
    const token = localStorage.getItem("auth_token");
    const headers = {};
    if (token) {
      headers["Authorization"] = `Bearer ${token}`;
    }
    if (State.currentUser?.role === "super_admin" && State.activeTenant) {
      headers["X-Tenant-ID"] = State.activeTenant;
    }
    return headers;
  },

  async uploadFile(file, tenantId = "default_tenant") {
    const formData = new FormData();
    formData.append("file", file);
    formData.append("tenant_id", tenantId);

    const headers = this.getAuthHeaders();
    if (State.currentUser?.role === "super_admin" && tenantId) {
      headers["X-Tenant-ID"] = tenantId;
    }

    const response = await fetch("/api/v1/upload", {
      method: "POST",
      headers: headers,
      body: formData,
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      const detailObj = typeof err.detail === "object" && err.detail !== null ? err.detail : null;
      const baseMsg =
        detailObj?.error_message ||
        detailObj?.message ||
        (typeof err.detail === "string" ? err.detail : null) ||
        err.message ||
        `Upload failed (${response.status})`;
      const fullMsg = detailObj?.remediation_advice ? `${baseMsg} ${detailObj.remediation_advice}` : baseMsg;
      throw new Error(fullMsg);
    }
    return await response.json();
  },

  async getLatestJob(tenantId = "default_tenant") {
    const resp = await fetch(`/api/v1/processing/latest?tenant_id=${encodeURIComponent(tenantId)}`, {
      headers: this.getAuthHeaders(),
    });
    if (!resp.ok) return null;
    return await resp.json();
  },

  async getJobTelemetry(jobId) {
    const resp = await fetch(`/api/v1/processing/jobs/${encodeURIComponent(jobId)}`, {
      headers: this.getAuthHeaders(),
    });
    if (!resp.ok) return null;
    return await resp.json();
  },

  async getJobByDocumentId(docId) {
    const resp = await fetch(`/api/v1/processing/document/${encodeURIComponent(docId)}`, {
      headers: this.getAuthHeaders(),
    });
    if (!resp.ok) return null;
    return await resp.json();
  },

  async listDocuments(tenantId = "default_tenant") {
    const resp = await fetch(`/api/v1/documents?tenant_id=${encodeURIComponent(tenantId)}`, {
      headers: this.getAuthHeaders(),
    });
    if (!resp.ok) return [];
    return await resp.json();
  },

  async getDocument(docId) {
    const resp = await fetch(`/api/v1/documents/${encodeURIComponent(docId)}`, {
      headers: this.getAuthHeaders(),
    });
    if (!resp.ok) return null;
    return await resp.json();
  },

  async getDocumentManifest(docId) {
    const resp = await fetch(`/api/v1/documents/${encodeURIComponent(docId)}/manifest`, {
      headers: this.getAuthHeaders(),
    });
    if (!resp.ok) return null;
    return await resp.json();
  },

  async getDocumentElements(docId) {
    const resp = await fetch(`/api/v1/documents/${encodeURIComponent(docId)}/elements`, {
      headers: this.getAuthHeaders(),
    });
    if (!resp.ok) return [];
    return await resp.json();
  },

  async fetchDocumentFileBlob(docId, download = false) {
    const resp = await fetch(
      `/api/v1/documents/${encodeURIComponent(docId)}/file${download ? "?download=true" : ""}`,
      { headers: this.getAuthHeaders() }
    );
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.detail || err.message || `Unable to open document (${resp.status})`);
    }
    const blob = await resp.blob();
    return {
      blob,
      contentType: resp.headers.get("content-type") || blob.type || "application/octet-stream",
    };
  },

  async deleteDocument(docId) {
    const resp = await fetch(`/api/v1/documents/${encodeURIComponent(docId)}`, {
      method: "DELETE",
      headers: this.getAuthHeaders(),
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.detail || err.message || `Delete failed (${resp.status})`);
    }
    return await resp.json();
  },

  async getEnrichedDocument(docId, tenantId = "default_tenant") {
    const resp = await fetch(`/api/v1/enrichment/document/${encodeURIComponent(docId)}?tenant_id=${encodeURIComponent(tenantId)}`, {
      headers: this.getAuthHeaders(),
    });
    if (!resp.ok) return null;
    return await resp.json();
  },

  async getChunkManifest(docId, tenantId = "default_tenant") {
    const resp = await fetch(`/api/v1/chunking/document/${encodeURIComponent(docId)}?tenant_id=${encodeURIComponent(tenantId)}`, {
      headers: this.getAuthHeaders(),
    });
    if (!resp.ok) return null;
    return await resp.json();
  },

  async getIndexManifest(docId, tenantId = "default_tenant") {
    const resp = await fetch(`/api/v1/indexing/document/${encodeURIComponent(docId)}?tenant_id=${encodeURIComponent(tenantId)}`, {
      headers: this.getAuthHeaders(),
    });
    if (!resp.ok) return null;
    return await resp.json();
  },

  async searchVectors(query, tenantId = "default_tenant", topK = 5) {
    const resp = await fetch(`/api/v1/indexing/search`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...this.getAuthHeaders(),
      },
      body: JSON.stringify({ query, tenant_id: tenantId, top_k: topK }),
    });
    if (!resp.ok) return null;
    return await resp.json();
  },

  async getTopology() {
    const resp = await fetch(`/api/v1/orchestration/topology`, {
      headers: this.getAuthHeaders(),
    });
    if (!resp.ok) return null;
    return await resp.json();
  },

  async createConversation(title = "Company Knowledge Chat", signal = null) {
    const resp = await fetch(`/api/v1/chat/conversations`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...this.getAuthHeaders(),
      },
      body: JSON.stringify({ title }),
      ...(signal ? { signal } : {}),
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.error?.message || err.detail || `Conversation init failed (${resp.status})`);
    }
    return await resp.json();
  },

  async validateChatMessage(conversationId, sessionId, message, signal = null) {
    const resp = await fetch(`/api/v1/chat/messages`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...this.getAuthHeaders(),
      },
      body: JSON.stringify({
        conversation_id: conversationId,
        session_id: sessionId,
        message,
      }),
      ...(signal ? { signal } : {}),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.error?.message || data.detail || `Validation error (${resp.status})`);
    }
    return data;
  },

  async sendChatMessage(message, conversationId = null, sessionId = null, signal = null) {
    const resp = await fetch(`/api/v1/chat`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...this.getAuthHeaders(),
      },
      body: JSON.stringify({
        message,
        conversation_id: conversationId,
        session_id: sessionId,
      }),
      ...(signal ? { signal } : {}),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.error?.message || data.detail || `Chat error (${resp.status})`);
    }
    return data;
  },

  async listConversations() {
    const resp = await fetch(`/api/v1/chat/conversations`, {
      headers: this.getAuthHeaders(),
    });
    if (!resp.ok) return [];
    const data = await resp.json();
    return data.conversations || [];
  },

  async getConversationMessages(conversationId) {
    const resp = await fetch(`/api/v1/chat/conversations/${encodeURIComponent(conversationId)}/messages`, {
      headers: this.getAuthHeaders(),
    });
    if (!resp.ok) return null;
    return await resp.json();
  },

  async deleteConversation(conversationId) {
    const resp = await fetch(`/api/v1/chat/conversations/${encodeURIComponent(conversationId)}`, {
      method: "DELETE",
      headers: this.getAuthHeaders(),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.error?.message || data.detail || `Delete conversation failed (${resp.status})`);
    }
    return data;
  },

  async getAdminWorkspace(tenantId = null) {
    const qs = tenantId ? `?tenant_id=${encodeURIComponent(tenantId)}` : "";
    const resp = await fetch(`/api/v1/admin/workspace${qs}`, {
      headers: this.getAuthHeaders(),
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.detail || `Admin API error (${resp.status})`);
    }
    return await resp.json();
  },

  async createCompanyUser(payload) {
    const resp = await fetch(`/api/v1/admin/users`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...this.getAuthHeaders() },
      body: JSON.stringify(payload),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.detail || `Failed creating user (${resp.status})`);
    return data;
  },

  async toggleCompanyUserStatus(userId, isActive) {
    const resp = await fetch(`/api/v1/admin/users/${encodeURIComponent(userId)}/status`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json", ...this.getAuthHeaders() },
      body: JSON.stringify({ is_active: isActive }),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.detail || `Failed updating user (${resp.status})`);
    return data;
  },

  async rotateInviteCode() {
    const resp = await fetch(`/api/v1/admin/workspace/rotate-invite`, {
      method: "POST",
      headers: this.getAuthHeaders(),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.detail || `Failed rotating invite code (${resp.status})`);
    return data;
  },

  async getSuperAdminOverview() {
    const resp = await fetch(`/api/v1/superadmin/overview`, {
      headers: this.getAuthHeaders(),
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.detail || `Super Admin API error (${resp.status})`);
    }
    return await resp.json();
  },

  async logout() {
    await fetch(`/api/v1/auth/logout`, {
      method: "POST",
      headers: this.getAuthHeaders(),
    }).catch(() => {});
  }
};

