# Frontend Presentation & Multi-Agent Orchestration Layer

A modular, component-based frontend architecture designed for enterprise Multi-Agent RAG systems. It provides individual "one-by-one" agent lifecycle steppers and unified end-to-end multi-agent orchestration.

---

## 📁 Directory Structure

```text
frontend/
├── index.html                   # Main application layout shell (loads modular styles & scripts)
├── login.html                   # Multi-tenant authentication, login & registration portal
│
├── css/                         # Dedicated Style Layer
│   ├── styles.css               # Global theme, font imports, scrollbars, glowing animations
│   └── components.css           # Stepper node animations, dropzone border effects, badges
│
├── js/                          # Modular Application Scripting (ES6 Modules)
│   ├── config.js                # AGENTS_REGISTRY: Central configuration for Agent 01, 02, 03...
│   ├── api.js                   # Unified REST API client (upload, telemetry, catalog, chat)
│   ├── state.js                 # Global reactive state store (active tab, active agent, timers)
│   ├── app.js                   # Main application bootstrap and global event bindings
│   └── components/              # Modular Section & Component Controllers
│       ├── navigation.js        # Tab switcher, tenant selector & user profile pill
│       ├── orchestration.js     # Multi-Agent Orchestrator: renders steppers for Agent 01, 02, 03...
│       ├── dropzone.js          # File upload & drag/drop handling
│       ├── log_stream.js        # Real-time event log terminal with auto-scroll & level filters
│       ├── document_catalog.js  # Ingested documents list & versioning
│       ├── manifest_viewer.js   # JSON schema inspector & canonical document tree
│       ├── agent_topology.js    # Multi-agent grid with status, engines, and handoffs
│       └── chat_assistant.js    # Multi-agent conversational chat widget
│
└── sections/                    # Clean View Partials & Templates
    ├── header.html              # Top global navigation & agent pipeline overview
    ├── orchestration_view.html  # Ingestion & Multi-Agent Orchestration Stepper
    ├── documents_view.html      # Document Catalog Table
    ├── inspector_view.html      # Canonical DocumentManifest Schema Inspector
    ├── topology_view.html       # Full Multi-Agent Ecosystem Topology Grid
    └── chat_view.html           # Multi-Agent Conversational Assistant Panel
```

---

## 🤖 Adding New Agents (Agent 02, Agent 03, etc.)

When you add a new agent (e.g., `agent_02_chunking_enrichment`, `agent_03_indexing_embedding`), its internal orchestration stepper appears automatically in the UI without modifying core HTML.

### How to Register a New Agent:
Add the agent definition to `frontend/js/config.js`:

```javascript
{
  id: "agent_02_chunking_enrichment",
  key: "A2",
  name: "Agent 02: Chunking & Enrichment",
  shortName: "Chunking",
  role: "Semantic Paragraph Boundary Chunking & Contextual Enrichment",
  status: "connected",
  badge: "DOWNSTREAM CONSUMER",
  icon: "scissors",
  color: "indigo",
  inputContract: "DocumentManifest (v1.0.0)",
  outputContract: "EnrichedChunks (v1.0.0)",
  stages: [
    { id: 1, name: "Manifest Intake", desc: "Validate Ingestion Contract", icon: "inbox", weight: 14 },
    { id: 2, name: "Boundaries", desc: "Semantic Paragraph Boundaries", icon: "scissors", weight: 28 },
    { id: 3, name: "Context Injection", desc: "Parent Headings & Breadcrumbs", icon: "tag", weight: 42 },
    { id: 4, name: "Token Sizing", desc: "Sliding Window & Budget", icon: "maximize-2", weight: 57 },
    { id: 5, name: "QA Synthesis", desc: "Hypothetical Questions (HyDE)", icon: "help-circle", weight: 71 },
    { id: 6, name: "Quality Audit", desc: "Entropy & Deduplication", icon: "check-circle", weight: 85 },
    { id: 7, name: "Handoff", desc: "Emit to Agent 03", icon: "send", weight: 100 }
  ]
}
```

The UI will automatically:
1. Add an **Agent Selector Tab** in the Orchestrator for that agent.
2. Render its **7-stage lifecycle stepper** when clicked ("one by one" inspection).
3. Connect it into the **Full Pipeline Chain** showing the handoff flow from the preceding agent!

---

## 🎯 Orchestration Viewing Modes
- **One-by-One Agent Stepper**: Focuses on any selected agent's internal lifecycle, stages, duration, and progress bar (Agent 01, Agent 02, Agent 03...).
- **Full Pipeline Chain**: Visualizes the end-to-end multi-agent execution pipeline (`A1: Ingestion` $\to$ `A2: Chunking` $\to$ `A3: Indexing` $\to$ `A4: Router` $\to$ `A5: Retrieval` $\to$ `A6: Synthesis`). Clicking any node in the chain immediately opens its internal stages!
