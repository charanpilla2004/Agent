# Multi-Agent RAG System

A production-grade, distributed, multi-agent Retrieval-Augmented Generation (RAG) platform.

```
multi_agent_rag/
├── services/
│   ├── agent_01_document_ingestion/     # High-throughput ingestion, OCR, layout & manifest generation
│   ├── agent_02_chunking_enrichment/    # Semantic chunking, contextual enrichment & metadata tagging
│   ├── agent_03_embedding_indexing/     # Dense & sparse vector embeddings, hybrid indexing
│   ├── agent_04_query_routing/          # Intent classification, decomposition & multi-hop routing
│   ├── agent_05_retrieval_reranking/    # Cross-encoder re-ranking, reciprocal rank fusion
│   └── agent_06_synthesis_evaluation/   # Grounded response synthesis, hallucination evaluation
├── shared/                              # Shared schemas, domain events, and core utilities
└── infrastructure/                      # Docker Compose, Kubernetes, and service configurations
```

---

## Agent 01: Document Ingestion Service

The Document Ingestion Service is a modular Python microservice engineered for enterprise-grade parsing, multi-modal extraction (Docling, PaddleOCR), document analysis, layout preservation, and manifest creation for downstream agents.

### Key Capabilities
- **Multi-Engine Ingestion**: Powered by IBM Docling with dynamic fallback to specialized extractors (PDF, DOCX, PPTX, XLSX, HTML, Images).
- **Intelligent Page Classification**: Distinguishes digital vs. scanned vs. mixed pages to minimize OCR compute and maximize extraction fidelity.
- **Deep Multimodal Processing**: OCR, table structure reconstruction, chart/diagram classification, and mathematical formula LaTeX extraction.
- **Robust Pipeline Router**: Dispatches files to optimized pipelines based on MIME type, structure, and classification.
- **Downstream Agent Contract**: Generates normalized, validated `manifest.json` compliant with Agent 2 (Chunking & Enrichment).
- **Enterprise Storage & Resilience**: PostgreSQL metadata catalog, MinIO/S3 object storage, RabbitMQ + Celery asynchronous distributed worker queues.

