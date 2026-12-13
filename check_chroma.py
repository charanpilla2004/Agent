#!/usr/bin/env python3
"""Read-only ChromaDB verification script for the Multi-Agent RAG pipeline.

Independently verifies that document ingestion, chunking, embedding generation,
and persistent vector storage in ChromaDB are populated and queryable using
the project's existing Agent 04 configuration.

Usage:
    python3 check_chroma.py
    python3 check_chroma.py --query "leave policy" --tenant abc --top-k 5
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import chromadb
from chromadb.config import Settings as ChromaClientSettings
import numpy as np

# Ensure project root is on sys.path regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.agent_04_indexing_embedding.app.config import settings
from agents.agent_04_indexing_embedding.app.core.dense_embedder import DenseEmbedder


_REDACT_PATTERNS = (
    re.compile(r"(AIza[0-9A-Za-z\-_]{20,})"),
    re.compile(r"(sk-[0-9A-Za-z]{16,})"),
    re.compile(r"(Bearer\s+[A-Za-z0-9\-._~+/]+=*)", re.IGNORECASE),
)

_CORE_METADATA_FIELDS = ("document_id", "chunk_id", "tenant_id")


@dataclass
class VerificationReport:
    """Aggregated read-only health metrics across inspected ChromaDB collections."""

    connection_status: str = "FAILED"
    connection_detail: str = ""
    collections_discovered: List[str] = field(default_factory=list)
    total_stored_records: int = 0
    unique_document_ids: set[str] = field(default_factory=set)
    unique_chunk_ids: set[str] = field(default_factory=set)
    valid_embeddings: int = 0
    invalid_embeddings: int = 0
    observed_dimensions: set[int] = field(default_factory=set)
    empty_text_count: int = 0
    missing_core_metadata_count: int = 0
    missing_filename_metadata_count: int = 0
    duplicate_record_ids: List[str] = field(default_factory=list)
    duplicate_chunk_ids: List[str] = field(default_factory=list)
    embedding_count_mismatch_collections: List[str] = field(default_factory=list)
    tenant_counts: Counter[str] = field(default_factory=Counter)
    records_missing_tenant: int = 0
    semantic_search_status: str = "NOT_RUN"
    semantic_search_detail: str = ""
    tenant_filter_status: str = "NOT_RUN"
    tenant_filter_detail: str = ""
    warnings: List[str] = field(default_factory=list)
    failures: List[str] = field(default_factory=list)


def _safe_preview(text: Optional[str], max_chars: int = 300) -> str:
    """Returns a redacted, bounded preview of stored chunk text (<= 300 chars)."""
    if not text:
        return ""
    cleaned = " ".join(str(text).splitlines()).strip()
    for pat in _REDACT_PATTERNS:
        cleaned = pat.sub("[REDACTED]", cleaned)
    if len(cleaned) > max_chars:
        return cleaned[:max_chars] + "..."
    return cleaned


def _restore_chroma_metadata(raw_meta: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Deserializes ChromaDB scalar metadata including __json_* nested fields."""
    restored: Dict[str, Any] = {}
    for key, val in (raw_meta or {}).items():
        if isinstance(key, str) and key.startswith("__json_"):
            orig_key = key[len("__json_"):]
            if isinstance(val, str):
                try:
                    restored[orig_key] = json.loads(val)
                except Exception:
                    restored[orig_key] = val
            else:
                restored[orig_key] = val
        else:
            restored[key] = val
    return restored


def _load_sqlite_filenames_readonly(sqlite_path: Path) -> Dict[str, str]:
    """Reads document_id -> file_name from existing SQLite DB strictly in read-only mode."""
    if not sqlite_path.exists():
        return {}
    mapping: Dict[str, str] = {}
    uri = f"file:{sqlite_path.resolve()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        try:
            cur = conn.execute("SELECT id, file_name FROM documents")
            for doc_id, file_name in cur.fetchall():
                if doc_id and file_name:
                    mapping[str(doc_id)] = str(file_name)
        finally:
            conn.close()
    except sqlite3.Error:
        return {}
    return mapping


def _extract_filename(meta: Dict[str, Any], sqlite_filenames: Dict[str, str]) -> Tuple[str, str]:
    """Extracts filename from Chroma metadata or falls back to read-only SQLite lookup."""
    custom_meta = meta.get("custom_metadata") if isinstance(meta.get("custom_metadata"), dict) else {}
    for candidate in (
        meta.get("original_filename"),
        meta.get("filename"),
        meta.get("file_name"),
        meta.get("document_title"),
        custom_meta.get("original_filename"),
        custom_meta.get("filename"),
        custom_meta.get("file_name"),
        custom_meta.get("document_title"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip(), "chroma_metadata"

    doc_id = str(meta.get("document_id") or "")
    if doc_id and doc_id in sqlite_filenames:
        return sqlite_filenames[doc_id], "sqlite_documents_table"

    return "<missing in Chroma metadata>", "missing"


def _extract_chunk_index(meta: Dict[str, Any]) -> str:
    """Extracts explicit chunk_index if present, or reports absence clearly."""
    custom_meta = meta.get("custom_metadata") if isinstance(meta.get("custom_metadata"), dict) else {}
    for candidate in (meta.get("chunk_index"), custom_meta.get("chunk_index")):
        if candidate is not None and str(candidate).strip() != "":
            return str(candidate)
    return "N/A (not stored in metadata)"


def _extract_source(meta: Dict[str, Any]) -> str:
    """Extracts source/source_type from metadata."""
    custom_meta = meta.get("custom_metadata") if isinstance(meta.get("custom_metadata"), dict) else {}
    for candidate in (
        meta.get("source"),
        meta.get("source_type"),
        custom_meta.get("source"),
        custom_meta.get("source_type"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return "<missing>"


def _summarize_other_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Returns compact, secret-safe summary of additional metadata fields."""
    primary_keys = {
        "document_id",
        "chunk_id",
        "original_filename",
        "filename",
        "file_name",
        "document_title",
        "chunk_index",
        "tenant_id",
        "source",
        "source_type",
        "text",
        "embedding_text",
    }
    extra: Dict[str, Any] = {}
    for key, val in sorted(meta.items()):
        if key in primary_keys:
            continue
        if key == "bm25_tokens" and isinstance(val, dict):
            extra["bm25_unique_terms"] = len(val)
        elif key == "custom_metadata" and isinstance(val, dict):
            compact_custom = {
                ck: cv for ck, cv in val.items() if ck not in ("entities_present", "custom")
            }
            if "entities_present" in val and isinstance(val["entities_present"], list):
                compact_custom["entities_present_count"] = len(val["entities_present"])
            extra["custom_metadata"] = compact_custom
        else:
            extra[key] = val
    return extra


def _validate_embedding(
    emb: Any,
    expected_dim: Optional[int],
) -> Tuple[bool, int, List[float], Optional[str]]:
    """Validates existence, finiteness, zero-vector check, and dimension match."""
    if emb is None:
        return False, 0, [], "missing embedding"

    try:
        arr = np.asarray(emb, dtype=np.float64)
    except Exception as exc:
        return False, 0, [], f"unreadable embedding ({exc})"

    if arr.ndim != 1 or arr.size == 0:
        return False, int(arr.size), [], "empty or invalid rank embedding"

    dim = int(arr.shape[0])
    preview = [round(float(x), 6) for x in arr[:10]]

    if np.isnan(arr).any():
        return False, dim, preview, "contains NaN values"
    if np.isinf(arr).any():
        return False, dim, preview, "contains infinite values"

    norm = float(np.linalg.norm(arr))
    if math.isclose(norm, 0.0, abs_tol=1e-12):
        return False, dim, preview, "zero vector detected"

    if expected_dim is not None and dim != expected_dim:
        return False, dim, preview, f"dimension mismatch (got {dim}, expected {expected_dim})"

    return True, dim, preview, None


def _connect_existing_chromadb() -> Tuple[Optional[Any], str]:
    """Step 1: Connect strictly to the existing ChromaDB store without creating new DBs."""
    client_settings = ChromaClientSettings(anonymized_telemetry=False)

    if settings.chroma_host:
        port = settings.chroma_port or 8000
        target = f"http://{settings.chroma_host}:{port}"
        try:
            client = chromadb.HttpClient(
                host=settings.chroma_host,
                port=port,
                settings=client_settings,
            )
            client.heartbeat()
            return client, f"HttpClient ({target})"
        except Exception as exc:
            return None, f"HttpClient failed for {target}: {exc}"

    chroma_path = Path(settings.chroma_storage_path)
    resolved = chroma_path.resolve()
    # Guardrail: never create a brand-new ChromaDB directory or sqlite file
    if not resolved.exists() or not (resolved / "chroma.sqlite3").exists():
        return (
            None,
            f"Existing ChromaDB store not found at '{resolved}' (no new DB created).",
        )

    try:
        client = chromadb.PersistentClient(path=str(resolved), settings=client_settings)
        client.list_collections()
        return client, f"PersistentClient ({resolved})"
    except Exception as exc:
        return None, f"PersistentClient failed for '{resolved}': {exc}"


def _extract_distance_metric(col: Any) -> str:
    """Extracts distance metric from ChromaDB collection metadata/configuration."""
    meta = getattr(col, "metadata", None) or {}
    if isinstance(meta, dict) and meta.get("hnsw:space"):
        return str(meta["hnsw:space"])
    cfg = getattr(col, "configuration_json", None) or {}
    if isinstance(cfg, dict):
        hnsw = cfg.get("hnsw") or {}
        if isinstance(hnsw, dict) and hnsw.get("space"):
            return str(hnsw["space"])
    return "unknown"


def _inspect_collection(
    col: Any,
    sqlite_filenames: Dict[str, str],
    batch_size: int,
    preview_limit: int,
    report: VerificationReport,
) -> Dict[str, Any]:
    """Steps 2-5: Inspect collection config, paginated records, embeddings, and invariants."""
    col_name = col.name
    col_meta = getattr(col, "metadata", None) or {}
    col_cfg = getattr(col, "configuration_json", None)
    distance_metric = _extract_distance_metric(col)
    total_count = int(col.count())

    configured_dim = settings.embedding_dimension
    if isinstance(col_meta, dict) and col_meta.get("dimension") is not None:
        try:
            configured_dim = int(col_meta["dimension"])
        except (TypeError, ValueError):
            pass

    print(f"\n--- Collection: {col_name} ---")
    print(f"  Record count       : {total_count}")
    print(f"  Distance metric    : {distance_metric}")
    print(f"  Collection metadata: {json.dumps(col_meta, default=str)}")
    if col_cfg:
        print(f"  Collection config  : {json.dumps(col_cfg, default=str)}")

    if col_name == settings.collection_name and configured_dim != settings.embedding_dimension:
        report.warnings.append(
            f"Collection '{col_name}' dimension ({configured_dim}) differs from settings.embedding_dimension ({settings.embedding_dimension})."
        )

    if total_count == 0:
        report.warnings.append(f"Collection '{col_name}' exists but contains 0 records.")
        return {"collection": col, "total_count": 0, "distance_metric": distance_metric}

    seen_record_ids: set[str] = set()
    seen_chunk_ids: set[str] = set()
    embeddings_present_in_col = 0
    displayed = 0
    offset = 0

    # Step 3, 4, 5: Paginated batch retrieval across entire collection
    while offset < total_count:
        batch = col.get(
            limit=batch_size,
            offset=offset,
            include=["embeddings", "metadatas", "documents"],
        )
        ids = batch.get("ids") or []
        if not ids:
            break

        metadatas = batch.get("metadatas") or []
        documents = batch.get("documents") or []
        embeddings = batch.get("embeddings")

        for idx, rec_id in enumerate(ids):
            report.total_stored_records += 1
            rec_id_str = str(rec_id)
            if rec_id_str in seen_record_ids:
                report.duplicate_record_ids.append(rec_id_str)
            seen_record_ids.add(rec_id_str)

            raw_meta = metadatas[idx] if idx < len(metadatas) else None
            meta = _restore_chroma_metadata(raw_meta)
            doc_text = documents[idx] if idx < len(documents) else None
            stored_text = (
                doc_text
                if isinstance(doc_text, str) and doc_text.strip()
                else str(meta.get("text") or "")
            )

            if not raw_meta or not isinstance(raw_meta, dict):
                report.missing_core_metadata_count += 1
            else:
                missing_core = [f for f in _CORE_METADATA_FIELDS if not str(meta.get(f) or "").strip()]
                if missing_core:
                    report.missing_core_metadata_count += 1

            doc_id = str(meta.get("document_id") or "").strip()
            chunk_id = str(meta.get("chunk_id") or "").strip()
            tenant_id = str(meta.get("tenant_id") or "").strip()
            filename, filename_src = _extract_filename(meta, sqlite_filenames)
            chunk_index = _extract_chunk_index(meta)
            source = _extract_source(meta)

            if doc_id:
                report.unique_document_ids.add(doc_id)
            if chunk_id:
                if chunk_id in seen_chunk_ids:
                    report.duplicate_chunk_ids.append(chunk_id)
                seen_chunk_ids.add(chunk_id)
                report.unique_chunk_ids.add(chunk_id)

            if filename_src != "chroma_metadata":
                report.missing_filename_metadata_count += 1

            if tenant_id:
                report.tenant_counts[tenant_id] += 1
            else:
                report.records_missing_tenant += 1

            if not stored_text.strip():
                report.empty_text_count += 1

            # Step 4: Validate embedding vector
            emb_val = None
            if embeddings is not None and idx < len(embeddings):
                emb_val = embeddings[idx]
            if emb_val is not None and len(emb_val) > 0:
                embeddings_present_in_col += 1

            is_valid_emb, emb_dim, emb_preview, emb_err = _validate_embedding(
                emb_val, expected_dim=settings.embedding_dimension
            )
            if emb_dim > 0:
                report.observed_dimensions.add(emb_dim)

            if is_valid_emb:
                report.valid_embeddings += 1
            else:
                report.invalid_embeddings += 1
                report.failures.append(
                    f"Collection '{col_name}' record '{rec_id_str}' invalid embedding: {emb_err}"
                )

            if displayed < preview_limit:
                displayed += 1
                print(f"\n  [Record #{displayed}]")
                print(f"    Record ID         : {rec_id_str}")
                print(f"    Document ID       : {doc_id or '<missing>'}")
                print(f"    Chunk ID          : {chunk_id or '<missing>'}")
                print(f"    Original Filename : {filename} ({filename_src})")
                print(f"    Chunk Index       : {chunk_index}")
                print(f"    Tenant ID         : {tenant_id or '<missing>'}")
                print(f"    Source            : {source}")
                print(f"    Chunk Text (<=300): {_safe_preview(stored_text, 300)!r}")
                print(f"    Other Metadata    : {json.dumps(_summarize_other_metadata(meta), default=str)}")
                print(
                    f"    Embedding         : valid={is_valid_emb}, dim={emb_dim} "
                    f"(configured={settings.embedding_dimension})"
                )
                print(f"    First 10 Values   : {emb_preview}")
                if emb_err:
                    print(f"    Embedding Error   : {emb_err}")

        offset += len(ids)

    if embeddings_present_in_col != total_count:
        report.embedding_count_mismatch_collections.append(
            f"{col_name} ({embeddings_present_in_col}/{total_count})"
        )
        report.failures.append(
            f"Embedding count ({embeddings_present_in_col}) != record count ({total_count}) in '{col_name}'."
        )

    return {
        "collection": col,
        "total_count": total_count,
        "distance_metric": distance_metric,
    }


def _choose_default_query(col: Any) -> str:
    """Derives a neutral query from the first stored chunk if user did not pass --query."""
    try:
        sample = col.get(limit=1, include=["documents", "metadatas"])
        docs = sample.get("documents") or []
        metas = sample.get("metadatas") or []
        sample_text = ""
        if docs and isinstance(docs[0], str):
            sample_text = docs[0]
        elif metas and isinstance(metas[0], dict):
            sample_text = str(metas[0].get("text") or "")
        tokens = re.findall(r"[A-Za-z]{4,}", sample_text)
        if tokens:
            # Pick a few informative tokens without leaking long text
            seen: List[str] = []
            for tok in tokens:
                low = tok.lower()
                if low not in seen:
                    seen.append(low)
                if len(seen) >= 4:
                    break
            return " ".join(seen)
    except Exception:
        pass
    return "document policy summary"


def _run_semantic_search_and_tenant_checks(
    target_col_info: Dict[str, Any],
    embedder: DenseEmbedder,
    query_text: Optional[str],
    requested_tenant: Optional[str],
    top_k: int,
    report: VerificationReport,
) -> None:
    """Steps 6 & 7: Run semantic query and tenant-filtered retrieval verification."""
    col = target_col_info["collection"]
    total_count = target_col_info["total_count"]
    distance_metric = target_col_info["distance_metric"]

    if total_count == 0:
        report.semantic_search_status = "FAILED"
        report.semantic_search_detail = "No records available to query."
        report.tenant_filter_status = "FAILED"
        report.tenant_filter_detail = "No records available for tenant filtering."
        return

    resolved_query = query_text or _choose_default_query(col)
    print("\n" + "=" * 72)
    print("STEP 6: SEMANTIC SEARCH VERIFICATION")
    print("=" * 72)
    print(f"  Collection       : {col.name}")
    print(f"  Embedding model  : {embedder.model_name} (dim={embedder.dimension})")
    st_active = getattr(embedder, "_st_model", None) is not None
    print(f"  Encoder mode     : {'SentenceTransformer' if st_active else 'Offline semantic projection fallback'}")
    if not st_active:
        report.warnings.append(
            "SentenceTransformer weights not loaded locally; DenseEmbedder used its offline projection fallback."
        )
    print(f"  Query text       : {resolved_query!r}")

    try:
        query_vec = embedder.embed_text(resolved_query, is_query=True)
        n_results = min(max(1, top_k), total_count)
        res = col.query(
            query_embeddings=[query_vec],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        ids_list = (res.get("ids") or [[]])[0]
        docs_list = (res.get("documents") or [[]])[0]
        metas_list = (res.get("metadatas") or [[]])[0]
        dists_list = (res.get("distances") or [[]])[0]

        if not ids_list:
            report.semantic_search_status = "FAILED"
            report.semantic_search_detail = "Semantic query returned 0 results on a non-empty collection."
            report.failures.append(report.semantic_search_detail)
        else:
            report.semantic_search_status = "PASSED"
            report.semantic_search_detail = f"Returned {len(ids_list)} result(s) from '{col.name}'."
            for i, rec_id in enumerate(ids_list):
                meta = _restore_chroma_metadata(metas_list[i] if i < len(metas_list) else {})
                doc_text = docs_list[i] if i < len(docs_list) else str(meta.get("text") or "")
                dist = float(dists_list[i]) if i < len(dists_list) else float("nan")
                sim_note = f" | cosine_sim={round(1.0 - dist, 4)}" if distance_metric == "cosine" else ""
                print(f"\n  [Result #{i + 1}]")
                print(f"    Record ID   : {rec_id}")
                print(f"    Chunk ID    : {meta.get('chunk_id') or '<missing>'}")
                print(f"    Document ID : {meta.get('document_id') or '<missing>'}")
                print(f"    Tenant ID   : {meta.get('tenant_id') or '<missing>'}")
                print(f"    Distance    : {round(dist, 6)}{sim_note}")
                print(f"    Text (<=300): {_safe_preview(doc_text, 300)!r}")
                print(f"    Metadata    : {json.dumps(_summarize_other_metadata(meta), default=str)}")
    except Exception as exc:
        report.semantic_search_status = "FAILED"
        report.semantic_search_detail = f"Query execution error: {exc}"
        report.failures.append(report.semantic_search_detail)
        return

    # Step 7: Tenant metadata & filter isolation verification
    print("\n" + "=" * 72)
    print("STEP 7: TENANT METADATA & FILTER VERIFICATION")
    print("=" * 72)
    print(f"  Discovered tenants : {dict(report.tenant_counts)}")
    print(f"  Missing tenant_id  : {report.records_missing_tenant} record(s)")

    if report.records_missing_tenant > 0:
        report.failures.append(f"{report.records_missing_tenant} record(s) missing 'tenant_id' metadata.")

    target_tenant = requested_tenant
    if not target_tenant and report.tenant_counts:
        target_tenant = report.tenant_counts.most_common(1)[0][0]

    if not target_tenant:
        report.tenant_filter_status = "FAILED"
        report.tenant_filter_detail = "No tenant_id metadata present in any stored records."
        report.failures.append(report.tenant_filter_detail)
        return

    try:
        tenant_matches = col.get(where={"tenant_id": target_tenant}, include=[])
        tenant_match_count = len(tenant_matches.get("ids") or [])
        if tenant_match_count == 0:
            report.tenant_filter_status = "FAILED"
            report.tenant_filter_detail = f"No records matched tenant_id='{target_tenant}'."
            report.failures.append(report.tenant_filter_detail)
            return

        t_res = col.query(
            query_embeddings=[query_vec],
            n_results=min(max(1, top_k), tenant_match_count),
            where={"tenant_id": target_tenant},
            include=["metadatas", "distances"],
        )
        t_ids = (t_res.get("ids") or [[]])[0]
        t_metas = (t_res.get("metadatas") or [[]])[0]
        t_dists = (t_res.get("distances") or [[]])[0]

        mismatched = [
            (m or {}).get("tenant_id")
            for m in t_metas
            if str((m or {}).get("tenant_id") or "") != target_tenant
        ]
        if not t_ids:
            report.tenant_filter_status = "FAILED"
            report.tenant_filter_detail = f"Filtered query for tenant '{target_tenant}' returned 0 records."
            report.failures.append(report.tenant_filter_detail)
        elif mismatched:
            report.tenant_filter_status = "FAILED"
            report.tenant_filter_detail = (
                f"Tenant filter leakage for '{target_tenant}': unexpected tenants {mismatched}."
            )
            report.failures.append(report.tenant_filter_detail)
        else:
            report.tenant_filter_status = "PASSED"
            report.tenant_filter_detail = (
                f"Verified {len(t_ids)} filtered result(s) all belong to tenant_id='{target_tenant}' "
                f"(out of {tenant_match_count} tenant records)."
            )
            print(f"  Tested tenant      : {target_tenant} ({tenant_match_count} total tenant records)")
            print(f"  Returned results   : {len(t_ids)} | All matched tenant_id={target_tenant}")
            if t_dists:
                print(f"  Top distance score : {round(float(t_dists[0]), 6)}")
    except Exception as exc:
        report.tenant_filter_status = "FAILED"
        report.tenant_filter_detail = f"Tenant-filtered retrieval error: {exc}"
        report.failures.append(report.tenant_filter_detail)


def _print_final_report(report: VerificationReport) -> int:
    """Step 8: Prints structured terminal verification summary and returns exit code."""
    if report.duplicate_record_ids:
        report.failures.append(f"Duplicate Chroma record IDs: {len(report.duplicate_record_ids)}")
    if report.duplicate_chunk_ids:
        report.warnings.append(
            f"Duplicate chunk_id values across records ({len(report.duplicate_chunk_ids)}); "
            "may indicate multiple document versions or re-ingested chunks."
        )
    if report.empty_text_count > 0:
        report.failures.append(f"{report.empty_text_count} record(s) contain empty chunk text.")
    if report.missing_core_metadata_count > 0:
        report.failures.append(
            f"{report.missing_core_metadata_count} record(s) are missing core metadata ({', '.join(_CORE_METADATA_FIELDS)})."
        )
    if report.missing_filename_metadata_count > 0:
        report.warnings.append(
            f"{report.missing_filename_metadata_count} record(s) do not store filename/document_title directly in Chroma metadata "
            "(resolved via SQLite documents table if present)."
        )

    if report.connection_status == "FAILED" or report.total_stored_records == 0 or report.failures:
        overall = "FAILED"
        exit_code = 1
    elif report.warnings:
        overall = "WARNING"
        exit_code = 0
    else:
        overall = "PASSED"
        exit_code = 0

    dup_summary = (
        f"record_dups={len(report.duplicate_record_ids)}, chunk_dups={len(report.duplicate_chunk_ids)}"
    )
    missing_meta_summary = (
        f"core_missing={report.missing_core_metadata_count}, "
        f"filename_missing_in_chroma={report.missing_filename_metadata_count}"
    )

    print("\n" + "=" * 72)
    print("STEP 8: FINAL CHROMADB VERIFICATION REPORT")
    print("=" * 72)
    print(f"  ChromaDB connection      : {report.connection_status} ({report.connection_detail})")
    print(f"  Collections discovered   : {report.collections_discovered or 'None'}")
    print(f"  Total stored records     : {report.total_stored_records}")
    print(f"  Total documents          : {len(report.unique_document_ids)}")
    print(f"  Total chunks             : {len(report.unique_chunk_ids)}")
    print(f"  Valid embeddings         : {report.valid_embeddings}")
    print(f"  Invalid embeddings       : {report.invalid_embeddings}")
    print(
        f"  Embedding dimensions     : {sorted(report.observed_dimensions) or 'N/A'} "
        f"(configured={settings.embedding_dimension}, model={settings.embedding_model})"
    )
    print(f"  Missing metadata         : {missing_meta_summary}")
    print(f"  Duplicate IDs            : {dup_summary}")
    print(f"  Semantic retrieval status: {report.semantic_search_status} ({report.semantic_search_detail})")
    print(f"  Tenant metadata check    : {report.tenant_filter_status} ({report.tenant_filter_detail})")
    print(f"  Overall status           : {overall}")

    if report.failures:
        print("\n  Failures:")
        for item in report.failures:
            print(f"    - [FAIL] {item}")
    if report.warnings:
        print("\n  Warnings:")
        for item in report.warnings:
            print(f"    - [WARN] {item}")
    print("=" * 72)
    return exit_code


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only verification of ChromaDB ingestion, chunks, embeddings, and retrieval."
    )
    parser.add_argument("--query", default=None, help="Sample semantic search query text.")
    parser.add_argument("--tenant", default=None, help="Tenant ID to verify metadata filtering.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of results to retrieve during search.")
    parser.add_argument("--batch-size", type=int, default=100, help="Pagination batch size for inspection.")
    parser.add_argument("--preview-limit", type=int, default=5, help="Max records to print per collection.")
    args = parser.parse_args(argv)

    print("=" * 72)
    print("STEP 1: CONNECT TO EXISTING CHROMADB (READ-ONLY)")
    print("=" * 72)
    print(f"  Configured collection    : {settings.collection_name}")
    print(f"  Configured storage path  : {settings.chroma_storage_path.resolve()}")
    print(f"  Configured Chroma host   : {settings.chroma_host or 'local PersistentClient'}")
    print(f"  Configured embed model   : {settings.embedding_model} ({settings.embedding_dimension}-dim)")

    report = VerificationReport()
    client, conn_detail = _connect_existing_chromadb()
    report.connection_detail = conn_detail
    if client is None:
        report.connection_status = "FAILED"
        report.failures.append(conn_detail)
        return _print_final_report(report)

    report.connection_status = "PASSED"
    print(f"  Connection status        : PASSED ({conn_detail})")

    # Step 2: Discover existing collections (never create new ones)
    print("\n" + "=" * 72)
    print("STEPS 2-5: COLLECTION, RECORD, EMBEDDING & INVARIANT INSPECTION")
    print("=" * 72)
    try:
        collections_meta = client.list_collections()
    except Exception as exc:
        report.failures.append(f"Failed to list ChromaDB collections: {exc}")
        return _print_final_report(report)

    if not collections_meta:
        report.failures.append("No ChromaDB collections found in the configured store.")
        return _print_final_report(report)

    sqlite_filenames = _load_sqlite_filenames_readonly(Path(settings.sqlite_db_path))
    collection_infos: List[Dict[str, Any]] = []

    for col_ref in collections_meta:
        col_name = getattr(col_ref, "name", str(col_ref))
        report.collections_discovered.append(col_name)
        try:
            col = client.get_collection(name=col_name)
        except Exception as exc:
            report.failures.append(f"Failed to read collection '{col_name}': {exc}")
            continue
        info = _inspect_collection(
            col=col,
            sqlite_filenames=sqlite_filenames,
            batch_size=max(1, args.batch_size),
            preview_limit=max(0, args.preview_limit),
            report=report,
        )
        collection_infos.append(info)

    if settings.collection_name not in report.collections_discovered:
        report.warnings.append(
            f"Configured collection '{settings.collection_name}' was not found among discovered collections."
        )

    # Pick configured collection (or first non-empty collection) for semantic & tenant retrieval checks
    target_info = next(
        (info for info in collection_infos if info["collection"].name == settings.collection_name and info["total_count"] > 0),
        None,
    ) or next((info for info in collection_infos if info["total_count"] > 0), None)

    if target_info is not None:
        embedder = DenseEmbedder(
            model_name=settings.embedding_model,
            dimension=settings.embedding_dimension,
        )
        _run_semantic_search_and_tenant_checks(
            target_col_info=target_info,
            embedder=embedder,
            query_text=args.query,
            requested_tenant=args.tenant,
            top_k=max(1, args.top_k),
            report=report,
        )
    else:
        report.failures.append("All discovered collections are empty; cannot run semantic or tenant verification.")

    return _print_final_report(report)


if __name__ == "__main__":
    sys.exit(main())
