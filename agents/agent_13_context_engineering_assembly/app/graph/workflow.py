"""Section 20: 19-Node Conditional LangGraph Workflow for Agent 13 Context Engineering & Assembly."""
import hashlib
import time
from typing import Any, Callable, Dict, List, Optional

from agents.agent_13_context_engineering_assembly.app.config.settings import settings
from agents.agent_13_context_engineering_assembly.app.exceptions import Agent13AuthorizationError
from agents.agent_13_context_engineering_assembly.app.graph.state import Agent13GraphState
from agents.agent_13_context_engineering_assembly.app.schemas.context_schema import (
    CitationProvenance,
    TokenBudgetBreakdown,
    WorkingEvidence,
)
from agents.agent_13_context_engineering_assembly.app.schemas.output_schema import (
    Agent13ContextPackage,
    ContextEvidenceItem,
    ContextPackageStatus,
    ContextStatistics,
    ContextValidationFlags,
)
from agents.agent_13_context_engineering_assembly.app.services.authorization_service import (
    ContextAuthorizationService,
)
from agents.agent_13_context_engineering_assembly.app.services.citation_manager import CitationManager
from agents.agent_13_context_engineering_assembly.app.services.conflict_detector import ContextConflictDetector
from agents.agent_13_context_engineering_assembly.app.services.context_compressor import ExtractiveContextCompressor
from agents.agent_13_context_engineering_assembly.app.services.context_orderer import ContextOrderer
from agents.agent_13_context_engineering_assembly.app.services.deduplicator import ContextDeduplicationService
from agents.agent_13_context_engineering_assembly.app.services.exception_detector import ExceptionDetectionService
from agents.agent_13_context_engineering_assembly.app.services.mmr_selector import MmrSelector
from agents.agent_13_context_engineering_assembly.app.services.neighbor_retriever import NeighborChunkRetriever
from agents.agent_13_context_engineering_assembly.app.services.parent_expander import ParentChildContextExpander
from agents.agent_13_context_engineering_assembly.app.services.prioritizer import EvidencePrioritizer
from agents.agent_13_context_engineering_assembly.app.services.proposition_extractor import PropositionExtractor
from agents.agent_13_context_engineering_assembly.app.services.raptor_integrator import RaptorSummaryIntegrator
from agents.agent_13_context_engineering_assembly.app.services.token_budgeter import TokenBudgetManager

try:
    from langgraph.graph import END as _LG_END, StateGraph as _LGStateGraph
    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False
    _LG_END = "__end__"
    _LGStateGraph = None


class ConditionalStateGraph:
    """API-identical LangGraph StateGraph runner with bounded step protection."""

    END = "__end__"

    def __init__(self, _state_schema: Any = None) -> None:
        self._nodes: Dict[str, Callable[[Agent13GraphState], Dict[str, Any]]] = {}
        self._edges: Dict[str, str] = {}
        self._cond_edges: Dict[str, tuple[Callable[[Agent13GraphState], str], Dict[str, str]]] = {}
        self._entry_point: Optional[str] = None

    def add_node(self, name: str, fn: Callable[[Agent13GraphState], Dict[str, Any]]) -> None:
        self._nodes[name] = fn

    def set_entry_point(self, name: str) -> None:
        self._entry_point = name

    def add_edge(self, src: str, dst: str) -> None:
        self._edges[src] = dst

    def add_conditional_edges(
        self,
        src: str,
        router_fn: Callable[[Agent13GraphState], str],
        mapping: Dict[str, str],
    ) -> None:
        self._cond_edges[src] = (router_fn, mapping)

    def compile(self) -> "_CompiledAgent13Graph":
        return _CompiledAgent13Graph(self)


class _CompiledAgent13Graph:
    def __init__(self, builder: ConditionalStateGraph) -> None:
        self.builder = builder

    def invoke(self, initial_state: Dict[str, Any]) -> Agent13GraphState:
        state: Dict[str, Any] = dict(initial_state)
        current = self.builder._entry_point
        steps = 0
        max_steps = 48
        while current and current != ConditionalStateGraph.END:
            steps += 1
            if steps > max_steps:
                raise RuntimeError("Agent 13 workflow exceeded safety step limit.")
            updates = self.builder._nodes[current](state)  # type: ignore[arg-type]
            if isinstance(updates, dict):
                state.update(updates)
            if current in self.builder._cond_edges:
                router_fn, mapping = self.builder._cond_edges[current]
                branch = router_fn(state)  # type: ignore[arg-type]
                current = mapping.get(branch, ConditionalStateGraph.END)
            elif current in self.builder._edges:
                current = self.builder._edges[current]
            else:
                current = ConditionalStateGraph.END
        return state  # type: ignore[return-value]


class Agent13GraphNodes:
    """Nineteen modular LangGraph node implementations for Section 2 & 20."""

    def _step_meta(self, state: Agent13GraphState, node: str, t0: float, note: str) -> tuple[list, dict]:
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        trail = list(state.get("audit_trail") or [])
        timings = dict(state.get("node_timings_ms") or {})
        timings[node] = ms
        trail.append({"node": node, "duration_ms": ms, "note": note})
        return trail, timings

    def load_evidence(self, state: Agent13GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req = state["request"]
        warnings = list(state.get("warnings") or [])
        trail, timings = self._step_meta(state, "load_evidence", t0, f"loaded={len(req.approved_evidence)}")
        return {
            "warnings": warnings,
            "parent_expansions_count": 0,
            "neighbor_expansions_count": 0,
            "exact_dedup_count": 0,
            "near_dup_consolidated_count": 0,
            "compressed_count": 0,
            "compression_fallback_count": 0,
            "exception_relations": [],
            "conflict_groups": [],
            "propositions": [],
            "raptor_summaries": [],
            "rejected_security_ids": [],
            "validation_flags": ContextValidationFlags(),
            "audit_trail": trail,
            "node_timings_ms": timings,
        }

    def validate_input(self, state: Agent13GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req = state["request"]
        warnings = list(state.get("warnings") or [])
        terminal: Optional[ContextPackageStatus] = None

        if len(req.approved_evidence) > settings.MAX_REQUEST_EVIDENCE_ITEMS:
            warnings.append(f"Input truncated to maximum allowed items ({settings.MAX_REQUEST_EVIDENCE_ITEMS}).")
        if req.evidence_status.upper() in ("ABSTAIN", "ESCALATE", "REJECT_UNAUTHORIZED"):
            terminal = ContextPackageStatus.INSUFFICIENT_EVIDENCE
            warnings.append(f"Upstream Agent 12 status '{req.evidence_status}' prevents generation context assembly.")
        elif not req.approved_evidence:
            terminal = ContextPackageStatus.INSUFFICIENT_EVIDENCE
            warnings.append("No approved evidence supplied by Agent 12.")

        trail, timings = self._step_meta(state, "validate_input", t0, f"terminal={terminal}")
        return {"terminal_status": terminal, "warnings": warnings, "audit_trail": trail, "node_timings_ms": timings}

    def validate_security(self, state: Agent13GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req = state["request"]
        warnings = list(state.get("warnings") or [])
        flags = state.get("validation_flags") or ContextValidationFlags()
        evidence_slice = req.approved_evidence[: settings.MAX_REQUEST_EVIDENCE_ITEMS]

        try:
            auth_res = ContextAuthorizationService.validate_and_filter(
                expected_tenant_id=req.tenant_id,
                verified_tenant_id=state.get("verified_tenant_id"),
                authorized_kb_ids=req.knowledge_base_ids,
                user_roles=req.user_roles,
                user_groups=req.group_ids,
                evidence_items=evidence_slice,
                db_session=state.get("db_session"),
            )
        except Agent13AuthorizationError as exc:
            warnings.append(exc.message)
            trail, timings = self._step_meta(state, "validate_security", t0, "SECURITY_REJECTED")
            return {
                "terminal_status": ContextPackageStatus.SECURITY_REJECTED,
                "working_evidence": [],
                "rejected_security_ids": exc.details.get("rejected_chunk_ids", []),
                "validation_flags": flags.model_copy(update={"tenant_validated": False, "kb_scope_validated": False}),
                "warnings": warnings,
                "audit_trail": trail,
                "node_timings_ms": timings,
            }

        if auth_res.security_violations:
            warnings.extend(auth_res.security_violations)

        working: List[WorkingEvidence] = []
        for idx, item in enumerate(auth_res.authorized):
            txt = item.text or ""
            chash = item.content_hash or hashlib.sha256(txt.encode("utf-8")).hexdigest()
            ev_id = item.evidence_id or f"EV-{idx + 1}-{item.chunk_id}"
            base_cit = CitationProvenance(
                citation_id=f"CIT-{item.chunk_id}",
                tenant_id=item.tenant_id,
                knowledge_base_id=item.knowledge_base_id,
                document_id=item.document_id,
                document_version=item.document_version,
                chunk_id=item.chunk_id,
                parent_chunk_id=item.parent_chunk_id,
                source_filename=item.source_filename,
                page_start=item.page_start,
                page_end=item.page_end,
                section_path=item.section_path,
                char_start=item.char_start,
                char_end=item.char_end,
                source_hash=chash,
                retrieval_origin=item.retrieval_origin,
            )
            working.append(
                WorkingEvidence(
                    evidence_id=ev_id,
                    chunk_id=item.chunk_id,
                    parent_chunk_id=item.parent_chunk_id,
                    document_id=item.document_id,
                    document_version=item.document_version,
                    tenant_id=item.tenant_id,
                    knowledge_base_id=item.knowledge_base_id,
                    source_filename=item.source_filename,
                    original_text=txt,
                    assembled_text=txt,
                    page_start=item.page_start,
                    page_end=item.page_end,
                    section_path=item.section_path,
                    char_start=item.char_start,
                    char_end=item.char_end,
                    chunk_index=item.chunk_index,
                    retrieval_score=float(item.retrieval_score or 0.0),
                    rerank_score=float(item.rerank_score or 0.0),
                    relevance_score=float(item.relevance_score or item.rerank_score or item.retrieval_score or 0.7),
                    coverage_score=float(item.coverage_score or (0.85 if item.supported_components else 0.5)),
                    authority_label=item.authority_label,
                    authority_tier=item.authority_tier,
                    effective_from=item.effective_from,
                    effective_until=item.effective_until,
                    jurisdiction=item.jurisdiction,
                    department=item.department,
                    retrieval_origin=item.retrieval_origin,
                    supported_components=list(item.supported_components or []),
                    content_hash=chash,
                    embedding=list(item.embedding) if item.embedding is not None else None,
                    consolidated_citations=[base_cit],
                    metadata=dict(item.metadata or {}),
                )
            )

        terminal = ContextPackageStatus.INSUFFICIENT_EVIDENCE if not working else None
        trail, timings = self._step_meta(
            state,
            "validate_security",
            t0,
            f"authorized={len(working)}, rejected={len(auth_res.rejected_ids)}",
        )
        return {
            "terminal_status": terminal,
            "working_evidence": working,
            "rejected_security_ids": auth_res.rejected_ids,
            "validation_flags": flags.model_copy(
                update={
                    "tenant_validated": auth_res.tenant_validated,
                    "kb_scope_validated": auth_res.kb_scope_validated,
                }
            ),
            "warnings": warnings,
            "audit_trail": trail,
            "node_timings_ms": timings,
        }

    def expand_parent_chunks(self, state: Agent13GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req = state["request"]
        working, p_cnt, p_warns = ParentChildContextExpander.expand(
            tenant_id=req.tenant_id,
            evidence=list(state.get("working_evidence") or []),
            db_session=state.get("db_session"),
            allowed_kb_ids=req.knowledge_base_ids,
            allow_expansion=req.allow_parent_expansion,
            query_components_count=max(1, len(req.question_components)),
        )
        warnings = list(state.get("warnings") or []) + p_warns
        trail, timings = self._step_meta(state, "expand_parent_chunks", t0, f"expanded={p_cnt}")
        return {
            "working_evidence": working,
            "parent_expansions_count": p_cnt,
            "warnings": warnings,
            "audit_trail": trail,
            "node_timings_ms": timings,
        }

    def retrieve_neighbor_chunks(self, state: Agent13GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req = state["request"]
        working, nb_cnt, nb_warns = NeighborChunkRetriever.retrieve_neighbors(
            tenant_id=req.tenant_id,
            original_query=req.original_query,
            evidence=list(state.get("working_evidence") or []),
            db_session=state.get("db_session"),
            allow_neighbor_retrieval=req.allow_neighbor_retrieval,
        )
        warnings = list(state.get("warnings") or []) + nb_warns
        trail, timings = self._step_meta(state, "retrieve_neighbor_chunks", t0, f"neighbors={nb_cnt}")
        return {
            "working_evidence": working,
            "neighbor_expansions_count": nb_cnt,
            "warnings": warnings,
            "audit_trail": trail,
            "node_timings_ms": timings,
        }

    def exact_deduplication(self, state: Agent13GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        deduped, removed = ContextDeduplicationService.exact_deduplicate(list(state.get("working_evidence") or []))
        trail, timings = self._step_meta(state, "exact_deduplication", t0, f"removed={removed}")
        return {
            "working_evidence": deduped,
            "exact_dedup_count": removed,
            "audit_trail": trail,
            "node_timings_ms": timings,
        }

    def near_duplicate_detection(self, state: Agent13GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        retained, cons_cnt, _ = ContextDeduplicationService.near_duplicate_consolidate(
            list(state.get("working_evidence") or [])
        )
        trail, timings = self._step_meta(state, "near_duplicate_detection", t0, f"consolidated={cons_cnt}")
        return {
            "working_evidence": retained,
            "near_dup_consolidated_count": cons_cnt,
            "audit_trail": trail,
            "node_timings_ms": timings,
        }

    def detect_exceptions(self, state: Agent13GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        updated, rels = ExceptionDetectionService.detect(list(state.get("working_evidence") or []))
        trail, timings = self._step_meta(state, "detect_exceptions", t0, f"exceptions={len(rels)}")
        return {
            "working_evidence": updated,
            "exception_relations": rels,
            "audit_trail": trail,
            "node_timings_ms": timings,
        }

    def detect_conflicts(self, state: Agent13GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        updated, confs = ContextConflictDetector.detect(list(state.get("working_evidence") or []))
        trail, timings = self._step_meta(state, "detect_conflicts", t0, f"conflicts={len(confs)}")
        return {
            "working_evidence": updated,
            "conflict_groups": confs,
            "audit_trail": trail,
            "node_timings_ms": timings,
        }

    def prioritize_evidence(self, state: Agent13GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        prioritized = EvidencePrioritizer.prioritize(list(state.get("working_evidence") or []))
        trail, timings = self._step_meta(state, "prioritize_evidence", t0, f"items={len(prioritized)}")
        return {"working_evidence": prioritized, "audit_trail": trail, "node_timings_ms": timings}

    def mmr_selection(self, state: Agent13GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req = state["request"]
        selected = MmrSelector.select(
            evidence=list(state.get("working_evidence") or []),
            enabled=req.enable_mmr,
        )
        trail, timings = self._step_meta(state, "mmr_selection", t0, f"selected={len(selected)}")
        return {"working_evidence": selected, "audit_trail": trail, "node_timings_ms": timings}

    def calculate_token_budget(self, state: Agent13GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req = state["request"]
        mgr = TokenBudgetManager(
            req.generation_model,
            context_window_override=req.context_window,
            output_reserve_override=req.output_reserve,
        )
        breakdown, tok_items = mgr.calculate_budget(
            system_prompt=req.system_prompt,
            original_query=req.original_query,
            conversation_history=req.conversation_history,
            instruction_text=req.instruction_text,
            tool_context_text=req.tool_context_text,
            evidence=list(state.get("working_evidence") or []),
        )
        trail, timings = self._step_meta(
            state,
            "calculate_token_budget",
            t0,
            f"avail={breakdown.available_evidence_tokens}, cand={breakdown.total_candidate_tokens}",
        )
        return {
            "budget_manager": mgr,
            "budget_breakdown": breakdown,
            "working_evidence": tok_items,
            "audit_trail": trail,
            "node_timings_ms": timings,
        }

    def compress_context(self, state: Agent13GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req = state["request"]
        mgr = state["budget_manager"]
        breakdown = state["budget_breakdown"]
        warnings = list(state.get("warnings") or [])

        if not req.enable_compression or breakdown is None:
            trail, timings = self._step_meta(state, "compress_context", t0, "skipped")
            return {"audit_trail": trail, "node_timings_ms": timings}

        compressed, comp_cnt, fb_cnt, c_warns = ExtractiveContextCompressor.compress(
            original_query=req.original_query,
            evidence=list(state.get("working_evidence") or []),
            target_tokens=breakdown.available_evidence_tokens,
            tokenizer=mgr.tokenizer,
            allow_abstractive=req.enable_abstractive_compression and settings.ALLOW_ABSTRACTIVE_COMPRESSION,
        )
        warnings.extend(c_warns)
        new_total = sum(e.token_count for e in compressed)
        updated_bd = breakdown.model_copy(
            update={
                "total_candidate_tokens": new_total,
                "allocated_evidence_tokens": min(new_total, breakdown.available_evidence_tokens),
                "overflow_detected": new_total > breakdown.available_evidence_tokens,
            }
        )
        trail, timings = self._step_meta(
            state,
            "compress_context",
            t0,
            f"compressed={comp_cnt}, fallbacks={fb_cnt}, new_tokens={new_total}",
        )
        return {
            "working_evidence": compressed,
            "budget_breakdown": updated_bd,
            "compressed_count": comp_cnt,
            "compression_fallback_count": fb_cnt,
            "warnings": warnings,
            "audit_trail": trail,
            "node_timings_ms": timings,
        }

    def extract_propositions(self, state: Agent13GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        props = PropositionExtractor.extract(list(state.get("working_evidence") or []))
        trail, timings = self._step_meta(state, "extract_propositions", t0, f"props={len(props)}")
        return {"propositions": props, "audit_trail": trail, "node_timings_ms": timings}

    def retrieve_raptor_summaries(self, state: Agent13GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req = state["request"]
        summaries, r_warns = RaptorSummaryIntegrator.integrate(
            tenant_id=req.tenant_id,
            allowed_kb_ids=req.knowledge_base_ids,
            raptor_inputs=req.raptor_summaries,
            evidence=list(state.get("working_evidence") or []),
            db_session=state.get("db_session"),
        )
        warnings = list(state.get("warnings") or []) + r_warns
        trail, timings = self._step_meta(state, "retrieve_raptor_summaries", t0, f"summaries={len(summaries)}")
        return {
            "raptor_summaries": summaries,
            "warnings": warnings,
            "audit_trail": trail,
            "node_timings_ms": timings,
        }

    def order_context(self, state: Agent13GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req = state["request"]
        bd = state.get("budget_breakdown")
        working = list(state.get("working_evidence") or [])
        warnings = list(state.get("warnings") or [])
        terminal = state.get("terminal_status")

        # Enforce token budget strictly before ordering (detect CONTEXT_OVERFLOW for protected evidence)
        if bd is not None:
            fitted, used_toks, overflow = TokenBudgetManager.select_within_budget(
                evidence=working,
                available_tokens=bd.available_evidence_tokens,
            )
            if overflow and not fitted:
                terminal = ContextPackageStatus.CONTEXT_OVERFLOW
                warnings.append(
                    f"Critical evidence requires more tokens than available budget ({bd.available_evidence_tokens})."
                )
            elif overflow:
                warnings.append("Some lower-priority or protected chunks exceeded remaining token budget.")
            working = fitted
            bd = bd.model_copy(update={"allocated_evidence_tokens": used_toks, "overflow_detected": overflow})

        ordered = ContextOrderer.order(evidence=working, strategy=req.ordering_strategy)
        trail, timings = self._step_meta(state, "order_context", t0, f"ordered={len(ordered)}")
        return {
            "working_evidence": ordered,
            "budget_breakdown": bd,
            "terminal_status": terminal,
            "warnings": warnings,
            "audit_trail": trail,
            "node_timings_ms": timings,
        }

    def validate_citations(self, state: Agent13GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        checked, hard_ok, c_warns = CitationManager.validate_citations(list(state.get("working_evidence") or []))
        warnings = list(state.get("warnings") or []) + c_warns
        flags = state.get("validation_flags") or ContextValidationFlags()
        flags = flags.model_copy(
            update={
                "provenance_validated": hard_ok,
                "citation_validated": hard_ok,
            }
        )
        trail, timings = self._step_meta(state, "validate_citations", t0, f"hard_valid={hard_ok}")
        return {
            "working_evidence": checked,
            "validation_flags": flags,
            "warnings": warnings,
            "audit_trail": trail,
            "node_timings_ms": timings,
        }

    def validate_final_context(self, state: Agent13GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        flags = state.get("validation_flags") or ContextValidationFlags()
        working = list(state.get("working_evidence") or [])
        confs = list(state.get("conflict_groups") or [])
        excs = list(state.get("exception_relations") or [])
        warnings = list(state.get("warnings") or [])
        terminal = state.get("terminal_status")

        kept_exc_ids = {eid for e in working for eid in e.exception_ids}
        kept_conf_ids = {cid for e in working for cid in e.conflict_ids}
        exc_ok = all(r.exception_id in kept_exc_ids for r in excs) if excs else True
        conf_ok = all(c.conflict_id in kept_conf_ids for c in confs) if confs else True

        bd = state.get("budget_breakdown")
        budget_ok = not bool(bd and bd.overflow_detected and not working)
        if not exc_ok:
            warnings.append("One or more exception clauses exceeded token allocation.")
        if not conf_ok:
            warnings.append("One or more conflicting evidence blocks exceeded token allocation.")

        if terminal is None:
            if not working:
                terminal = ContextPackageStatus.INSUFFICIENT_EVIDENCE
            elif warnings or not exc_ok or not conf_ok or (bd and bd.overflow_detected):
                terminal = ContextPackageStatus.READY_WITH_WARNINGS
            else:
                terminal = ContextPackageStatus.READY_FOR_GENERATION

        updated_flags = flags.model_copy(
            update={
                "exception_preservation_validated": exc_ok,
                "conflict_preservation_validated": conf_ok,
                "budget_validated": budget_ok,
            }
        )
        trail, timings = self._step_meta(state, "validate_final_context", t0, f"status={terminal.value}")
        return {
            "terminal_status": terminal,
            "validation_flags": updated_flags,
            "warnings": list(dict.fromkeys(warnings)),
            "audit_trail": trail,
            "node_timings_ms": timings,
        }

    def produce_context_package(self, state: Agent13GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req = state["request"]
        working = list(state.get("working_evidence") or [])
        confs = list(state.get("conflict_groups") or [])
        excs = list(state.get("exception_relations") or [])
        props = list(state.get("propositions") or [])
        raptors = list(state.get("raptor_summaries") or [])
        bd = state.get("budget_breakdown")
        warnings = list(dict.fromkeys(state.get("warnings") or []))
        status = state.get("terminal_status") or ContextPackageStatus.INSUFFICIENT_EVIDENCE
        flags = state.get("validation_flags") or ContextValidationFlags()

        # Question coverage mapping for Agent 14
        covered_comps = {sc for e in working for sc in e.supported_components}
        comp_map = {}
        for qc in req.question_components:
            comp_map[qc.component_id] = {
                "question_text": qc.question_text,
                "criticality": qc.criticality,
                "covered_in_context": (qc.component_id in covered_comps) or qc.covered,
            }

        out_items: List[ContextEvidenceItem] = []
        prompt_lines: List[str] = []
        for idx, item in enumerate(working, start=1):
            out_items.append(
                ContextEvidenceItem(
                    evidence_id=item.evidence_id,
                    chunk_id=item.chunk_id,
                    document_id=item.document_id,
                    tenant_id=item.tenant_id,
                    text=item.assembled_text,
                    original_text=item.original_text,
                    priority_class=item.priority_class,
                    priority_score=item.priority_score,
                    token_count=item.token_count,
                    order_position=idx,
                    is_protected=item.is_protected,
                    compressed=item.compressed,
                    compression_method=item.compression_method,
                    compression_ratio=item.compression_ratio,
                    supported_components=item.supported_components,
                    exception_ids=item.exception_ids,
                    conflict_ids=item.conflict_ids,
                    citations=item.consolidated_citations,
                )
            )
            cit_ref = f"{item.source_filename or item.document_id} (chunk={item.chunk_id}" + (
                f", p.{item.page_start}" if item.page_start is not None else ""
            ) + ")"
            prompt_lines.append(
                f"[{idx}] [{item.priority_class.value}] Source: {cit_ref}\n{item.assembled_text}"
            )

        if raptors:
            prompt_lines.append("\n[Supporting Hierarchical Summaries (Non-Authoritative)]:")
            for rs in raptors:
                prompt_lines.append(f"- ({rs.level}) doc={rs.document_id}: {rs.summary_text}")

        if confs:
            prompt_lines.append("\n[Unresolved/Scoped Conflicts to Preserve Truthfully]:")
            for cf in confs:
                prompt_lines.append(f"- {cf.conflict_id} ({cf.resolution_status}): {cf.explanation}")

        formatted_context = "\n\n".join(prompt_lines).strip()
        total_toks = sum(i.token_count for i in out_items)
        tok_budget = bd.available_evidence_tokens if bd else 0
        util = round(total_toks / max(1, tok_budget), 4) if tok_budget > 0 else 0.0

        trail, timings = self._step_meta(state, "produce_context_package", t0, f"items={len(out_items)}")
        total_ms = round((time.perf_counter() - state.get("start_ts", t0)) * 1000.0, 2)

        stats = ContextStatistics(
            input_evidence_count=len(req.approved_evidence),
            expanded_evidence_count=len(working),
            parent_expansions_count=int(state.get("parent_expansions_count", 0)),
            neighbor_expansions_count=int(state.get("neighbor_expansions_count", 0)),
            deduplicated_count=int(state.get("exact_dedup_count", 0)),
            near_duplicate_consolidated_count=int(state.get("near_dup_consolidated_count", 0)),
            final_evidence_count=len(out_items),
            compressed_count=int(state.get("compressed_count", 0)),
            compression_fallback_count=int(state.get("compression_fallback_count", 0)),
            propositions_count=len(props),
            raptor_summaries_count=len(raptors),
            total_tokens=total_toks,
            token_budget=tok_budget,
            budget_utilization_ratio=min(1.0, util),
            ordering_strategy_used=req.ordering_strategy or settings.DEFAULT_ORDERING_STRATEGY,
            latency_ms=total_ms,
            node_timings_ms=timings,
        )

        pkg = Agent13ContextPackage(
            request_id=req.request_id,
            context_id=state["context_id"],
            context_version=settings.SCHEMA_VERSION,
            tenant_id=req.tenant_id,
            user_id=req.authenticated_user_id,
            query=req.original_query,
            transformed_queries=list(req.transformed_queries),
            status=status,
            evidence=out_items,
            propositions=props,
            exception_relationships=excs,
            raptor_summaries=raptors,
            conflicts=confs,
            question_coverage=comp_map,
            budget_breakdown=bd,
            context_statistics=stats,
            validation=flags,
            formatted_context_text=formatted_context,
            warnings=warnings,
            audit_trail=trail,
            trace_id=state["trace_id"],
        )
        return {"output_package": pkg, "audit_trail": trail, "node_timings_ms": timings}


def _route_after_validate_input(state: Agent13GraphState) -> str:
    return "terminate" if state.get("terminal_status") is not None else "validate_security"


def _route_after_validate_security(state: Agent13GraphState) -> str:
    if state.get("terminal_status") is not None:
        return "terminate"
    req = state["request"]
    return "expand_parents" if req.allow_parent_expansion else (
        "retrieve_neighbors" if req.allow_neighbor_retrieval else "exact_dedup"
    )


def _route_after_expand_parents(state: Agent13GraphState) -> str:
    return "retrieve_neighbors" if state["request"].allow_neighbor_retrieval else "exact_dedup"


def _route_after_prioritize(state: Agent13GraphState) -> str:
    return "mmr_selection" if state["request"].enable_mmr else "calculate_budget"


def _route_after_budget(state: Agent13GraphState) -> str:
    req = state["request"]
    bd = state.get("budget_breakdown")
    if req.enable_compression and bd is not None and bd.overflow_detected:
        return "compress_context"
    if req.enable_propositions and settings.ENABLE_PROPOSITION_EXTRACTION:
        return "extract_propositions"
    if req.enable_raptor and settings.ENABLE_RAPTOR_INTEGRATION:
        return "retrieve_raptor"
    return "order_context"


def _route_after_compress(state: Agent13GraphState) -> str:
    req = state["request"]
    if req.enable_propositions and settings.ENABLE_PROPOSITION_EXTRACTION:
        return "extract_propositions"
    if req.enable_raptor and settings.ENABLE_RAPTOR_INTEGRATION:
        return "retrieve_raptor"
    return "order_context"


def _route_after_propositions(state: Agent13GraphState) -> str:
    req = state["request"]
    return "retrieve_raptor" if (req.enable_raptor and settings.ENABLE_RAPTOR_INTEGRATION) else "order_context"


def build_agent13_workflow(nodes: Optional[Agent13GraphNodes] = None) -> Any:
    """Constructs and compiles the 19-node conditional LangGraph workflow for Agent 13."""
    n = nodes or Agent13GraphNodes()
    end_node = _LG_END if HAS_LANGGRAPH else ConditionalStateGraph.END
    g = _LGStateGraph(Agent13GraphState) if HAS_LANGGRAPH else ConditionalStateGraph(Agent13GraphState)

    g.add_node("load_evidence", n.load_evidence)
    g.add_node("validate_input", n.validate_input)
    g.add_node("validate_security", n.validate_security)
    g.add_node("expand_parent_chunks", n.expand_parent_chunks)
    g.add_node("retrieve_neighbor_chunks", n.retrieve_neighbor_chunks)
    g.add_node("exact_deduplication", n.exact_deduplication)
    g.add_node("near_duplicate_detection", n.near_duplicate_detection)
    g.add_node("detect_exceptions", n.detect_exceptions)
    g.add_node("detect_conflicts", n.detect_conflicts)
    g.add_node("prioritize_evidence", n.prioritize_evidence)
    g.add_node("mmr_selection", n.mmr_selection)
    g.add_node("calculate_token_budget", n.calculate_token_budget)
    g.add_node("compress_context", n.compress_context)
    g.add_node("extract_propositions", n.extract_propositions)
    g.add_node("retrieve_raptor_summaries", n.retrieve_raptor_summaries)
    g.add_node("order_context", n.order_context)
    g.add_node("validate_citations", n.validate_citations)
    g.add_node("validate_final_context", n.validate_final_context)
    g.add_node("produce_context_package", n.produce_context_package)

    g.set_entry_point("load_evidence")
    g.add_edge("load_evidence", "validate_input")
    g.add_conditional_edges(
        "validate_input",
        _route_after_validate_input,
        {"terminate": "produce_context_package", "validate_security": "validate_security"},
    )
    g.add_conditional_edges(
        "validate_security",
        _route_after_validate_security,
        {
            "terminate": "produce_context_package",
            "expand_parents": "expand_parent_chunks",
            "retrieve_neighbors": "retrieve_neighbor_chunks",
            "exact_dedup": "exact_deduplication",
        },
    )
    g.add_conditional_edges(
        "expand_parent_chunks",
        _route_after_expand_parents,
        {"retrieve_neighbors": "retrieve_neighbor_chunks", "exact_dedup": "exact_deduplication"},
    )
    g.add_edge("retrieve_neighbor_chunks", "exact_deduplication")
    g.add_edge("exact_deduplication", "near_duplicate_detection")
    g.add_edge("near_duplicate_detection", "detect_exceptions")
    g.add_edge("detect_exceptions", "detect_conflicts")
    g.add_edge("detect_conflicts", "prioritize_evidence")
    g.add_conditional_edges(
        "prioritize_evidence",
        _route_after_prioritize,
        {"mmr_selection": "mmr_selection", "calculate_budget": "calculate_token_budget"},
    )
    g.add_edge("mmr_selection", "calculate_token_budget")
    g.add_conditional_edges(
        "calculate_token_budget",
        _route_after_budget,
        {
            "compress_context": "compress_context",
            "extract_propositions": "extract_propositions",
            "retrieve_raptor": "retrieve_raptor_summaries",
            "order_context": "order_context",
        },
    )
    g.add_conditional_edges(
        "compress_context",
        _route_after_compress,
        {
            "extract_propositions": "extract_propositions",
            "retrieve_raptor": "retrieve_raptor_summaries",
            "order_context": "order_context",
        },
    )
    g.add_conditional_edges(
        "extract_propositions",
        _route_after_propositions,
        {"retrieve_raptor": "retrieve_raptor_summaries", "order_context": "order_context"},
    )
    g.add_edge("retrieve_raptor_summaries", "order_context")
    g.add_edge("order_context", "validate_citations")
    g.add_edge("validate_citations", "validate_final_context")
    g.add_edge("validate_final_context", "produce_context_package")
    g.add_edge("produce_context_package", end_node)

    return g.compile()
