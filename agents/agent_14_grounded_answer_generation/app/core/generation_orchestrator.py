"""Section 22: Async LangGraph Workflow for Grounded Answer Generation & Bounded Repair."""
import time
from typing import Any, Callable, Dict, List, Optional, TypedDict

from agents.agent_14_grounded_answer_generation.app.citations.citation_validator import CitationValidator
from agents.agent_14_grounded_answer_generation.app.config import settings
from agents.agent_14_grounded_answer_generation.app.context.context_validator import ContextValidator
from agents.agent_14_grounded_answer_generation.app.core.generation_engine import (
    AttemptTelemetry,
    GenerationEngine,
)
from agents.agent_14_grounded_answer_generation.app.core.generation_strategy import GenerationStrategySelector
from agents.agent_14_grounded_answer_generation.app.exceptions import Agent14AuthorizationError
from agents.agent_14_grounded_answer_generation.app.generation.decomposed_query_generator import (
    DecomposedQueryGenerator,
)
from agents.agent_14_grounded_answer_generation.app.generation.query_scope_controller import (
    QueryScopeAnalyzer,
    QueryScopeController,
)
from agents.agent_14_grounded_answer_generation.app.generation.structured_output_generator import (
    StructuredOutputParser,
)
from agents.agent_14_grounded_answer_generation.app.grounding.grounding_validator import GroundingValidator
from agents.agent_14_grounded_answer_generation.app.models.citation_models import (
    CitationCoverageSummary,
    ValidatedCitation,
)
from agents.agent_14_grounded_answer_generation.app.models.claim_models import (
    ClaimGroundingStatus,
    GeneratedClaim,
    ValidationSummary,
)
from agents.agent_14_grounded_answer_generation.app.models.request_models import (
    Agent14GenerateRequest,
    ContextEvidenceItemInput,
    DecomposedSubQuestionInput,
)
from agents.agent_14_grounded_answer_generation.app.models.response_models import (
    Agent14GenerateResponse,
    GenerationStatus,
    ProviderModelMetadata,
    SubQuestionAnswerRecord,
)
from agents.agent_14_grounded_answer_generation.app.prompts.prompt_builder import PromptMessageBuilder
from agents.agent_14_grounded_answer_generation.app.prompts.prompt_registry import prompt_registry
from agents.agent_14_grounded_answer_generation.app.providers.base import (
    NormalizedProviderResponse,
    ProviderMessage,
)
from agents.agent_14_grounded_answer_generation.app.safety.prompt_injection_guard import PromptInjectionGuard
from agents.agent_14_grounded_answer_generation.app.safety.tenant_isolation import TenantIsolationGuard


class Agent14GraphState(TypedDict, total=False):
    request: Agent14GenerateRequest
    verified_tenant_id: Optional[str]
    trace_id: str
    start_ts: float

    security_blocked: bool
    security_message: Optional[str]
    should_abstain: bool
    abstain_reason: str
    clean_evidence: List[ContextEvidenceItemInput]
    mapped_subquestions: List[DecomposedSubQuestionInput]
    missing_subquestions: List[str]
    warnings: List[str]

    strategy_profile: str
    prompt_messages: List[ProviderMessage]
    prompt_version: str
    prompt_hash: str
    repair_attempt: int
    repair_hint: Optional[str]

    provider_response: Optional[NormalizedProviderResponse]
    provider_errors: List[str]
    attempts: List[AttemptTelemetry]
    retries_count: int
    fallback_used: bool
    temperature_used: float
    top_p_used: float
    max_output_tokens_used: int

    parsed_payload: Optional[Dict[str, Any]]
    answer_text: str
    verified_claims: List[GeneratedClaim]
    validation_summary: ValidationSummary
    validated_citations: List[ValidatedCitation]
    citation_coverage: CitationCoverageSummary
    sub_question_answers: List[SubQuestionAnswerRecord]
    final_status: GenerationStatus
    limitations: List[str]
    output_response: Optional[Agent14GenerateResponse]


class Agent14WorkflowOrchestrator:
    """Async conditional state machine driving grounded generation, independent verification & bounded repair."""

    def __init__(self, *, engine: Optional[GenerationEngine] = None) -> None:
        self.engine = engine or GenerationEngine()

    async def validate_context_node(self, state: Agent14GraphState) -> Dict[str, Any]:
        req = state["request"]
        warnings: List[str] = []

        # 1. Fail-closed Tenant & KB security guard
        try:
            TenantIsolationGuard.enforce(request=req, verified_tenant_id=state.get("verified_tenant_id"))
        except Agent14AuthorizationError as exc:
            return {
                "security_blocked": True,
                "security_message": exc.message,
                "should_abstain": True,
                "abstain_reason": exc.message,
                "clean_evidence": [],
                "warnings": [exc.message],
            }

        # 2. Prompt-injection scan on user query & evidence chunks (neutralized cleanly in PromptMessageBuilder)
        q_inj, q_msg = PromptInjectionGuard.inspect_query(req.original_query)
        if q_inj:
            warnings.append(q_msg)
        ev_inj_idxs = PromptInjectionGuard.scan_evidence_chunks([e.text for e in req.evidence])
        if ev_inj_idxs:
            warnings.append(f"Prompt injection attempt(s) isolated as untrusted data in {len(ev_inj_idxs)} chunk(s).")

        # 3. Context integrity & Agent 12/13 sufficiency check
        val_res = ContextValidator.validate(req)
        warnings.extend(val_res.warnings)
        mapped_subs, missing_subs = DecomposedQueryGenerator.map_subquestions(req, val_res.deduplicated_evidence)
        if missing_subs:
            warnings.append(f"Missing verified evidence for decomposed sub-question(s): {missing_subs}")

        return {
            "security_blocked": False,
            "should_abstain": val_res.should_abstain,
            "abstain_reason": val_res.abstain_reason,
            "clean_evidence": val_res.deduplicated_evidence,
            "mapped_subquestions": mapped_subs,
            "missing_subquestions": missing_subs,
            "warnings": warnings,
            "repair_attempt": 0,
            "repair_hint": None,
            "attempts": [],
            "provider_errors": [],
            "retries_count": 0,
            "fallback_used": False,
        }

    async def strategy_node(self, state: Agent14GraphState) -> Dict[str, Any]:
        profile = GenerationStrategySelector.select(
            request=state["request"],
            clean_evidence=state["clean_evidence"],
            should_abstain=state["should_abstain"],
        )
        return {"strategy_profile": profile}

    async def prompt_node(self, state: Agent14GraphState) -> Dict[str, Any]:
        req = state["request"]
        msgs, p_ver, p_hash = PromptMessageBuilder.build(
            request=req.model_copy(update={"evidence": state["clean_evidence"], "sub_questions": state["mapped_subquestions"]}),
            profile=state["strategy_profile"],
            repair_hint=state.get("repair_hint"),
        )
        return {"prompt_messages": msgs, "prompt_version": p_ver, "prompt_hash": p_hash}

    async def llm_node(self, state: Agent14GraphState) -> Dict[str, Any]:
        req = state["request"]
        res = await self.engine.invoke(
            request=req,
            messages=state["prompt_messages"],
            strategy_profile=state["strategy_profile"],
        )
        all_attempts = list(state.get("attempts") or []) + list(res.attempts)
        all_errors = list(state.get("provider_errors") or []) + list(res.errors)
        return {
            "provider_response": res.response,
            "attempts": all_attempts,
            "provider_errors": all_errors,
            "retries_count": int(state.get("retries_count", 0)) + res.retries_count,
            "fallback_used": bool(state.get("fallback_used") or res.fallback_used),
            "temperature_used": res.temperature_used,
            "top_p_used": res.top_p_used,
            "max_output_tokens_used": res.max_output_tokens_used,
        }

    async def parse_and_ground_node(self, state: Agent14GraphState) -> Dict[str, Any]:
        req = state["request"]
        clean_ev = state["clean_evidence"]
        prov_resp = state.get("provider_response")
        parsed: Optional[Dict[str, Any]] = None

        if prov_resp is not None:
            parsed = StructuredOutputParser.parse(prov_resp.generated_content, prov_resp.parsed_json)
            # If provider succeeded in unstructured text mode, still verify claims from prose
            if parsed is None and not req.generation_config.structured_output and prov_resp.generated_content:
                parsed = {"answer": prov_resp.generated_content, "status": "ANSWERED", "claims": [], "limitations": []}
        elif req.generation_config.allow_extractive_fallback and clean_ev:
            parsed = StructuredOutputParser.build_extractive_fallback(request=req, evidence=clean_ev)

        if parsed is not None:
            scope_spec = QueryScopeAnalyzer.analyze(
                req.original_query,
                sub_questions=[sq.question_text for sq in (req.sub_questions or []) if sq.question_text],
            )
            ambig_q = QueryScopeController.detect_unresolved_ambiguity(scope_spec, clean_ev)
            if ambig_q:
                parsed = {
                    "answer": ambig_q,
                    "status": "INSUFFICIENT_EVIDENCE",
                    "claims": [],
                    "sub_question_answers": [],
                    "limitations": ["Query subject is ambiguous across multiple candidates or missing prior context."],
                }
            elif prov_resp is not None:
                parsed = QueryScopeController.enforce_llm_scope(
                    parsed_obj=parsed,
                    spec=scope_spec,
                    evidence=clean_ev,
                )

        if parsed is None:
            return {
                "parsed_payload": None,
                "answer_text": "",
                "verified_claims": [],
                "validation_summary": ValidationSummary(),
                "validated_citations": [],
                "citation_coverage": CitationCoverageSummary(),
                "sub_question_answers": [],
            }

        ans_text = str(parsed.get("answer") or "").strip()
        raw_claims = parsed.get("claims") if isinstance(parsed.get("claims"), list) else []

        v_claims, v_summary = GroundingValidator.verify(
            request=req,
            answer_text=ans_text,
            raw_claims=raw_claims,
            evidence_list=clean_ev,
        )
        v_cits, cit_cov = CitationValidator.validate_and_resolve(
            claims=v_claims,
            answer_text=ans_text,
            evidence_list=clean_ev,
        )
        sub_ans, all_subs_ok = DecomposedQueryGenerator.reconcile_sub_answers(
            sub_questions=state["mapped_subquestions"],
            raw_sub_answers=parsed.get("sub_question_answers") if isinstance(parsed.get("sub_question_answers"), list) else None,
            valid_chunk_ids={e.chunk_id for e in clean_ev},
        )
        return {
            "parsed_payload": parsed,
            "answer_text": ans_text,
            "verified_claims": v_claims,
            "validation_summary": v_summary,
            "validated_citations": v_cits,
            "citation_coverage": cit_cov,
            "sub_question_answers": sub_ans,
            "_all_subs_ok": all_subs_ok,
        }

    async def finalize_node(self, state: Agent14GraphState) -> Dict[str, Any]:
        req = state["request"]
        trace_id = state["trace_id"]

        if state.get("security_blocked"):
            reg = prompt_registry.get("insufficient_evidence")
            resp = Agent14GenerateResponse(
                request_id=req.request_id,
                tenant_id=req.tenant_id,
                user_id=req.user_id,
                context_package_id=req.context_package_id,
                trace_id=trace_id,
                answer="Request blocked due to tenant or knowledge-base authorization validation failure.",
                status=GenerationStatus.SECURITY_BLOCKED,
                limitations=[state.get("security_message") or "Tenant authorization failed."],
                validation_results=ValidationSummary(safety_passed=False),
                prompt_version=reg.spec.version,
                prompt_hash=reg.prompt_hash,
                generation_metadata={"latency_ms": round((time.perf_counter() - state["start_ts"]) * 1000.0, 2)},
            )
            return {"output_response": resp, "final_status": GenerationStatus.SECURITY_BLOCKED}

        if state.get("should_abstain"):
            reg = prompt_registry.get("insufficient_evidence")
            reason = state.get("abstain_reason") or "Insufficient verified evidence was supplied."
            resp = Agent14GenerateResponse(
                request_id=req.request_id,
                tenant_id=req.tenant_id,
                user_id=req.user_id,
                context_package_id=req.context_package_id,
                trace_id=trace_id,
                answer=reason,
                status=GenerationStatus.INSUFFICIENT_EVIDENCE,
                limitations=[reason] + list(state.get("warnings") or []),
                validation_results=ValidationSummary(
                    grounding_passed=True,
                    citations_passed=True,
                    grounding_score=1.0,
                ),
                prompt_version=reg.spec.version,
                prompt_hash=reg.prompt_hash,
                generation_metadata={"latency_ms": round((time.perf_counter() - state["start_ts"]) * 1000.0, 2)},
            )
            return {"output_response": resp, "final_status": GenerationStatus.INSUFFICIENT_EVIDENCE}

        prov_resp = state.get("provider_response")
        parsed = state.get("parsed_payload")
        if parsed is None:
            # All approved providers failed OR invalid structured output after bounded repair -> controlled GENERATION_FAILED
            err_notes = list(state.get("provider_errors") or ["Structured output failed validation."])
            resp = Agent14GenerateResponse(
                request_id=req.request_id,
                tenant_id=req.tenant_id,
                user_id=req.user_id,
                context_package_id=req.context_package_id,
                trace_id=trace_id,
                answer="Answer generation failed across approved providers; unable to produce a verified response.",
                status=GenerationStatus.GENERATION_FAILED,
                limitations=err_notes,
                validation_results=ValidationSummary(),
                prompt_version=state.get("prompt_version", "v1.0.0"),
                prompt_hash=state.get("prompt_hash", ""),
                generation_metadata={
                    "provider_errors": err_notes,
                    "retries": state.get("retries_count", 0),
                    "latency_ms": round((time.perf_counter() - state["start_ts"]) * 1000.0, 2),
                },
            )
            return {"output_response": resp, "final_status": GenerationStatus.GENERATION_FAILED}

        claims = state["verified_claims"]
        val_sum = state["validation_summary"]
        v_cits = state["validated_citations"]
        sub_ans = state["sub_question_answers"]
        limitations = list(parsed.get("limitations") or []) + list(state.get("warnings") or [])

        # Remove unsupported/contradicted/numeric-mismatched claims or abstain when NONE remain supported
        supported_claims = [c for c in claims if c.grounding_status == ClaimGroundingStatus.SUPPORTED]
        if not val_sum.safety_passed:
            final_status = GenerationStatus.GENERATION_FAILED
            final_answer = "Generated output blocked by post-generation safety checks."
            limitations.extend(val_sum.safety_violations)
        elif not supported_claims:
            final_status = GenerationStatus.INSUFFICIENT_EVIDENCE
            if (
                str(parsed.get("status") or "").upper() == "INSUFFICIENT_EVIDENCE"
                and not val_sum.numerical_mismatches
                and (state.get("answer_text") or "").strip()
            ):
                final_answer = state["answer_text"]
            else:
                final_answer = "Insufficient verified supporting evidence for the generated claims; abstaining to avoid ungrounded statements."
                limitations.extend(val_sum.unsupported_claims + val_sum.numerical_mismatches)
        elif any(c.resolution_status == "UNRESOLVED" for c in req.conflicts):
            final_status = GenerationStatus.CONFLICTED
            final_answer = state["answer_text"]
        elif (
            len(supported_claims) < len(claims)
            or bool(state.get("missing_subquestions"))
            or req.evidence_status.upper() == "PARTIAL_GENERATION"
            or str(parsed.get("status") or "").upper() == "PARTIALLY_ANSWERED"
            or not val_sum.consistency_passed
        ):
            final_status = GenerationStatus.PARTIALLY_ANSWERED
            # Re-assemble answer strictly from supported claims when some claims had to be removed!
            if len(supported_claims) < len(claims):
                final_answer = " ".join(c.text for c in supported_claims)
                limitations.append("Unsupported or unverified claims were removed before returning this partial answer.")
            else:
                final_answer = state["answer_text"]
            limitations.extend(val_sum.unsupported_claims + val_sum.numerical_mismatches + val_sum.consistency_issues)
        else:
            final_status = GenerationStatus.ANSWERED
            final_answer = state["answer_text"]

        if prov_resp is not None and prov_resp.finish_reason == "length":
            limitations.append("Provider output reached max_output_tokens limit and may be incomplete.")
            if final_status == GenerationStatus.ANSWERED:
                final_status = GenerationStatus.PARTIALLY_ANSWERED

        model_meta = None
        if prov_resp is not None:
            model_meta = ProviderModelMetadata(
                provider=prov_resp.provider,
                model=prov_resp.model,
                temperature=state.get("temperature_used", 0.1),
                top_p=state.get("top_p_used", 0.95),
                max_output_tokens=state.get("max_output_tokens_used", 1024),
                input_tokens=prov_resp.token_usage.input_tokens,
                output_tokens=prov_resp.token_usage.output_tokens,
                total_tokens=prov_resp.token_usage.total_tokens,
                finish_reason=prov_resp.finish_reason,
                truncated=(prov_resp.finish_reason == "length"),
                latency_ms=prov_resp.latency_ms,
            )

        total_ms = round((time.perf_counter() - state["start_ts"]) * 1000.0, 2)
        resp = Agent14GenerateResponse(
            schema_version=settings.SCHEMA_VERSION,
            agent_id=settings.AGENT_ID,
            agent_version=settings.AGENT_VERSION,
            request_id=req.request_id,
            tenant_id=req.tenant_id,
            user_id=req.user_id,
            context_package_id=req.context_package_id,
            trace_id=trace_id,
            answer=final_answer,
            status=final_status,
            claims=claims,
            citations=[c for c in v_cits if c.is_valid],
            sub_question_answers=sub_ans,
            limitations=list(dict.fromkeys(str(x) for x in limitations if str(x).strip())),
            validation_results=val_sum,
            model_metadata=model_meta,
            prompt_version=state.get("prompt_version", "v1.0.0"),
            prompt_hash=state.get("prompt_hash", ""),
            generation_metadata={
                "strategy": state.get("strategy_profile"),
                "retries": state.get("retries_count", 0),
                "fallback_used": state.get("fallback_used", False),
                "repair_attempts": state.get("repair_attempt", 0),
                "latency_ms": total_ms,
                "extractive_fallback_used": prov_resp is None,
            },
        )
        return {"output_response": resp, "final_status": final_status}

    async def run(
        self,
        *,
        request: Agent14GenerateRequest,
        verified_tenant_id: Optional[str],
        trace_id: str,
    ) -> Agent14GraphState:
        """Executes conditional workflow with bounded 1-step regeneration on grounding/JSON errors."""
        state: Agent14GraphState = {
            "request": request,
            "verified_tenant_id": verified_tenant_id,
            "trace_id": trace_id,
            "start_ts": time.perf_counter(),
        }
        state.update(await self.validate_context_node(state))

        if state.get("security_blocked") or state.get("should_abstain"):
            state.update(await self.strategy_node(state))
            state.update(await self.finalize_node(state))
            return state

        state.update(await self.strategy_node(state))

        max_repairs = max(0, settings.MAX_REGENERATION_ATTEMPTS)
        for attempt in range(max_repairs + 1):
            state["repair_attempt"] = attempt
            state.update(await self.prompt_node(state))
            state.update(await self.llm_node(state))
            state.update(await self.parse_and_ground_node(state))

            parsed = state.get("parsed_payload")
            v_sum = state.get("validation_summary")
            prov_resp = state.get("provider_response")

            # Only attempt repair when a live provider returned bad JSON or grounding issues
            honest_insufficient = (
                isinstance(parsed, dict)
                and str(parsed.get("status") or "").upper() == "INSUFFICIENT_EVIDENCE"
                and not state.get("verified_claims")
                and v_sum is not None
                and not v_sum.unsupported_claims
                and not v_sum.numerical_mismatches
            )
            needs_repair = prov_resp is not None and not honest_insufficient and (
                parsed is None
                or (v_sum is not None and (not v_sum.grounding_passed or not v_sum.citations_passed))
            )
            if not needs_repair or attempt >= max_repairs:
                break

            issues = (
                list(v_sum.unsupported_claims) + list(v_sum.numerical_mismatches)
                if v_sum is not None
                else ["Output must be valid JSON matching the required schema."]
            )
            state["repair_hint"] = (
                "Previous output failed strict verification: "
                + "; ".join(issues[:4])
                + ". Regenerate citing ONLY verified chunk_ids with exact numbers."
            )

        state.update(await self.finalize_node(state))
        return state
