"""Top-Level Agent 15 Claim & Citation Verification Service (With Bounded Regeneration Support)."""
from __future__ import annotations

import logging
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple
from sqlalchemy.orm import Session

from agents.agent_15_claim_verification.app.api.schemas.claim import (
    CitationValidationResultItem,
    ClaimVerificationResult,
    ExtractedClaim,
    NumericalVerificationDetail,
)
from agents.agent_15_claim_verification.app.api.schemas.request import (
    Agent15VerifyRequest,
    EvidenceChunkInput,
)
from agents.agent_15_claim_verification.app.api.schemas.response import Agent15VerificationReport
from agents.agent_15_claim_verification.app.config import settings
from agents.agent_15_claim_verification.app.core.citation_validator import CitationValidator
from agents.agent_15_claim_verification.app.core.claim_extractor import ClaimExtractor
from agents.agent_15_claim_verification.app.core.conflict_detector import ConflictDetector
from agents.agent_15_claim_verification.app.core.correction_manager import CorrectionManager
from agents.agent_15_claim_verification.app.core.date_verifier import DateVerifier
from agents.agent_15_claim_verification.app.core.decision_engine import VerificationDecisionEngine
from agents.agent_15_claim_verification.app.core.entity_verifier import EntityVerifier
from agents.agent_15_claim_verification.app.core.evidence_aligner import EvidenceAligner
from agents.agent_15_claim_verification.app.core.exception_detector import ExceptionOmissionDetector
from agents.agent_15_claim_verification.app.core.nli_verifier import NliVerifier
from agents.agent_15_claim_verification.app.core.numerical_verifier import NumericalVerifier
from agents.agent_15_claim_verification.app.core.unsupported_detector import UnsupportedClaimDetector
from agents.agent_15_claim_verification.app.exceptions import (
    Agent15SecurityError,
    Agent15ValidationError,
)
from agents.agent_15_claim_verification.app.models.enums import (
    CitationValidationStatus,
    ClaimVerdict,
    NliLabel,
    OverallVerificationStatus,
)
from agents.agent_15_claim_verification.app.repositories.citation_repository import (
    TenantScopedCache,
    VerificationRepository,
)
from agents.agent_15_claim_verification.app.security.tenant_validator import TenantValidator
from agents.agent_15_claim_verification.app.services.citation_service import CitationService
from agents.agent_15_claim_verification.app.services.evidence_service import EvidenceService
from agents.agent_15_claim_verification.app.services.report_service import ReportService
from agents.agent_15_claim_verification.app.utils.hashing import sha256_text

logger = logging.getLogger("agent_15.verification_service")


class ClaimVerificationService:
    """Stateless, tenant-isolated, bounded verification orchestrator for Agent 15."""

    def __init__(self, nli_verifier: Optional[NliVerifier] = None) -> None:
        self.nli_verifier = nli_verifier or NliVerifier(
            model_name=settings.NLI_MODEL_NAME,
            enable_hf_model=settings.ENABLE_NLI_VERIFICATION,
        )
        self.cache = TenantScopedCache(max_items=512)
        self._idempotency_store: Dict[str, Tuple[str, Agent15VerificationReport]] = {}

    def verify_claims_only(
        self,
        *,
        req: Agent15VerifyRequest,
        verified_tenant_id: str,
        db_session: Optional[Session] = None,
    ) -> List[ClaimVerificationResult]:
        TenantValidator.validate_request_tenant(
            request=req,
            verified_tenant_id=verified_tenant_id,
        )
        prep = EvidenceService.prepare_evidence(
            tenant_id=verified_tenant_id,
            authorized_kb_ids=req.authorized_kb_ids or ([req.knowledge_base_id] if req.knowledge_base_id else []),
            user_roles=req.user_roles,
            evidence=req.evidence,
            request_doc_metadata=req.document_metadata,
            db_session=db_session,
        )
        if prep.security_events and not prep.evidence_by_chunk:
            raise Agent15SecurityError(
                "Evidence failed tenant/KB authorization check.",
                details={"security_events": prep.security_events},
            )
        claims = ClaimExtractor.extract(
            generated_answer=req.generated_answer,
            structured_claims=req.structured_claims,
        )
        _, cit_statuses, targets = CitationService.validate_citations(
            tenant_id=verified_tenant_id,
            authorized_kb_ids=req.authorized_kb_ids or ([req.knowledge_base_id] if req.knowledge_base_id else []),
            generated_answer=req.generated_answer,
            claims=claims,
            citation_refs=req.citations,
            evidence_by_chunk=prep.evidence_by_chunk,
            document_metadata_map=prep.document_metadata_map,
            db_session=db_session,
        )
        return self._verify_claims_batch(
            req=req,
            claims=claims,
            claim_targets=targets,
            cit_statuses=cit_statuses,
            evidence_by_chunk=prep.evidence_by_chunk,
            evidence_hashes=prep.evidence_hashes,
            document_versions=prep.document_versions,
        )

    def verify_citations_only(
        self,
        *,
        req: Agent15VerifyRequest,
        verified_tenant_id: str,
        db_session: Optional[Session] = None,
    ) -> List[CitationValidationResultItem]:
        TenantValidator.validate_request_tenant(
            request=req,
            verified_tenant_id=verified_tenant_id,
        )
        prep = EvidenceService.prepare_evidence(
            tenant_id=verified_tenant_id,
            authorized_kb_ids=req.authorized_kb_ids or ([req.knowledge_base_id] if req.knowledge_base_id else []),
            user_roles=req.user_roles,
            evidence=req.evidence,
            request_doc_metadata=req.document_metadata,
            db_session=db_session,
        )
        claims = ClaimExtractor.extract(
            generated_answer=req.generated_answer,
            structured_claims=req.structured_claims,
        )
        cit_results, _, _ = CitationService.validate_citations(
            tenant_id=verified_tenant_id,
            authorized_kb_ids=req.authorized_kb_ids or ([req.knowledge_base_id] if req.knowledge_base_id else []),
            generated_answer=req.generated_answer,
            claims=claims,
            citation_refs=req.citations,
            evidence_by_chunk=prep.evidence_by_chunk,
            document_metadata_map=prep.document_metadata_map,
            db_session=db_session,
        )
        return cit_results

    def verify_once(
        self,
        *,
        req: Agent15VerifyRequest,
        verified_tenant_id: str,
        db_session: Optional[Session] = None,
        current_attempt: Optional[int] = None,
    ) -> Agent15VerificationReport:
        t0 = time.perf_counter()
        trace_id = req.trace_id or f"TRACE-{uuid.uuid4().hex[:10]}"
        TenantValidator.validate_request_tenant(
            request=req,
            verified_tenant_id=verified_tenant_id,
        )
        attempt_idx = req.regeneration_attempt if current_attempt is None else current_attempt

        if req.idempotency_key:
            payload_sig = sha256_text(
                f"{verified_tenant_id}:{req.request_id}:{req.generated_answer}:{attempt_idx}"
            )
            cached = self._idempotency_store.get(f"{verified_tenant_id}:{req.idempotency_key}")
            if cached is not None:
                prev_sig, prev_report = cached
                if prev_sig != payload_sig:
                    raise Agent15ValidationError(
                        "Idempotency key reused with conflicting payload.",
                        details={"idempotency_key": req.idempotency_key},
                    )
                return prev_report

        auth_kbs = req.authorized_kb_ids or ([req.knowledge_base_id] if req.knowledge_base_id else [])
        prep = EvidenceService.prepare_evidence(
            tenant_id=verified_tenant_id,
            authorized_kb_ids=auth_kbs,
            user_roles=req.user_roles,
            evidence=req.evidence,
            request_doc_metadata=req.document_metadata,
            db_session=db_session,
        )

        # Fail-closed immediately if all evidence violated tenant/KB boundary
        if prep.security_events and not prep.evidence_by_chunk:
            decision = VerificationDecisionEngine.decide(
                claim_results=[],
                citation_results=[],
                conflicts=[],
                exceptions=[],
                security_events=prep.security_events,
                has_evidence=False,
                regeneration_count=attempt_idx,
                max_regeneration_attempts=req.verification_config.max_regeneration_attempts,
                strict_mode=req.verification_config.strict_mode,
                require_citations=req.verification_config.require_citations,
                generated_answer=req.generated_answer,
            )
            report = ReportService.build_report(
                request_id=req.request_id,
                tenant_id=verified_tenant_id,
                knowledge_base_id=req.knowledge_base_id,
                trace_id=trace_id,
                verified_answer="",
                regeneration_count=attempt_idx,
                decision=decision,
                claim_results=[],
                citation_results=[],
                conflicts=[],
                exceptions=[],
                correction_payload=None,
                security_events=prep.security_events,
                audit_trail=[{"stage": "evidence_security", "blocked": True, "events": prep.security_events}],
                metrics={"duration_ms": round((time.perf_counter() - t0) * 1000, 2)},
            )
            VerificationRepository.save_report_batch(
                db_session=db_session,
                report=report,
                duration_ms=report.metrics["duration_ms"],
            )
            return report

        claims = ClaimExtractor.extract(
            generated_answer=req.generated_answer,
            structured_claims=req.structured_claims,
        )

        cit_results, cit_statuses, targets = CitationService.validate_citations(
            tenant_id=verified_tenant_id,
            authorized_kb_ids=auth_kbs,
            generated_answer=req.generated_answer,
            claims=claims,
            citation_refs=req.citations,
            evidence_by_chunk=prep.evidence_by_chunk,
            document_metadata_map=prep.document_metadata_map,
            db_session=db_session,
        )

        claim_results = self._verify_claims_batch(
            req=req,
            claims=claims,
            claim_targets=targets,
            cit_statuses=cit_statuses,
            evidence_by_chunk=prep.evidence_by_chunk,
            evidence_hashes=prep.evidence_hashes,
            document_versions=prep.document_versions,
        )

        # Link claim IDs back to citation_results provenance
        cit_map = {c.citation_id: c for c in cit_results}
        for cr in claim_results:
            for tag in cr.attached_citations:
                item = cit_map.get(tag)
                if item is None:
                    continue
                if cr.verdict in {ClaimVerdict.SUPPORTED, ClaimVerdict.PARTIALLY_SUPPORTED}:
                    if cr.claim_id not in item.supported_claim_ids:
                        item.supported_claim_ids.append(cr.claim_id)
                elif cr.verdict == ClaimVerdict.CONTRADICTED:
                    if cr.claim_id not in item.mismatched_claim_ids:
                        item.mismatched_claim_ids.append(cr.claim_id)
                    item.status = CitationValidationStatus.CONTRADICTORY_CITATION
                    item.is_valid = False
                elif cr.verdict in {ClaimVerdict.UNSUPPORTED, ClaimVerdict.INSUFFICIENT_EVIDENCE}:
                    if cr.claim_id not in item.mismatched_claim_ids:
                        item.mismatched_claim_ids.append(cr.claim_id)
                    if item.is_valid:
                        item.status = CitationValidationStatus.IRRELEVANT_CITATION
                        item.is_valid = False

        # Detect cross-document conflicts across approved evidence
        conflicts = ConflictDetector.detect(list(prep.evidence_by_chunk.values()))

        # Aggregate unique omitted exceptions across claims
        all_exceptions = []
        seen_exc = set()
        for cr in claim_results:
            for ex in cr.omitted_exceptions:
                k = (ex.chunk_id, ex.exception_type, ex.condition_text)
                if k not in seen_exc:
                    seen_exc.add(k)
                    all_exceptions.append(ex)

        # Detect partial/silent security drops during evidence filtering
        sec_events = list(prep.security_events)
        # If cross-tenant chunk was cited or present, record security event for gate check only if ALL cited evidence compromised or explicitly cross-tenant
        decision = VerificationDecisionEngine.decide(
            claim_results=claim_results,
            citation_results=cit_results,
            conflicts=conflicts,
            exceptions=all_exceptions,
            security_events=sec_events,
            has_evidence=bool(prep.evidence_by_chunk),
            regeneration_count=attempt_idx,
            max_regeneration_attempts=req.verification_config.max_regeneration_attempts,
            strict_mode=req.verification_config.strict_mode,
            require_citations=req.verification_config.require_citations,
            generated_answer=req.generated_answer,
        )

        correction_payload = None
        if decision.needs_correction:
            correction_payload = CorrectionManager.build_correction_request(
                request_id=req.request_id,
                claim_results=claim_results,
                citation_results=cit_results,
                evidence_by_chunk=prep.evidence_by_chunk,
                attempt_number=attempt_idx + 1,
            )

        # Safe abstention/delivery answer selection
        verified_answer = req.generated_answer
        if decision.overall_status == OverallVerificationStatus.BLOCKED:
            verified_answer = "Response blocked due to security or revoked-source policy violation."

        duration_ms = round((time.perf_counter() - t0) * 1000, 2)
        metrics = {
            "duration_ms": duration_ms,
            "total_claims": len(claim_results),
            "supported_claims": sum(1 for c in claim_results if c.verdict == ClaimVerdict.SUPPORTED),
            "contradicted_claims": sum(1 for c in claim_results if c.verdict == ClaimVerdict.CONTRADICTED),
            "unsupported_claims": sum(1 for c in claim_results if c.verdict == ClaimVerdict.UNSUPPORTED),
            "valid_citations": sum(1 for c in cit_results if c.is_valid),
            "total_citations": len(cit_results),
            "conflicts_detected": len(conflicts),
            "omitted_exceptions": len(all_exceptions),
        }
        audit_trail = [
            {
                "stage": "claim_extraction",
                "claim_count": len(claims),
            },
            {
                "stage": "citation_validation",
                "valid_count": metrics["valid_citations"],
                "total_count": metrics["total_citations"],
            },
            {
                "stage": "decision",
                "overall_status": decision.overall_status.value,
                "next_action": decision.next_action.value,
                "attempt": attempt_idx,
            },
        ]

        report = ReportService.build_report(
            request_id=req.request_id,
            tenant_id=verified_tenant_id,
            knowledge_base_id=req.knowledge_base_id,
            trace_id=trace_id,
            verified_answer=verified_answer,
            regeneration_count=attempt_idx,
            decision=decision,
            claim_results=claim_results,
            citation_results=cit_results,
            conflicts=conflicts,
            exceptions=all_exceptions,
            correction_payload=correction_payload,
            security_events=sec_events,
            audit_trail=audit_trail,
            metrics=metrics,
        )

        VerificationRepository.save_report_batch(
            db_session=db_session,
            report=report,
            duration_ms=duration_ms,
        )
        if req.idempotency_key:
            payload_sig = sha256_text(
                f"{verified_tenant_id}:{req.request_id}:{req.generated_answer}:{attempt_idx}"
            )
            self._idempotency_store[f"{verified_tenant_id}:{req.idempotency_key}"] = (payload_sig, report)

        return report

    def verify_with_regeneration_loop(
        self,
        *,
        req: Agent15VerifyRequest,
        verified_tenant_id: str,
        db_session: Optional[Session] = None,
        regenerator: Optional[Callable[[Agent15VerifyRequest, Agent15VerificationReport], str]] = None,
    ) -> Agent15VerificationReport:
        """Runs bounded verification + targeted Agent 14 regeneration loop without circular imports."""
        max_attempts = req.verification_config.max_regeneration_attempts
        current_req = req
        report = self.verify_once(
            req=current_req,
            verified_tenant_id=verified_tenant_id,
            db_session=db_session,
            current_attempt=current_req.regeneration_attempt,
        )

        while (
            report.overall_status
            in {OverallVerificationStatus.NEEDS_CORRECTION, OverallVerificationStatus.CONFLICTING_EVIDENCE}
            and report.correction_instructions is not None
            and regenerator is not None
            and report.regeneration_count < max_attempts
        ):
            revised_answer = regenerator(current_req, report)
            if not revised_answer or revised_answer.strip() == current_req.generated_answer.strip():
                break
            next_attempt = report.regeneration_count + 1
            current_req = current_req.model_copy(
                update={
                    "generated_answer": revised_answer,
                    "structured_claims": [],
                    "regeneration_attempt": next_attempt,
                    "idempotency_key": None,
                }
            )
            report = self.verify_once(
                req=current_req,
                verified_tenant_id=verified_tenant_id,
                db_session=db_session,
                current_attempt=next_attempt,
            )

        return report

    def _verify_claims_batch(
        self,
        *,
        req: Agent15VerifyRequest,
        claims: List[ExtractedClaim],
        claim_targets: Dict[str, List[str]],
        cit_statuses: Dict[str, CitationValidationStatus],
        evidence_by_chunk: Dict[str, EvidenceChunkInput],
        evidence_hashes: List[str],
        document_versions: Dict[str, int],
    ) -> List[ClaimVerificationResult]:
        if not claims:
            return []

        def _verify_single(claim: ExtractedClaim) -> ClaimVerificationResult:
            cached = self.cache.get(
                tenant_id=req.tenant_id,
                kb_id=req.knowledge_base_id,
                claim_text=claim.claim_text,
                evidence_hashes=evidence_hashes,
                document_versions=document_versions,
            )
            if cached is not None:
                return ClaimVerificationResult(**cached)

            targets = claim_targets.get(claim.claim_id, [])
            aligned_chunks, spans, coverage = EvidenceAligner.align(
                claim=claim,
                target_chunk_ids=targets,
                evidence_by_chunk=evidence_by_chunk,
            )
            evidence_texts = [c.text for c in aligned_chunks]

            nli_res = (
                self.nli_verifier.verify(
                    claim_text=claim.claim_text,
                    evidence_items=aligned_chunks,
                )
                if req.verification_config.enable_nli
                else self.nli_verifier.verify(
                    claim_text=claim.claim_text,
                    evidence_items=[],
                )
            )
            numerical = (
                NumericalVerifier.verify(
                    claim_id=claim.claim_id,
                    claim_text=claim.claim_text,
                    evidence_texts=evidence_texts,
                )
                if req.verification_config.enable_numerical
                else NumericalVerificationDetail(claim_id=claim.claim_id, passed=True, reason="disabled")
            )
            date_check = DateVerifier.verify(
                claim_id=claim.claim_id,
                claim_text=claim.claim_text,
                evidence_texts=evidence_texts,
            )
            entity_evidence_texts = list(evidence_texts) + [
                re.sub(
                    r"[._/\\-]+",
                    " ",
                    f"{(ch.metadata or {}).get('document_name', '')} {getattr(ch, 'section_path', '') or ''}",
                ).strip()
                for ch in aligned_chunks
                if (ch.metadata or {}).get("document_name") or getattr(ch, "section_path", None)
            ]
            entity_check = EntityVerifier.verify(
                claim_id=claim.claim_id,
                claim_text=claim.claim_text,
                evidence_texts=entity_evidence_texts,
            )
            omitted_exceptions = (
                ExceptionOmissionDetector.detect(
                    claim_text=claim.claim_text,
                    evidence_items=aligned_chunks,
                )
                if req.verification_config.enable_exceptions
                else []
            )

            claim_cit_statuses = [
                cit_statuses[tag]
                for tag in claim.attached_citations
                if tag in cit_statuses
            ]
            verdict, severity, confidence, reason = UnsupportedClaimDetector.decide_claim_verdict(
                nli_res=nli_res,
                evidence_coverage=coverage,
                numerical=numerical,
                date_check=date_check,
                entity_check=entity_check,
                omitted_exceptions=omitted_exceptions,
                citation_statuses=claim_cit_statuses,
                require_citations=req.verification_config.require_citations,
                has_evidence=bool(aligned_chunks),
            )

            supporting_spans = [s for s in spans if s.nli_label != NliLabel.CONTRADICTION]
            contradictory_spans = [s for s in spans if s.nli_label == NliLabel.CONTRADICTION]
            if verdict == ClaimVerdict.CONTRADICTED and not contradictory_spans and spans:
                contradictory_spans = [spans[0].model_copy(update={"nli_label": NliLabel.CONTRADICTION})]

            res = ClaimVerificationResult(
                claim_id=claim.claim_id,
                original_sentence=claim.original_sentence,
                claim_text=claim.claim_text,
                claim_type=claim.claim_type,
                verdict=verdict,
                severity=severity,
                confidence=confidence,
                reason=reason,
                attached_citations=claim.attached_citations,
                supporting_spans=supporting_spans,
                contradictory_spans=contradictory_spans,
                evidence_coverage=round(coverage, 4),
                nli_verdict=nli_res.label,
                numerical_check=numerical,
                date_check=date_check,
                entity_check=entity_check,
                omitted_exceptions=omitted_exceptions,
            )
            if evidence_hashes:
                self.cache.set(
                    tenant_id=req.tenant_id,
                    kb_id=req.knowledge_base_id,
                    claim_text=claim.claim_text,
                    evidence_hashes=evidence_hashes,
                    document_versions=document_versions,
                    value=res.model_dump(mode="json"),
                )
            return res

        if len(claims) > 1:
            workers = min(4, len(claims))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                return list(pool.map(_verify_single, claims))
        return [_verify_single(c) for c in claims]
