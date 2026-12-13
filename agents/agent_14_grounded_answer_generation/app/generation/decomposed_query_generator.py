"""Decomposed Question Evidence Mapper, Dependency Checker & Coverage Evaluator."""
from typing import Dict, List, Tuple

from agents.agent_14_grounded_answer_generation.app.models.request_models import (
    Agent14GenerateRequest,
    ContextEvidenceItemInput,
    DecomposedSubQuestionInput,
)
from agents.agent_14_grounded_answer_generation.app.models.response_models import SubQuestionAnswerRecord


class DecomposedQueryGenerator:
    """Ensures sub-question coverage & dependency integrity so partial answers aren't reported as complete."""

    @staticmethod
    def map_subquestions(
        request: Agent14GenerateRequest,
        evidence: List[ContextEvidenceItemInput],
    ) -> Tuple[List[DecomposedSubQuestionInput], List[str]]:
        missing_subs: List[str] = []
        valid_ids = {e.chunk_id for e in evidence}
        mapped: List[DecomposedSubQuestionInput] = []

        for sq in request.sub_questions:
            assigned = [cid for cid in sq.assigned_chunk_ids if cid in valid_ids]
            if not assigned:
                # Try component matching from evidence supported_components
                assigned = [e.chunk_id for e in evidence if sq.subquestion_id in e.supported_components]
            if not assigned and sq.criticality in ("required", "critical", "conditional"):
                missing_subs.append(sq.subquestion_id)
            mapped.append(sq.model_copy(update={"assigned_chunk_ids": assigned}))

        return mapped, missing_subs

    @staticmethod
    def reconcile_sub_answers(
        *,
        sub_questions: List[DecomposedSubQuestionInput],
        raw_sub_answers: List[Dict] | None,
        valid_chunk_ids: set[str],
    ) -> Tuple[List[SubQuestionAnswerRecord], bool]:
        by_id: Dict[str, Dict] = {}
        for item in raw_sub_answers or []:
            if isinstance(item, dict) and item.get("subquestion_id"):
                by_id[str(item["subquestion_id"])] = item

        records: List[SubQuestionAnswerRecord] = []
        all_answered = True
        for sq in sub_questions:
            raw = by_id.get(sq.subquestion_id)
            if raw and str(raw.get("answer") or "").strip():
                cits = [str(c) for c in (raw.get("citations") or []) if str(c) in valid_chunk_ids]
                stat = str(raw.get("status") or ("ANSWERED" if cits else "INSUFFICIENT")).upper()
                if stat != "ANSWERED" or not sq.assigned_chunk_ids:
                    all_answered = False
                records.append(
                    SubQuestionAnswerRecord(
                        subquestion_id=sq.subquestion_id,
                        question_text=sq.question_text,
                        answer=str(raw["answer"]).strip(),
                        citations=cits,
                        status=stat,
                    )
                )
            else:
                all_answered = False
                records.append(
                    SubQuestionAnswerRecord(
                        subquestion_id=sq.subquestion_id,
                        question_text=sq.question_text,
                        answer="Insufficient verified evidence to answer this sub-question.",
                        citations=[],
                        status="INSUFFICIENT",
                    )
                )

        return records, all_answered
