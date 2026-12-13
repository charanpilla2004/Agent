"""Section 9: Structural Rule-Exception, Precondition & Limitation Detection Service."""
import re
from typing import List, Tuple

from agents.agent_13_context_engineering_assembly.app.schemas.context_schema import (
    ExceptionRelationRecord,
    WorkingEvidence,
)

_EXCEPTION_CUES: List[Tuple[str, str, re.Pattern[str]]] = [
    ("EXCEPTION_TO", "except", re.compile(r"\bexcept\s+(?:when|for|where|in\s+case\s+of|that)\b", re.IGNORECASE)),
    ("EXCEPTION_TO", "unless", re.compile(r"\bunless\b", re.IGNORECASE)),
    ("LIMITATION_ON", "however", re.compile(r"\bhowever[,:]?\s", re.IGNORECASE)),
    ("EXCEPTION_TO", "notwithstanding", re.compile(r"\bnotwithstanding\b", re.IGNORECASE)),
    ("PRECONDITION_FOR", "subject_to", re.compile(r"\bsubject\s+to\b", re.IGNORECASE)),
    ("PRECONDITION_FOR", "provided_that", re.compile(r"\bprovided\s+that\b", re.IGNORECASE)),
    ("PRECONDITION_FOR", "only_if", re.compile(r"\bonly\s+(?:if|when)\b", re.IGNORECASE)),
    ("EXEMPTION_FOR", "does_not_apply", re.compile(r"\b(?:does|do)\s+not\s+apply\b|\bexempt\s+from\b|\bexemption\b", re.IGNORECASE)),
    ("EXCEPTION_TO", "in_the_event_of", re.compile(r"\bin\s+the\s+event\s+of\b", re.IGNORECASE)),
]


class ExceptionDetectionService:
    """Identifies exceptions, preconditions & scope limits and protects linked evidence from pruning."""

    @staticmethod
    def detect(evidence: List[WorkingEvidence]) -> Tuple[List[WorkingEvidence], List[ExceptionRelationRecord]]:
        relations: List[ExceptionRelationRecord] = []
        updated: List[WorkingEvidence] = []
        rule_counter = 100
        exc_counter = 100

        for item in evidence:
            text = item.assembled_text or ""
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
            item_exc_ids: List[str] = list(item.exception_ids)

            for s_idx, sent in enumerate(sentences):
                for rel_type, cue_name, pat in _EXCEPTION_CUES:
                    m = pat.search(sent)
                    if not m:
                        continue
                    rule_counter += 1
                    exc_counter += 1
                    rid = f"RULE-{rule_counter}"
                    eid = f"EXC-{exc_counter}"
                    cond_fragment = sent[m.start() : min(len(sent), m.start() + 140)].strip()
                    src_chunks = [item.chunk_id]
                    if s_idx > 0 and item.parent_chunk_id:
                        src_chunks.append(item.parent_chunk_id)
                    relations.append(
                        ExceptionRelationRecord(
                            rule_id=rid,
                            exception_id=eid,
                            relationship=rel_type,
                            condition=cond_fragment,
                            cue_phrase=cue_name,
                            source_chunk_ids=src_chunks,
                        )
                    )
                    item_exc_ids.append(eid)
                    break

            if item_exc_ids:
                updated.append(
                    item.model_copy(
                        update={
                            "has_exception": True,
                            "is_protected": True,
                            "exception_ids": list(dict.fromkeys(item_exc_ids)),
                        }
                    )
                )
            else:
                updated.append(item)

        return updated, relations
