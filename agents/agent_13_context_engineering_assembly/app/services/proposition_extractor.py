"""Section 15: Condition-Preserving Proposition Extractor."""
import re
from typing import List

from agents.agent_13_context_engineering_assembly.app.schemas.context_schema import (
    PropositionRecord,
    WorkingEvidence,
)

_COMPOUND_AND_RE = re.compile(r"\s+\band\b\s+", re.IGNORECASE)
_CLAUSE_PREFIX_RE = re.compile(
    r"\b(?:after\s+[^,.;]+|if\s+[^,.;]+|when\s+[^,.;]+|except\s+[^,.;]+|unless\s+[^,.;]+|subject\s+to\s+[^,.;]+)\b",
    re.IGNORECASE,
)


class PropositionExtractor:
    """Decomposes multi-fact sentences into atomic traceable propositions while retaining conditions & provenance."""

    @staticmethod
    def extract(evidence: List[WorkingEvidence], *, max_per_chunk: int = 6) -> List[PropositionRecord]:
        propositions: List[PropositionRecord] = []
        seq = 100

        for item in evidence:
            text = item.assembled_text or ""
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.strip()) >= 12]
            chunk_prop_count = 0

            for sent in sentences:
                if chunk_prop_count >= max_per_chunk:
                    break
                conds = [m.group(0).strip() for m in _CLAUSE_PREFIX_RE.finditer(sent)]
                parts = [p.strip(" .;") for p in _COMPOUND_AND_RE.split(sent) if len(p.strip()) >= 10]
                if not parts:
                    parts = [sent]

                # Inherit sentence subject prefix cleanly when splitting compound predicates
                lead_tokens = sent.split()[:3]
                subj_guess = " ".join(lead_tokens).strip(",.;:") if lead_tokens else "Policy"

                for p_idx, clause in enumerate(parts):
                    if chunk_prop_count >= max_per_chunk:
                        break
                    seq += 1
                    chunk_prop_count += 1
                    clause_text = clause
                    if p_idx > 0 and not re.match(r"^(?:employees?|staff|company|it|they|users?|customers?|members?|the\s)", clause, re.IGNORECASE):
                        clause_text = f"{subj_guess}: {clause}"

                    propositions.append(
                        PropositionRecord(
                            proposition_id=f"PROP-{seq}",
                            original_sentence=sent,
                            subject=subj_guess,
                            predicate="states",
                            object_value=clause_text,
                            conditions=conds,
                            scope=item.jurisdiction or item.department,
                            effective_date=item.effective_from,
                            source_chunk_id=item.chunk_id,
                            document_id=item.document_id,
                            document_version=item.document_version,
                            page_number=item.page_start,
                            char_start=item.char_start,
                            char_end=item.char_end,
                        )
                    )

        return propositions
