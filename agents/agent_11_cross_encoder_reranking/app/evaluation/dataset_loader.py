"""Labeled Reranking Evaluation Dataset Loader for Agent 11."""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Set

from agents.agent_11_cross_encoder_reranking.app.schemas.input_schema import RerankCandidateInput


@dataclass
class LabeledRerankCase:
    case_id: str
    tenant_id: str
    original_query: str
    candidates: List[RerankCandidateInput]
    relevant_chunk_ids: Set[str]


class EvaluationDatasetLoader:
    """Loads fixed labeled JSON/JSONL evaluation datasets without hardcoding scores."""

    @staticmethod
    def from_json_file(path: Path) -> List[LabeledRerankCase]:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        cases: List[LabeledRerankCase] = []
        for idx, item in enumerate(raw):
            cands = [RerankCandidateInput(**c) for c in item["candidates"]]
            cases.append(
                LabeledRerankCase(
                    case_id=str(item.get("case_id") or f"CASE-{idx}"),
                    tenant_id=str(item["tenant_id"]),
                    original_query=str(item["original_query"]),
                    candidates=cands,
                    relevant_chunk_ids=set(item["relevant_chunk_ids"]),
                )
            )
        return cases
