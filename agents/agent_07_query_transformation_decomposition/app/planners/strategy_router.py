"""Section 10: Metadata-Driven Transformation Strategy Router."""
import re
from typing import List

from agents.agent_07_query_transformation_decomposition.app.core.constants import (
    QueryComplexityLevel,
    TechniqueState,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.input_schema import (
    Agent7TransformRequest,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.query_analysis_schema import (
    QueryAnalysisBundle,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.query_plan_schema import (
    StrategyRoutingPlan,
    TechniqueRoutingDecision,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.transformation_schema import (
    FollowUpResolutionResult,
)


class TransformationStrategyRouter:
    """Decides selectively which transformation techniques run based on metadata + runtime analysis."""

    @staticmethod
    def route(
        *,
        request: Agent7TransformRequest,
        analysis: QueryAnalysisBundle,
        followup: FollowUpResolutionResult,
    ) -> StrategyRoutingPlan:
        meta = request.classification_metadata
        prefs = request.retrieval_preferences
        cfg = request.transformation_config
        conflict_notes: List[str] = []

        if analysis.complexity.upstream_conflict_detected and analysis.complexity.conflict_resolution_note:
            conflict_notes.append(analysis.complexity.conflict_resolution_note)

        # Follow-up resolution
        fu_dec = TechniqueRoutingDecision(
            technique="followup_resolution",
            state=TechniqueState.EXECUTED if followup.was_follow_up else TechniqueState.SKIPPED,
            reason="Follow-up coreference resolved from conversation context." if followup.was_follow_up else "Standalone query.",
        )

        # Rewriting (enabled for non-trivial queries, long/typo queries, or follow-ups)
        need_rewrite = bool(
            cfg.enable_rewriting
            and (
                followup.was_follow_up
                or analysis.complexity.level != QueryComplexityLevel.SIMPLE
                or len(request.original_query.split()) <= 8
            )
        )
        rw_dec = TechniqueRoutingDecision(
            technique="rewriting",
            state=TechniqueState.ENABLED if need_rewrite else TechniqueState.SKIPPED,
            reason="Normalizes phrasing while preserving entities and constraints." if need_rewrite else "Disabled or unnecessary.",
        )

        # Query expansion (useful when lexical/hybrid mode is active, domain terminology exists, or counting/listing/comparison)
        is_agg_or_list = bool(
            re.search(
                r"\b(?:how\s+many|count(?:\s+of)?|list\s+all|all\s+(?:the\s+)?(?:technologies|skills|features|projects|tools)|compare|comparison)\b",
                request.original_query,
                re.IGNORECASE,
            )
        )
        need_expand = bool(
            cfg.enable_expansion
            and prefs.mode in {"Hybrid", "Sparse", "Lexical"}
            and (bool(analysis.keywords.domain_terms or analysis.keywords.acronyms) or is_agg_or_list)
        )
        ex_dec = TechniqueRoutingDecision(
            technique="expansion",
            state=TechniqueState.ENABLED if need_expand else TechniqueState.SKIPPED,
            reason="Domain terminology or aggregation/comparison recall required." if need_expand else "No domain synonyms needed.",
        )

        # Question decomposition: strictly respect metadata flag UNLESS runtime detected unflagged complex comparison
        decomp_req = meta.decomposition_required
        if not decomp_req and analysis.complexity.level == QueryComplexityLevel.COMPLEX:
            # Explicit conflict policy: log conflict when metadata=false vs runtime=complex, promote ONLY if multi-entity comparison
            if meta.intent.lower() == "comparison" or analysis.intent.primary_intent.value == "COMPARATIVE":
                decomp_req = True
                conflict_notes.append(
                    "Conflict policy: upstream decomposition_required=false overridden because comparative complex structure was detected."
                )

        if not cfg.enable_decomposition:
            dec_state, dec_reason = TechniqueState.SKIPPED, "Disabled in transformation_config."
        elif decomp_req:
            dec_state, dec_reason = TechniqueState.REQUIRED, "Decomposing multi-part/comparative query into atomic subquestions."
        else:
            dec_state, dec_reason = TechniqueState.SKIPPED, "decomposition_required=false; keeping atomic structure."
        dec_dec = TechniqueRoutingDecision(technique="decomposition", state=dec_state, reason=dec_reason)

        # Multi-hop planning
        need_hop = bool(
            cfg.enable_multi_hop
            and (
                meta.multi_hop_required is True
                or analysis.complexity.level == QueryComplexityLevel.MULTI_HOP
            )
        )
        hop_dec = TechniqueRoutingDecision(
            technique="multi_hop",
            state=TechniqueState.REQUIRED if need_hop else TechniqueState.SKIPPED,
            reason="Multi-hop dependency chain detected." if need_hop else "No sequential hop dependencies detected.",
        )

        # RAG Fusion / Multi-query generation
        if not cfg.enable_multi_query:
            mq_state, mq_reason = TechniqueState.SKIPPED, "Disabled in transformation_config."
            rf_state = TechniqueState.SKIPPED
        elif meta.rag_fusion_required or analysis.complexity.level in {QueryComplexityLevel.COMPOUND, QueryComplexityLevel.COMPLEX}:
            mq_state, mq_reason = TechniqueState.REQUIRED, "Generating diverse dense/sparse queries for RAG Fusion."
            rf_state = TechniqueState.REQUIRED if meta.rag_fusion_required else TechniqueState.ELIGIBLE
        else:
            mq_state, mq_reason = TechniqueState.SKIPPED, "Single direct query suffices."
            rf_state = TechniqueState.SKIPPED

        mq_dec = TechniqueRoutingDecision(technique="multi_query", state=mq_state, reason=mq_reason)
        rf_dec = TechniqueRoutingDecision(
            technique="rag_fusion_prep",
            state=rf_state,
            reason="Multi-query batch prepared for downstream retrieval & RRF." if rf_state != TechniqueState.SKIPPED else "RAG Fusion not required.",
        )

        # HyDE: evaluate eligibility AND enablement separately; only for semantic/hybrid retrieval
        if not cfg.enable_hyde or cfg.max_hyde_passages <= 0:
            hyde_state, hyde_reason = TechniqueState.SKIPPED, "HyDE disabled or max_hyde_passages=0."
        elif not prefs.hyde_eligible:
            hyde_state, hyde_reason = TechniqueState.SKIPPED, "hyde_eligible=false in retrieval_preferences."
        elif prefs.mode in {"Sparse", "Lexical"}:
            hyde_state, hyde_reason = TechniqueState.SKIPPED, "HyDE skipped for sparse lexical-only retrieval mode."
        else:
            hyde_state, hyde_reason = TechniqueState.ELIGIBLE, "hyde_eligible=true with Dense/Hybrid retrieval."
        hyde_dec = TechniqueRoutingDecision(technique="hyde", state=hyde_state, reason=hyde_reason)

        return StrategyRoutingPlan(
            rewriting=rw_dec,
            expansion=ex_dec,
            multi_query=mq_dec,
            hyde=hyde_dec,
            decomposition=dec_dec,
            multi_hop=hop_dec,
            followup_resolution=fu_dec,
            rag_fusion_prep=rf_dec,
            retrieval_mode=prefs.mode,
            conflict_notes=conflict_notes,
        )
