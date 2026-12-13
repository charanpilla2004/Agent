"""Factual, structural, and consistency quality validator."""
from typing import Optional
from agents.agent_02_document_cleaning_enrichment.app.schemas.entity_schema import (
    EntityCategory,
    ExtractedEntity,
    RelationshipTriple,
)
from agents.agent_02_document_cleaning_enrichment.app.schemas.metadata_schema import (
    DocumentClassification,
    DocumentQualityMetrics,
    QualityChecksDetail,
    QualityMetricsDetail,
)


class QualityValidator:
    """Validates factual grounding, evidence existence, and structural constraints."""

    @classmethod
    def validate(
        cls,
        original_text: str,
        cleaned_text: str,
        classification: DocumentClassification,
        entities: list[ExtractedEntity],
        relationships: Optional[list[RelationshipTriple]] = None,
        summary: Optional[str] = None,
    ) -> DocumentQualityMetrics:
        """Audits the enrichment output for factual errors, hallucinated entities, or inconsistencies."""
        issues: list[str] = []
        requires_review = False
        status = "PASSED"

        # 1. Noise reduction metric
        orig_len = max(1, len(original_text))
        clean_len = len(cleaned_text)
        reduction_ratio = max(0.0, (orig_len - clean_len) / orig_len)

        # 2. Evidence validation: Ensure extracted entity text actually exists in the source text
        orig_lower = original_text.lower()
        unverified_entities = 0
        for ent in entities:
            if ent.text.lower() not in orig_lower:
                ent.verified = False
                unverified_entities += 1
                issues.append(f"Entity '{ent.text}' ({ent.type.value}) not found in source text.")

        entity_grounding_score = 1.0
        if entities:
            entity_grounding_score = max(0.0, 1.0 - (unverified_entities / len(entities)))

        # 3. Relationship Grounding validation
        unverified_rels = 0
        rels = relationships or []
        for rel in rels:
            sub_ok = rel.subject.lower() in orig_lower
            obj_ok = rel.object.lower() in orig_lower
            if not (sub_ok or obj_ok):
                unverified_rels += 1
                issues.append(f"Relationship ({rel.subject} -> {rel.predicate} -> {rel.object}) has ungrounded entities.")

        relationship_grounding_score = 1.0
        if rels:
            relationship_grounding_score = max(0.0, 1.0 - (unverified_rels / len(rels)))

        # 4. Summary Grounding validation
        summary_grounding_score = 1.0
        if summary and summary.strip():
            sum_words = [w.lower() for w in summary.split() if len(w) > 4]
            if sum_words:
                grounded_words = sum(1 for w in sum_words if w in orig_lower)
                summary_grounding_score = max(0.5, round(grounded_words / len(sum_words), 2))

        # 5. Domain completeness checks
        domain_invariants = True
        entity_types = {e.type for e in entities}
        if classification.document_type == "INVOICE":
            if EntityCategory.INVOICE_NUMBER not in entity_types:
                issues.append("Document classified as Invoice but no Invoice Number was recognized.")
                domain_invariants = False
                requires_review = True

        if classification.confidence < 0.60:
            issues.append(f"Low classification confidence ({classification.confidence:.2f}).")
            requires_review = True

        if unverified_entities > 0 or unverified_rels > 0:
            requires_review = True

        # Factual consistency: composite grounding of entities and relationships
        if relationships:
            consistency_score = round(
                (0.60 * entity_grounding_score) + (0.40 * relationship_grounding_score),
                2,
            )
        else:
            consistency_score = round(entity_grounding_score, 2)

        classification_conf = round(classification.confidence, 2)
        composite = round(
            (0.40 * consistency_score)
            + (0.30 * classification_conf)
            + (0.15 * summary_grounding_score)
            + (0.15 * (1.0 - min(1.0, reduction_ratio))),
            2,
        )

        input_integrity = bool(original_text and len(original_text.strip()) > 0)
        entity_evidence = (unverified_entities == 0)
        relationship_evidence = (unverified_rels == 0)

        if requires_review and composite < 0.60:
            status = "FAILED"
        elif requires_review or len(issues) > 0:
            status = "PASSED_WITH_WARNINGS"
        else:
            status = "PASSED"

        metrics_detail = QualityMetricsDetail(
            factual_consistency_score=consistency_score,
            classification_confidence=classification_conf,
            entity_grounding_score=round(entity_grounding_score, 2),
            relationship_grounding_score=round(relationship_grounding_score, 2),
            summary_grounding_score=round(summary_grounding_score, 2),
            noise_reduction_ratio=round(reduction_ratio, 2),
        )

        checks_detail = QualityChecksDetail(
            input_integrity=input_integrity,
            entity_evidence=entity_evidence,
            relationship_evidence=relationship_evidence,
            domain_invariants=domain_invariants,
        )

        return DocumentQualityMetrics(
            ocr_confidence=1.0,
            noise_reduction_percentage=round(reduction_ratio, 4),
            factual_consistency_score=consistency_score,
            content_preservation_score=round(1.0 - min(0.5, reduction_ratio), 2),
            composite_confidence_score=composite,
            validation_status=status,
            quality_status=status,
            metrics=metrics_detail,
            checks=checks_detail,
            requires_review=requires_review,
            warnings=issues,
        )

