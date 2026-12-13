"""Factual, structural, and consistency quality validator."""
from agents.agent_02_document_cleaning_enrichment.app.schemas.entity_schema import (
    EntityCategory,
    ExtractedEntity,
)
from agents.agent_02_document_cleaning_enrichment.app.schemas.metadata_schema import (
    DocumentClassification,
    DocumentQualityMetrics,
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
        unverified_count = 0
        for ent in entities:
            if ent.text.lower() not in orig_lower:
                ent.verified = False
                unverified_count += 1
                issues.append(f"Entity '{ent.text}' ({ent.type.value}) not found in source text.")

        consistency_score = 1.0
        if entities:
            consistency_score = max(0.0, 1.0 - (unverified_count / len(entities)))

        # 3. Domain completeness checks
        entity_types = {e.type for e in entities}
        if classification.document_type == "INVOICE":
            if EntityCategory.INVOICE_NUMBER not in entity_types:
                issues.append("Document classified as Invoice but no Invoice Number was recognized.")
                requires_review = True

        if classification.confidence < 0.60:
            issues.append(f"Low classification confidence ({classification.confidence:.2f}).")
            requires_review = True

        if unverified_count > 0:
            requires_review = True

        composite = round(
            (0.50 * consistency_score)
            + (0.30 * classification.confidence)
            + (0.20 * (1.0 - min(1.0, reduction_ratio))),
            2,
        )

        if requires_review and composite < 0.60:
            status = "FAILED"

        return DocumentQualityMetrics(
            ocr_confidence=1.0,
            noise_reduction_percentage=round(reduction_ratio, 4),
            factual_consistency_score=round(consistency_score, 2),
            content_preservation_score=round(1.0 - min(0.5, reduction_ratio), 2),
            composite_confidence_score=composite,
            validation_status=status,
        )
