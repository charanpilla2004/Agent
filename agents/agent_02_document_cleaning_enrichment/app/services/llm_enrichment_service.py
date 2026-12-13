"""Contextual LLM enrichment service with Gemini and Grok fallback."""
import re
from typing import Any, Optional
from agents.agent_02_document_cleaning_enrichment.app.schemas.entity_schema import (
    EntityCategory,
    ExtractedEntity,
    RelationshipTriple,
)
from agents.agent_02_document_cleaning_enrichment.app.schemas.metadata_schema import (
    DocumentClassification,
)
from shared.gemini_client import GeminiClient


class LLMEnrichmentService:
    """Provides LLM-assisted executive summaries and contextual relationship analysis."""

    BILL_TO_PATTERN = re.compile(r"bill\s*to\s*[:\s]+([^\n\r,]+)", re.IGNORECASE)
    SUPPLIER_PATTERN = re.compile(r"(?:from|supplier|issuer|vendor)\s*[:\s]+([^\n\r,]+)", re.IGNORECASE)
    AGREEMENT_PARTIES = re.compile(r"between\s+([A-Z0-9\s.,'-]+?)\s+and\s+([A-Z0-9\s.,'-]+?)(?:\.|\s+The)", re.IGNORECASE)

    @classmethod
    def generate_executive_summary(cls, text: str, max_words: int = 150) -> Optional[str]:
        """Calls Gemini/Grok fallback for an executive summary, returning None if unavailable."""
        client = GeminiClient.get_instance()
        if not client.is_available():
            return None

        prompt = (
            f"Provide a concise, strictly grounded 2-3 sentence executive summary of the following document. "
            f"Do not hallucinate facts. Limit to {max_words} words:\n\n{text[:4000]}"
        )
        try:
            summary = client.generate_content(prompt)
            return summary.strip() if summary else None
        except Exception:
            return None

    @classmethod
    def enrich_relationships(
        cls,
        text: str,
        classification: DocumentClassification,
        entities: list[ExtractedEntity],
    ) -> list[RelationshipTriple]:
        """Extracts contextual relationship triples based on document semantics."""
        relationships: list[RelationshipTriple] = []

        if classification.document_type == "INVOICE":
            supplier = None
            customer = None

            bill_match = cls.BILL_TO_PATTERN.search(text)
            if bill_match:
                customer = bill_match.group(1).strip()

            supp_match = cls.SUPPLIER_PATTERN.search(text)
            if supp_match:
                supplier = supp_match.group(1).strip()

            org_entities = [e.text for e in entities if e.type == EntityCategory.ORGANIZATION]
            if not supplier and org_entities:
                supplier = org_entities[0]
            if not customer and len(org_entities) > 1:
                customer = org_entities[1]

            inv_entities = [e.text for e in entities if e.type == EntityCategory.INVOICE_NUMBER]
            inv_num = inv_entities[0] if inv_entities else "INVOICE"

            if supplier:
                relationships.append(
                    RelationshipTriple(
                        subject=supplier,
                        subject_type="ORGANIZATION",
                        predicate="ISSUED_INVOICE",
                        object=inv_num,
                        object_type="INVOICE_NUMBER",
                        confidence=0.92,
                    )
                )
            if customer:
                relationships.append(
                    RelationshipTriple(
                        subject=inv_num,
                        subject_type="INVOICE_NUMBER",
                        predicate="BILLED_TO",
                        object=customer,
                        object_type="ORGANIZATION",
                        confidence=0.92,
                    )
                )

        elif classification.document_type == "CONTRACT":
            agr_match = cls.AGREEMENT_PARTIES.search(text)
            if agr_match:
                party_a, party_b = agr_match.group(1).strip(), agr_match.group(2).strip()
                relationships.append(
                    RelationshipTriple(
                        subject=party_a,
                        subject_type="ORGANIZATION",
                        predicate="AGREEMENT_PARTY_WITH",
                        object=party_b,
                        object_type="ORGANIZATION",
                        confidence=0.95,
                    )
                )

        elif classification.document_type in ("CERTIFICATE", "OTHER", "REPORT"):
            cert_match = re.search(r"certif(?:y|ies)\s+that\s+(?:Mr\.|Ms\.|Mrs\.)?\s*([A-Za-z\s]+?)\s+(?:has\s+)?(?:successfully\s+)?completed", text, re.IGNORECASE)
            org_match = re.search(r"(?:with|at|for|by)\s+([A-Za-z0-9\s]+?)(?:\s+for|\s+during|\s+as|\.|\n)", text, re.IGNORECASE)
            if cert_match and org_match:
                candidate = cert_match.group(1).strip()
                org = org_match.group(1).strip()
                if candidate and org and len(candidate) > 2 and len(org) > 2:
                    relationships.append(
                        RelationshipTriple(
                            subject=candidate,
                            subject_type="PERSON",
                            predicate="COMPLETED_PROGRAM_AT",
                            object=org,
                            object_type="ORGANIZATION",
                            confidence=0.94,
                            context_snippet=cert_match.group(0)[:180],
                        )
                    )

        return relationships

