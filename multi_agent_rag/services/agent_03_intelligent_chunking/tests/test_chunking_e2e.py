"""End-to-end tests for Agent 03 Intelligent Chunking."""
import pytest
from agents.agent_02_document_cleaning_enrichment.app.schemas.entity_schema import (
    ExtractedEntity,
)
from agents.agent_02_document_cleaning_enrichment.app.schemas.metadata_schema import (
    DocumentClassification,
    DocumentMetadata,
    DocumentQualityMetrics,
)
from agents.agent_02_document_cleaning_enrichment.app.schemas.output_schema import (
    CleanedContent,
    CleanedEnrichedDocument,
    CleanedPage,
)
from agents.agent_03_intelligent_chunking.interface import Agent03Interface


def test_chunking_orchestration_e2e(tmp_path):
    text_content = """# Executive Summary
The company delivered exceptional performance in fiscal year 2025.
Revenue reached $50M representing 40% growth year over year.

## Financial Performance
| Year | Revenue | Net Margin |
| 2024 | $35M | 18% |
| 2025 | $50M | 22% |

## Technical Architecture
```python
def deploy_pipeline(config: dict) -> bool:
    print('Deploying multi-agent microservices')
    return True
```
"""
    cls_obj = DocumentClassification(
        document_type="FINANCIAL_REPORT",
        domain="FINANCE",
        confidence=0.99,
    )
    qual_obj = DocumentQualityMetrics(
        factual_consistency_score=1.0,
        validation_status="PASSED",
    )

    doc = CleanedEnrichedDocument(
        document_id="doc_e2e_test_999",
        tenant_id="default_tenant",
        cleaned_content=CleanedContent(
            text=text_content,
            char_count=len(text_content),
            word_count=len(text_content.split()),
            estimated_tokens=len(text_content) // 4,
            page_count=1,
            pages=[CleanedPage(page_number=1, text=text_content, char_count=len(text_content), word_count=len(text_content.split()))],
        ),
        classification=cls_obj,
        entities=[
            ExtractedEntity(
                text="fiscal year 2025",
                type="DATE",
                normalized_value="2025-FY",
                page=1,
                start=50,
                end=66,
                confidence=0.99,
            )
        ],
        metadata=DocumentMetadata(
            document_id="doc_e2e_test_999",
            tenant_id="default_tenant",
            classification=cls_obj,
            quality=qual_obj,
            title="FY25 Performance Report",
            keywords=["revenue", "margin", "architecture"],
            summary="FY2025 revenue reached $50M with 22% net margin.",
        ),
        quality=qual_obj,
    )

    manifest = Agent03Interface.process_enriched_document(doc)

    assert manifest.document_id == "doc_e2e_test_999"
    assert manifest.status == "COMPLETED"
    assert manifest.total_chunks > 0
    assert manifest.total_parent_chunks > 0
    assert manifest.total_child_chunks > 0
    assert manifest.quality.validation_status == "PASSED"

    # Verify handoff contract
    handoff = Agent03Interface.build_agent_04_handoff(manifest)
    assert handoff.document_id == "doc_e2e_test_999"
    assert handoff.target_agent == "agent_04_indexing_embedding"
