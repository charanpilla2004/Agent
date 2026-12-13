"""Unit Tests for Query Preprocessing, Exact Identifiers, Entities, Synonyms, Boolean Parser & ES REST Client."""
import json
import httpx
import pytest
from pydantic import ValidationError

from agents.agent_09_sparse_retrieval.app.api.schemas.request_schema import (
    SparseAuthorizationContext,
    SparseQueryItem,
    SparseRetrievalPreferences,
    SparseRetrievalRequest,
)
from agents.agent_09_sparse_retrieval.app.integrations.search_client import ElasticsearchOpenSearchClient
from agents.agent_09_sparse_retrieval.app.nlp.boolean_parser import SafeBooleanQueryParser
from agents.agent_09_sparse_retrieval.app.nlp.entity_extractor import EntityExtractor
from agents.agent_09_sparse_retrieval.app.nlp.identifier_extractor import IdentifierExtractor
from agents.agent_09_sparse_retrieval.app.nlp.normalizer import QueryNormalizer
from agents.agent_09_sparse_retrieval.app.nlp.query_analyzer import SparseQueryAnalyzer
from agents.agent_09_sparse_retrieval.app.nlp.terminology import TerminologyManager, damerau_levenshtein
from agents.agent_09_sparse_retrieval.app.nlp.tokenizer import LexicalTokenizer


def test_query_preprocessing_empty_unicode_mixed_lang_stopwords_and_negation():
    with pytest.raises(ValidationError):
        SparseQueryItem(query_id="Q1", text="   ")

    # NFC normalization + mixed script + negation preservation
    res = QueryNormalizer.normalize("What is not covered without café \u091b\u0941\u091f\u094d\u091f\u0940 under Clause 7.2?")
    assert "not" in res.negation_tokens
    assert "without" in res.negation_tokens
    assert "not" in res.filtered_tokens and "without" in res.filtered_tokens
    assert "what" not in res.filtered_tokens
    assert "7.2" in res.preserved_identifiers


def test_identifier_extraction_edge_cases_and_line_splits():
    # Line-split identifier + GSTIN + PAN + Invoice + Clause + API + Version
    text = (
        "Check Clause 7.2 vs Clause 7.20 and Clause 7.2.1 with Section 10(2). "
        "Employee EMP-\n1024, EMP-001 vs EMP-1, Invoice INV-2026-001, "
        "GSTIN 27AABCU9603R1ZM, PAN AABCU9603R, SKU-8842-XL, "
        "endpoint /api/v1/chat/messages version v2.4.1"
    )
    ids = IdentifierExtractor.extract(text)
    norms = {i.normalized for i in ids}
    assert "7.2" in norms and "7.20" in norms and "7.2.1" in norms and "10(2)" in norms
    assert "EMP-1024" in norms and "EMP-001" in norms and "EMP-1" in norms
    assert "INV-2026-001" in norms and "27AABCU9603R1ZM" in norms and "AABCU9603R" in norms
    assert "SKU-8842-XL" in norms and "/api/v1/chat/messages" in norms and "V2.4.1" in norms

    # Verify child -> parent clause mapping & OCR variants without mutating canonical
    c721 = next(i for i in ids if i.normalized == "7.2.1")
    assert c721.parent_clause == "7.2"
    emp001 = next(i for i in ids if i.normalized == "EMP-001")
    assert "EMP-OO1" in emp001.ocr_variants or "EMP-OOI" in emp001.ocr_variants


def test_entity_extraction_names_aliases_currencies_and_ambiguous_dates():
    text = "John Smith and Jon Smyth approved ₹50,000 INR and $50,000 USD on 04/05/2026 and 2026-06-15."
    bundle = EntityExtractor.extract_all(text, verified_aliases={"j. smith": "John Smith"})

    # Both currency values separated cleanly by currency unit
    assert len(bundle.amounts) == 2
    by_cur = {a.currency: a.amount for a in bundle.amounts}
    assert by_cur == {"INR": 50000.0, "USD": 50000.0}

    # Ambiguous DD/MM vs MM/DD flagged rather than silently guessed; ISO is unambiguous
    by_orig = {d.original: d for d in bundle.dates}
    assert by_orig["04/05/2026"].ambiguous is True
    assert set(by_orig["04/05/2026"].candidate_isos) == {"2026-05-04", "2026-04-05"}
    assert by_orig["2026-06-15"].ambiguous is False and by_orig["2026-06-15"].iso == "2026-06-15"


def test_synonyms_acronyms_fuzzy_matching_protects_identifiers():
    tm = TerminologyManager(tenant_synonyms={"T1": {"wfh": ["remote work"]}})
    exp = tm.expand_terms(["PTO", "ATS", "wfh", "EMP-001"], tenant_id="T1", protected_identifiers=["EMP-001"])
    assert "paid time off" in exp.expanded_terms
    assert "remote work" in exp.expanded_terms
    assert "ATS" in exp.ambiguous_acronyms

    # Fuzzy matching corrects misspelled words >= 5 chars, NEVER touches identifiers like EMP-001 or 7.2
    assert damerau_levenshtein("terminaton", "termination") == 1
    matches = TerminologyManager.find_fuzzy_matches("terminaton", ["termination", "severance", "emp-001"])
    assert matches == ["termination"]
    assert TerminologyManager.find_fuzzy_matches("EMP-001", ["emp-001", "emp-002"], protected_terms=["EMP-001"]) == []
    assert TerminologyManager.find_fuzzy_matches("7.2", ["7.20", "7.3"]) == []


def test_boolean_parser_and_phrase_extraction():
    ast, phrases, has_ops = SafeBooleanQueryParser.parse('"annual leave" AND approval NOT temporary')
    assert has_ops is True and ast is not None
    assert phrases == ["annual leave"]

    assert SafeBooleanQueryParser.evaluate(
        ast,
        doc_text_lower="annual leave requires manager approval",
        doc_tokens={"annual", "leave", "requires", "manager", "approval"},
    ) is True
    assert SafeBooleanQueryParser.evaluate(
        ast,
        doc_text_lower="annual leave temporary approval",
        doc_tokens={"annual", "leave", "temporary", "approval"},
    ) is False


def test_elasticsearch_rest_client_dsl_health_bulk_and_delete_via_mock_transport():
    captured_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append((request.method, request.url.path, request.content.decode("utf-8", errors="ignore")))
        if request.url.path == "/_cluster/health":
            return httpx.Response(200, json={"status": "green", "cluster_name": "rag-prod"})
        if request.url.path.endswith("/_search"):
            return httpx.Response(
                200,
                json={"hits": {"hits": [{"_score": 12.4, "_source": {"chunk_id": "CH-1", "document_id": "D1", "tenant_id": "T1", "body": "Clause 7.2"}}]}},
            )
        if request.url.path == "/_bulk":
            return httpx.Response(200, json={"errors": False})
        if request.url.path.endswith("/_delete_by_query"):
            return httpx.Response(200, json={"deleted": 3})
        return httpx.Response(200, json={})

    es = ElasticsearchOpenSearchClient(
        base_url="https://es.internal:9200",
        api_key="test-key",
        transport=httpx.MockTransport(handler),
    )
    assert es.health_check()["status"] == "green"
    es.bulk_index("rag_sparse_chunks_v1", [{"tenant_id": "T1", "document_id": "D1", "document_version": 1, "chunk_id": "CH-1", "body": "hello"}])
    assert es.delete_by_document("rag_sparse_chunks_v1", tenant_id="T1", document_id="D1") == 3

    analyzed = SparseQueryAnalyzer().analyze('Clause 7.2 "without prior approval"')
    scope = SparseAuthorizationContext(tenant_id="T1", user_id="U1")
    dsl = ElasticsearchOpenSearchClient.build_search_dsl(
        scope=scope,
        analyzed_query=analyzed,
        preferences=SparseRetrievalPreferences(),
        metadata_filters={"domain": "LEGAL"},
        document_filters=[],
        top_k=5,
    )
    # Mandatory tenant & is_active pre-filters embedded inside DSL bool.filter
    assert {"term": {"tenant_id": "T1"}} in dsl["query"]["bool"]["filter"]
    assert {"term": {"is_active": True}} in dsl["query"]["bool"]["filter"]
