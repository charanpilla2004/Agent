"""Classification, Domain, QueryType, and 50+ Query Benchmark Unit Tests for Agent 06."""
import pytest

from agents.agent_06_query_intent_routing.app.schemas.classification import (
    BusinessDomain,
    IntentType,
    QueryType,
)
from agents.agent_06_query_intent_routing.app.schemas.request import ConversationTurn
from agents.agent_06_query_intent_routing.app.services.classification_service import ClassificationService


# Extensible 54-query representative dataset across intents, domains, and execution types
REPRESENTATIVE_QUERY_DATASET = [
    # Greetings & Conversations (6)
    ("Hi", IntentType.GREETING, QueryType.CONVERSATIONAL_QUERY, None),
    ("Hello there!", IntentType.GREETING, QueryType.CONVERSATIONAL_QUERY, None),
    ("Good morning", IntentType.GREETING, QueryType.CONVERSATIONAL_QUERY, None),
    ("Thank you", IntentType.CONVERSATION, QueryType.CONVERSATIONAL_QUERY, None),
    ("Goodbye", IntentType.CONVERSATION, QueryType.CONVERSATIONAL_QUERY, None),
    ("How are you?", IntentType.CONVERSATION, QueryType.CONVERSATIONAL_QUERY, None),
    # Information Retrieval - HR (8)
    ("What is our leave policy?", IntentType.INFORMATION_RETRIEVAL, QueryType.DOCUMENT_QUERY, BusinessDomain.HR),
    ("How many sick leave days are allowed per year?", IntentType.INFORMATION_RETRIEVAL, QueryType.DOCUMENT_QUERY, BusinessDomain.HR),
    ("Explain our maternity leave eligibility rules.", IntentType.INFORMATION_RETRIEVAL, QueryType.DOCUMENT_QUERY, BusinessDomain.HR),
    ("What does the employee handbook say about overtime attendance?", IntentType.INFORMATION_RETRIEVAL, QueryType.DOCUMENT_QUERY, BusinessDomain.HR),
    ("Describe our salary and annual bonus compensation policy.", IntentType.INFORMATION_RETRIEVAL, QueryType.DOCUMENT_QUERY, BusinessDomain.HR),
    ("What is our employee onboarding guideline?", IntentType.INFORMATION_RETRIEVAL, QueryType.DOCUMENT_QUERY, BusinessDomain.HR),
    ("Tell me about remote work benefits in our HR policy.", IntentType.INFORMATION_RETRIEVAL, QueryType.DOCUMENT_QUERY, BusinessDomain.HR),
    ("What are our holiday calendar guidelines?", IntentType.INFORMATION_RETRIEVAL, QueryType.DOCUMENT_QUERY, BusinessDomain.HR),
    # Information Retrieval - Technology, Security, Compliance, Legal, Finance (12)
    ("What does our security policy say about password rotation?", IntentType.INFORMATION_RETRIEVAL, QueryType.DOCUMENT_QUERY, BusinessDomain.TECHNOLOGY),
    ("What are the cybersecurity controls required for remote employees?", IntentType.INFORMATION_RETRIEVAL, QueryType.DOCUMENT_QUERY, BusinessDomain.TECHNOLOGY),
    ("Explain our encryption and MFA authentication guidelines.", IntentType.INFORMATION_RETRIEVAL, QueryType.DOCUMENT_QUERY, BusinessDomain.TECHNOLOGY),
    ("What are our GDPR data retention and PII redaction rules?", IntentType.INFORMATION_RETRIEVAL, QueryType.DOCUMENT_QUERY, BusinessDomain.COMPLIANCE),
    ("What does our SOC2 compliance policy require?", IntentType.INFORMATION_RETRIEVAL, QueryType.DOCUMENT_QUERY, BusinessDomain.COMPLIANCE),
    ("What governing law and indemnity terms are in our master NDA?", IntentType.INFORMATION_RETRIEVAL, QueryType.DOCUMENT_QUERY, BusinessDomain.LEGAL),
    ("Explain the termination clause in our vendor agreement.", IntentType.INFORMATION_RETRIEVAL, QueryType.DOCUMENT_QUERY, BusinessDomain.LEGAL),
    ("What is our travel reimbursement expense policy?", IntentType.INFORMATION_RETRIEVAL, QueryType.DOCUMENT_QUERY, BusinessDomain.FINANCE),
    ("What are our quarterly tax filing guidelines?", IntentType.INFORMATION_RETRIEVAL, QueryType.DOCUMENT_QUERY, BusinessDomain.FINANCE),
    ("What is our procurement purchase order approval policy?", IntentType.INFORMATION_RETRIEVAL, QueryType.DOCUMENT_QUERY, BusinessDomain.PROCUREMENT),
    ("Explain our SLA escalation procedure for customer support.", IntentType.INFORMATION_RETRIEVAL, QueryType.DOCUMENT_QUERY, BusinessDomain.CUSTOMER_SUPPORT),
    ("What is our warehouse logistics SOP?", IntentType.INFORMATION_RETRIEVAL, QueryType.DOCUMENT_QUERY, BusinessDomain.OPERATIONS),
    # Summarization (5)
    ("Summarize our HR policy.", IntentType.SUMMARIZATION, QueryType.DOCUMENT_QUERY, BusinessDomain.HR),
    ("Give me a brief summary of our 2025 leave policy.", IntentType.SUMMARIZATION, QueryType.DOCUMENT_QUERY, BusinessDomain.HR),
    ("Summarize the Q3 financial report.", IntentType.SUMMARIZATION, QueryType.DOCUMENT_QUERY, BusinessDomain.FINANCE),
    ("Summarize all documents related to data security.", IntentType.SUMMARIZATION, QueryType.MULTI_DOCUMENT_QUERY, BusinessDomain.TECHNOLOGY),
    ("Provide an overview of our vendor procurement guidelines.", IntentType.SUMMARIZATION, QueryType.DOCUMENT_QUERY, BusinessDomain.PROCUREMENT),
    # Comparison & Multi-document (7)
    ("Compare the 2024 and 2025 leave policies.", IntentType.COMPARISON, QueryType.MULTI_DOCUMENT_QUERY, BusinessDomain.HR),
    ("Compare our 2024 and 2025 leave policies and explain the major changes.", IntentType.COMPARISON, QueryType.MULTI_DOCUMENT_QUERY, BusinessDomain.HR),
    ("Compare HR policies across different departments.", IntentType.COMPARISON, QueryType.MULTI_DOCUMENT_QUERY, BusinessDomain.HR),
    ("What is the difference between our 2024 and 2025 travel expense rules?", IntentType.COMPARISON, QueryType.MULTI_DOCUMENT_QUERY, BusinessDomain.FINANCE),
    ("Compare SOC2 and ISO27001 compliance checklists.", IntentType.COMPARISON, QueryType.MULTI_DOCUMENT_QUERY, BusinessDomain.COMPLIANCE),
    ("Contrast the old NDA v1 and new NDA v2 terms.", IntentType.COMPARISON, QueryType.MULTI_DOCUMENT_QUERY, BusinessDomain.LEGAL),
    ("Compare remote work security guidelines for contractors vs employees.", IntentType.COMPARISON, QueryType.MULTI_DOCUMENT_QUERY, BusinessDomain.TECHNOLOGY),
    # Structured SQL / Aggregation queries (6)
    ("How many employees are currently active?", IntentType.STRUCTURED_DATA_QUERY, QueryType.DATABASE_QUERY, BusinessDomain.HR),
    ("Show monthly revenue for this year.", IntentType.STRUCTURED_DATA_QUERY, QueryType.DATABASE_QUERY, BusinessDomain.FINANCE),
    ("Find the five customers with the highest sales.", IntentType.AGGREGATION, QueryType.DATABASE_QUERY, BusinessDomain.SALES),
    ("Count total active employees by department.", IntentType.STRUCTURED_DATA_QUERY, QueryType.DATABASE_QUERY, BusinessDomain.HR),
    ("Calculate average monthly expenses for 2025.", IntentType.AGGREGATION, QueryType.DATABASE_QUERY, BusinessDomain.FINANCE),
    ("What is the total revenue for top 10 customers?", IntentType.AGGREGATION, QueryType.DATABASE_QUERY, BusinessDomain.FINANCE),
    # Action / API queries (4)
    ("Create a support ticket for VPN failure.", IntentType.ACTION_REQUEST, QueryType.ACTION_QUERY, BusinessDomain.CUSTOMER_SUPPORT),
    ("Open a ticket for payroll discrepancy.", IntentType.ACTION_REQUEST, QueryType.ACTION_QUERY, BusinessDomain.HR),
    ("Fetch live status from the API for service health.", IntentType.ACTION_REQUEST, QueryType.API_QUERY, BusinessDomain.TECHNOLOGY),
    ("Submit a request for laptop upgrade.", IntentType.ACTION_REQUEST, QueryType.ACTION_QUERY, None),
    # Hybrid SQL + Document (2)
    ("How many employees are currently active and what does our onboarding policy require?", IntentType.INFORMATION_RETRIEVAL, QueryType.HYBRID_QUERY, BusinessDomain.HR),
    ("Show monthly revenue for this year and summarize our revenue recognition policy.", IntentType.SUMMARIZATION, QueryType.HYBRID_QUERY, BusinessDomain.FINANCE),
    # General / Unknown (4)
    ("What is artificial intelligence?", IntentType.INFORMATION_RETRIEVAL, QueryType.CONVERSATIONAL_QUERY, None),
    ("Explain what JSON is.", IntentType.INFORMATION_RETRIEVAL, QueryType.CONVERSATIONAL_QUERY, None),
    ("xyzzy?", IntentType.UNKNOWN, QueryType.UNKNOWN_QUERY, BusinessDomain.UNKNOWN),
    ("blurp", IntentType.UNKNOWN, QueryType.UNKNOWN_QUERY, BusinessDomain.UNKNOWN),
]


@pytest.mark.parametrize("query_text,expected_intent,expected_qtype,expected_domain", REPRESENTATIVE_QUERY_DATASET)
def test_representative_54_query_suite(offline_llm, query_text, expected_intent, expected_qtype, expected_domain):
    svc = ClassificationService(llm_client=offline_llm)
    res = svc.classify_all(query=query_text, history=[])

    if expected_intent is not None:
        assert res["intent_details"].intent == expected_intent, f"Query: {query_text!r}"
    if expected_qtype is not None:
        assert res["query_type_details"].query_type == expected_qtype, f"Query: {query_text!r}"
    if expected_domain is not None:
        assert res["domain_details"].domain == expected_domain, f"Query: {query_text!r}"


def test_followup_retains_hr_domain_and_retrieval_requirement(offline_llm):
    svc = ClassificationService(llm_client=offline_llm)
    history = [
        ConversationTurn(role="user", content="What is our leave policy?", domain="HR"),
        ConversationTurn(role="assistant", content="Employees receive 20 days of annual paid leave."),
    ]
    res = svc.classify_all(query="What about sick leave?", history=history)
    assert res["conversation_signal"].is_follow_up is True
    assert res["intent_details"].intent == IntentType.FOLLOW_UP
    assert res["domain_details"].domain == BusinessDomain.HR
    assert res["retrieval_requirement_details"].requires_document_retrieval is True
    assert res["conversation_signal"].reconstructed_query is not None


def test_followup_simplification_conversational(offline_llm):
    svc = ClassificationService(llm_client=offline_llm)
    history = [
        ConversationTurn(role="user", content="What is our indemnification clause?", domain="LEGAL"),
        ConversationTurn(role="assistant", content="Party A indemnifies Party B against third-party IP claims."),
    ]
    res = svc.classify_all(query="Explain that in simple words", history=history)
    assert res["conversation_signal"].is_follow_up is True
    assert res["conversation_signal"].is_conversational_only is True
    assert res["retrieval_requirement_details"].requires_document_retrieval is False
