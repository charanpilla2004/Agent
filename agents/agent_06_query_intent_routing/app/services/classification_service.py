"""Classification Service coordinating Modules 1-7."""
import time
from typing import List, Optional

from agents.agent_06_query_intent_routing.app.classifiers.domain_classifier import DomainClassifier
from agents.agent_06_query_intent_routing.app.classifiers.intent_classifier import IntentClassifier
from agents.agent_06_query_intent_routing.app.classifiers.query_type_classifier import QueryTypeClassifier
from agents.agent_06_query_intent_routing.app.detectors.api_requirement_detector import APIRequirementDetector
from agents.agent_06_query_intent_routing.app.detectors.conversation_detector import ConversationDetector
from agents.agent_06_query_intent_routing.app.detectors.database_requirement_detector import DatabaseRequirementDetector
from agents.agent_06_query_intent_routing.app.detectors.document_requirement_detector import DocumentRequirementDetector
from agents.agent_06_query_intent_routing.app.detectors.multi_document_detector import MultiDocumentDetector
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    APIToolRequirement,
    ConversationSignal,
    DatabaseRequirement,
    DomainClassification,
    IntentClassification,
    MultiDocumentRequirement,
    QueryTypeClassification,
    RetrievalRequirement,
)
from agents.agent_06_query_intent_routing.app.schemas.request import ConversationTurn
from agents.agent_06_query_intent_routing.app.services.audit_service import AGENT6_LATENCY_SECONDS
from agents.agent_06_query_intent_routing.app.services.llm_helper import StructuredLLMClient


class ClassificationService:
    """Runs intent, query type, domain, and resource requirement detectors."""

    def __init__(self, llm_client: Optional[StructuredLLMClient] = None):
        self.conv_detector = ConversationDetector(llm_client=llm_client)
        self.intent_classifier = IntentClassifier(llm_client=llm_client)
        self.domain_classifier = DomainClassifier(llm_client=llm_client)
        self.doc_req_detector = DocumentRequirementDetector(llm_client=llm_client)

    def classify_all(
        self,
        *,
        query: str,
        history: List[ConversationTurn],
    ) -> dict:
        t0 = time.perf_counter()
        conv_sig: ConversationSignal = self.conv_detector.detect(query, history)
        effective_q = conv_sig.reconstructed_query or query

        intent_res: IntentClassification = self.intent_classifier.classify(query, conv_sig, history)
        domain_res: DomainClassification = self.domain_classifier.classify(query, conv_sig, history)

        db_req: DatabaseRequirement = DatabaseRequirementDetector.detect(
            query=effective_q, intent=intent_res.intent
        )
        api_req: APIToolRequirement = APIRequirementDetector.detect(
            query=effective_q, intent=intent_res.intent
        )
        retrieval_req: RetrievalRequirement = self.doc_req_detector.detect(
            query=effective_q,
            intent_res=intent_res,
            domain_res=domain_res,
            conv_signal=conv_sig,
            has_sql_only=db_req.requires_database_query and not api_req.requires_api_call,
            has_api_only=api_req.requires_api_call and not db_req.requires_database_query,
        )
        multi_doc_req: MultiDocumentRequirement = MultiDocumentDetector.detect(
            query=effective_q,
            intent_res=intent_res,
            domain_res=domain_res,
            retrieval_req=retrieval_req,
        )
        qtype_res: QueryTypeClassification = QueryTypeClassifier.classify(
            intent_res=intent_res,
            retrieval_req=retrieval_req,
            db_req=db_req,
            api_req=api_req,
            multi_doc_req=multi_doc_req,
        )

        AGENT6_LATENCY_SECONDS.labels(stage="classification").observe(time.perf_counter() - t0)
        return {
            "conversation_signal": conv_sig,
            "intent_details": intent_res,
            "query_type_details": qtype_res,
            "domain_details": domain_res,
            "retrieval_requirement_details": retrieval_req,
            "database_requirement_details": db_req,
            "api_requirement_details": api_req,
            "multi_document_details": multi_doc_req,
        }
