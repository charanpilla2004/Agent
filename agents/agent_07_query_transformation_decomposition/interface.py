"""In-process Python Integration Facade for Agent 7 connecting Agent 5/6 outputs to Downstream Retrieval."""
from typing import Any, List, Optional
from sqlalchemy.orm import Session

from database.connection import SyncSessionLocal
from agents.agent_07_query_transformation_decomposition.app.schemas.input_schema import (
    Agent7TransformRequest,
    ClassificationMetadataInput,
    ConversationContextInput,
    ConversationMessageItem,
    RetrievalPreferencesInput,
    TransformationConfigInput,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.output_schema import Agent7Response
from agents.agent_07_query_transformation_decomposition.app.services.llm_service import Agent7LLMService
from agents.agent_07_query_transformation_decomposition.app.services.transformation_service import (
    TransformationService,
)


class Agent07Interface:
    """In-process integration adapter for Agent 7."""

    @staticmethod
    def transform_from_upstream(
        *,
        validated_query: Any,
        routing_plan: Any,
        db_session: Optional[Session] = None,
        conversation_messages: Optional[List[dict[str, str]]] = None,
        llm_service: Optional[Agent7LLMService] = None,
        embedder: Optional[Any] = None,
    ) -> Agent7Response:
        """Converts Agent 5 ValidatedQuery + Agent 6 Agent6Response into an Agent 7 execution plan."""
        own_session = db_session is None
        session = db_session or SyncSessionLocal()
        try:
            cls_sum = getattr(routing_plan, "classification", None)
            qp_sum = getattr(routing_plan, "query_processing", None)
            exec_plan = getattr(routing_plan, "execution_plan", None)
            comp = getattr(routing_plan, "complexity", None)

            complexity_map = {
                "SIMPLE": "simple",
                "MODERATE": "compound",
                "COMPLEX": "complex",
                "ADVANCED": "complex",
            }
            up_comp = complexity_map.get(
                str(getattr(getattr(comp, "level", None), "value", "SIMPLE")).upper(),
                "simple",
            )
            intent_str = str(getattr(cls_sum, "intent", "INFORMATION_RETRIEVAL")).lower()
            domain_str = str(getattr(cls_sum, "domain", "GENERAL"))
            subdomain_str = getattr(cls_sum, "subdomain", None)

            decomp_req = bool(getattr(qp_sum, "decomposition_required", False))
            fusion_req = bool(getattr(qp_sum, "rag_fusion_required", False))
            kb_ids = list(getattr(exec_plan, "knowledge_base_ids", []) or [])
            auth_doc_ids = list(getattr(exec_plan, "document_ids", []) or [])

            msgs = [
                ConversationMessageItem(role=m["role"], content=m["content"])
                for m in (conversation_messages or [])
                if m.get("role") and m.get("content")
            ]

            req = Agent7TransformRequest(
                request_id=validated_query.request_id,
                tenant_id=validated_query.tenant_id,
                user_id=validated_query.user_id,
                conversation_id=validated_query.conversation_id,
                original_query=validated_query.normalized_query,
                trace_id=getattr(validated_query, "trace_id", None),
                user_roles=[getattr(validated_query, "user_role", "user")],
                conversation_context=ConversationContextInput(
                    active_topic=domain_str if domain_str != "GENERAL" else None,
                    relevant_messages=msgs,
                ),
                classification_metadata=ClassificationMetadataInput(
                    intent=intent_str,
                    query_type=str(getattr(cls_sum, "query_type", "DOCUMENT_QUERY")).lower(),
                    domain=domain_str,
                    subdomain=subdomain_str,
                    complexity=up_comp,
                    decomposition_required=decomp_req,
                    rag_fusion_required=fusion_req,
                ),
                retrieval_preferences=RetrievalPreferencesInput(
                    mode="Hybrid",
                    top_k=10,
                    hyde_eligible=(intent_str not in {"greeting", "conversation"}),
                    knowledge_base_ids=kb_ids,
                    authorized_document_ids=auth_doc_ids,
                ),
                transformation_config=TransformationConfigInput(),
            )
            svc = TransformationService(
                db_session=session,
                llm_service=llm_service,
                embedder=embedder,
            )
            return svc.transform(
                req,
                verified_tenant_id=validated_query.tenant_id,
                verified_user_id=validated_query.user_id,
                verify_db_ownership=False,
            )
        finally:
            if own_session:
                session.close()
