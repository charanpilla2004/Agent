"""Authorized Conversation Context Loader & Validation for Agent 7."""
from typing import List, Optional
from sqlalchemy import and_, select
from sqlalchemy.orm import Session

from agents.agent_07_query_transformation_decomposition.app.core.exceptions import (
    Agent7AuthorizationError,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.input_schema import (
    Agent7TransformRequest,
    ConversationContextInput,
    ConversationMessageItem,
)
from database.models import ChatMessageModel, ConversationModel


class ConversationContextService:
    """Enforces strict tenant + user ownership before hydrating conversation history."""

    def __init__(self, db_session: Optional[Session] = None):
        self.db_session = db_session

    def get_authorized_context(
        self,
        request: Agent7TransformRequest,
        *,
        verified_tenant_id: Optional[str] = None,
        verified_user_id: Optional[str] = None,
        verify_db_ownership: bool = False,
    ) -> ConversationContextInput:
        eff_tenant = verified_tenant_id or request.tenant_id
        eff_user = verified_user_id or request.user_id

        if eff_tenant != request.tenant_id or eff_user != request.user_id:
            raise Agent7AuthorizationError(
                code="CROSS_TENANT_OR_USER_DENIED",
                message="Request identity does not match authenticated backend credentials.",
            )

        if self.db_session is not None and verify_db_ownership:
            conv = self.db_session.scalar(
                select(ConversationModel).where(ConversationModel.id == request.conversation_id)
            )
            if conv is not None:
                if str(conv.tenant_id) != eff_tenant or str(conv.user_id) != eff_user:
                    raise Agent7AuthorizationError(
                        code="CONVERSATION_ACCESS_DENIED",
                        message="Unauthorized access to another user's or tenant's conversation.",
                    )

        # If caller already passed relevant_messages (validated by Pydantic), return capped slice
        if request.conversation_context.relevant_messages:
            return ConversationContextInput(
                active_topic=request.conversation_context.active_topic,
                summary=request.conversation_context.summary,
                relevant_messages=list(request.conversation_context.relevant_messages[-6:]),
            )

        if self.db_session is None:
            return request.conversation_context

        # Hydrate strictly filtered by (tenant_id, user_id, conversation_id)
        rows: List[ChatMessageModel] = []
        try:
            rows = list(
                self.db_session.scalars(
                    select(ChatMessageModel)
                    .where(
                        and_(
                            ChatMessageModel.tenant_id == eff_tenant,
                            ChatMessageModel.user_id == eff_user,
                            ChatMessageModel.conversation_id == request.conversation_id,
                        )
                    )
                    .order_by(ChatMessageModel.id.desc())
                    .limit(6)
                ).all()
            )
        except Exception:
            rows = []

        msgs = [
            ConversationMessageItem(
                role=str(r.role),
                content=str(r.content)[:2000],
                timestamp=r.created_at.isoformat() if r.created_at else None,
            )
            for r in reversed(rows)
        ]
        return ConversationContextInput(
            active_topic=request.conversation_context.active_topic,
            summary=request.conversation_context.summary,
            relevant_messages=msgs,
        )
