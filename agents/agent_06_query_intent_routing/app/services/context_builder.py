"""Context Builder loading tenant- and user-scoped conversation history."""
from typing import List, Optional
from sqlalchemy import and_, select
from sqlalchemy.orm import Session

from agents.agent_06_query_intent_routing.app.config.settings import settings
from agents.agent_06_query_intent_routing.app.schemas.request import (
    Agent6Request,
    AuthenticatedContext,
    ConversationTurn,
)
from database.models import ChatMessageModel


class ContextBuilderService:
    """Hydrates bounded conversation history strictly scoped to verified (tenant_id, user_id, conversation_id)."""

    def __init__(self, db_session: Optional[Session] = None):
        self.db_session = db_session

    def build_context(
        self,
        request: Agent6Request,
        security_context: AuthenticatedContext,
    ) -> List[ConversationTurn]:
        max_turns = settings.CONTEXT_MAX_HISTORY_TURNS
        if max_turns <= 0:
            return []

        if request.conversation_context:
            return list(request.conversation_context[-max_turns:])

        if self.db_session is None:
            return []

        try:
            rows = self.db_session.scalars(
                select(ChatMessageModel)
                .where(
                    and_(
                        ChatMessageModel.tenant_id == security_context.tenant_id,
                        ChatMessageModel.user_id == security_context.user_id,
                        ChatMessageModel.conversation_id == request.conversation_id,
                    )
                )
                .order_by(ChatMessageModel.id.desc())
                .limit(max_turns)
            ).all()
        except Exception:
            return []

        turns: List[ConversationTurn] = []
        for row in reversed(rows):
            turns.append(
                ConversationTurn(
                    role=str(row.role),
                    content=str(row.content)[:2000],
                    timestamp=row.created_at.isoformat() if row.created_at else None,
                )
            )
        return turns
