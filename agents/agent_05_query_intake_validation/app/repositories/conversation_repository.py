"""Repository for conversation and user session persistence and authorization queries."""
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
import uuid
from sqlalchemy import and_, select
from sqlalchemy.orm import Session

from database.models import ChatMessageModel, ConversationModel, UserSessionModel


class ConversationRepository:
    """ORM-safe repository for conversations and user sessions."""

    def __init__(self, session: Any):
        if hasattr(session, "_sync"):
            self.session: Session = session._sync
        elif hasattr(session, "sync_session"):
            self.session: Session = session.sync_session
        else:
            self.session: Session = session

    def get_conversation_by_id(self, conversation_id: str) -> Optional[ConversationModel]:
        """Fetches conversation by ID (service layer enforces tenant/ownership isolation)."""
        stmt = select(ConversationModel).where(ConversationModel.id == conversation_id)
        return self.session.scalars(stmt).first()

    def get_conversation_for_tenant(
        self, conversation_id: str, tenant_id: str
    ) -> Optional[ConversationModel]:
        """Fetches conversation scoped strictly to tenant_id."""
        stmt = select(ConversationModel).where(
            and_(
                ConversationModel.id == conversation_id,
                ConversationModel.tenant_id == tenant_id,
            )
        )
        return self.session.scalars(stmt).first()

    def list_user_conversations(
        self, tenant_id: str, user_id: str, active_only: bool = True
    ) -> list[ConversationModel]:
        """Lists conversations belonging to verified user and tenant."""
        conditions = [
            ConversationModel.tenant_id == tenant_id,
            ConversationModel.user_id == user_id,
        ]
        if active_only:
            conditions.append(ConversationModel.is_active.is_(True))
        stmt = select(ConversationModel).where(and_(*conditions)).order_by(ConversationModel.updated_at.desc())
        return list(self.session.scalars(stmt).all())

    def get_conversation_messages(
        self, tenant_id: str, user_id: str, conversation_id: str
    ) -> list[ChatMessageModel]:
        """Returns chronological messages strictly belonging to verified (tenant_id, user_id, conversation_id)."""
        stmt = (
            select(ChatMessageModel)
            .where(
                and_(
                    ChatMessageModel.tenant_id == tenant_id,
                    ChatMessageModel.user_id == user_id,
                    ChatMessageModel.conversation_id == conversation_id,
                )
            )
            .order_by(ChatMessageModel.id.asc())
        )
        return list(self.session.scalars(stmt).all())

    def add_chat_message(
        self,
        *,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
        session_id: str,
        role: str,
        content: str,
        request_id: Optional[str] = None,
        citations: Optional[list[dict[str, Any]]] = None,
        trace: Optional[list[dict[str, Any]]] = None,
    ) -> ChatMessageModel:
        """Appends a user or assistant turn to persisted conversation history."""
        msg = ChatMessageModel(
            message_id=f"msg_{uuid.uuid4().hex[:16]}",
            tenant_id=tenant_id,
            user_id=user_id,
            conversation_id=conversation_id,
            session_id=session_id,
            request_id=request_id,
            role=role,
            content=content,
            citations=citations or [],
            trace=trace or [],
            created_at=datetime.now(timezone.utc),
        )
        self.session.add(msg)
        self.session.commit()
        self.session.refresh(msg)
        return msg

    def get_session_by_id(self, session_id: str) -> Optional[UserSessionModel]:
        """Fetches user session by ID."""
        stmt = select(UserSessionModel).where(UserSessionModel.id == session_id)
        return self.session.scalars(stmt).first()

    def get_session_for_tenant(
        self, session_id: str, tenant_id: str
    ) -> Optional[UserSessionModel]:
        """Fetches user session scoped strictly to tenant_id."""
        stmt = select(UserSessionModel).where(
            and_(
                UserSessionModel.id == session_id,
                UserSessionModel.tenant_id == tenant_id,
            )
        )
        return self.session.scalars(stmt).first()

    def touch_session(self, user_session: UserSessionModel) -> None:
        """Updates last_seen_at timestamp cleanly."""
        user_session.last_seen_at = datetime.now(timezone.utc)
        self.session.commit()

    def create_conversation_with_session(
        self,
        tenant_id: str,
        user_id: str,
        title: str = "New RAG Conversation",
        conversation_id: Optional[str] = None,
        session_id: Optional[str] = None,
        allowed_roles: Optional[list[str]] = None,
        allowed_group_ids: Optional[list[str]] = None,
        session_ttl_minutes: int = 1440,
    ) -> tuple[ConversationModel, UserSessionModel]:
        """Atomically creates an owned conversation and active session."""
        now = datetime.now(timezone.utc)
        conv_id = conversation_id or f"CONV-{uuid.uuid4().hex[:12].upper()}"
        sess_id = session_id or f"SESSION-{uuid.uuid4().hex[:12].upper()}"

        conv = ConversationModel(
            id=conv_id,
            tenant_id=tenant_id,
            user_id=user_id,
            title=title,
            allowed_roles=allowed_roles or [],
            allowed_group_ids=allowed_group_ids or [],
            status="active",
            is_active=True,
            created_at=now,
            updated_at=now,
        )
        sess = UserSessionModel(
            id=sess_id,
            tenant_id=tenant_id,
            user_id=user_id,
            conversation_id=conv_id,
            is_active=True,
            is_revoked=False,
            expires_at=now + timedelta(minutes=session_ttl_minutes),
            created_at=now,
            last_seen_at=now,
        )
        self.session.add(conv)
        self.session.add(sess)
        self.session.commit()
        self.session.refresh(conv)
        self.session.refresh(sess)
        return conv, sess
