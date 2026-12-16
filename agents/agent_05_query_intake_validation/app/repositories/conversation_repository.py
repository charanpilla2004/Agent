"""Repository for conversation and user session persistence and authorization queries."""
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
import uuid
from sqlalchemy import and_, delete, select
from sqlalchemy.orm import Session

from database.models import (
    ChatMessageModel,
    ConversationModel,
    ConversationSummaryModel,
    LangGraphCheckpointModel,
    UserSessionModel,
)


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

    def get_recent_messages(
        self,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
        limit: int = 10,
    ) -> list[ChatMessageModel]:
        """Returns up to `limit` most recent messages in chronological order without scanning entire history."""
        if limit <= 0:
            return []
        stmt = (
            select(ChatMessageModel)
            .where(
                and_(
                    ChatMessageModel.tenant_id == tenant_id,
                    ChatMessageModel.user_id == user_id,
                    ChatMessageModel.conversation_id == conversation_id,
                )
            )
            .order_by(ChatMessageModel.id.desc())
            .limit(int(limit))
        )
        rows = list(self.session.scalars(stmt).all())
        rows.reverse()
        return rows

    def get_message_count(
        self, tenant_id: str, user_id: str, conversation_id: str
    ) -> int:
        from sqlalchemy import func

        stmt = select(func.count()).select_from(ChatMessageModel).where(
            and_(
                ChatMessageModel.tenant_id == tenant_id,
                ChatMessageModel.user_id == user_id,
                ChatMessageModel.conversation_id == conversation_id,
            )
        )
        return int(self.session.scalar(stmt) or 0)

    def get_messages_by_ids(
        self,
        *,
        tenant_id: str,
        user_id: str,
        message_ids: list[str],
        conversation_id: Optional[str] = None,
    ) -> list[ChatMessageModel]:
        """Fetches original messages from PostgreSQL strictly scoped to tenant_id and user_id."""
        clean_ids = [mid for mid in message_ids if mid]
        if not clean_ids:
            return []
        conditions = [
            ChatMessageModel.tenant_id == tenant_id,
            ChatMessageModel.user_id == user_id,
            ChatMessageModel.message_id.in_(clean_ids),
        ]
        if conversation_id:
            conditions.append(ChatMessageModel.conversation_id == conversation_id)
        stmt = select(ChatMessageModel).where(and_(*conditions)).order_by(ChatMessageModel.id.asc())
        return list(self.session.scalars(stmt).all())

    def get_turn_pairs_for_messages(
        self,
        *,
        tenant_id: str,
        user_id: str,
        seed_messages: list[ChatMessageModel],
    ) -> list[tuple[ChatMessageModel, Optional[ChatMessageModel]]]:
        """Pairs retrieved user messages with their matching assistant responses from PostgreSQL."""
        pairs: list[tuple[ChatMessageModel, Optional[ChatMessageModel]]] = []
        for msg in seed_messages:
            reply: Optional[ChatMessageModel] = None
            if msg.role == "user":
                if msg.request_id:
                    reply = self.session.scalars(
                        select(ChatMessageModel).where(
                            and_(
                                ChatMessageModel.tenant_id == tenant_id,
                                ChatMessageModel.user_id == user_id,
                                ChatMessageModel.conversation_id == msg.conversation_id,
                                ChatMessageModel.request_id == msg.request_id,
                                ChatMessageModel.role == "assistant",
                            )
                        )
                    ).first()
                if reply is None:
                    reply = self.session.scalars(
                        select(ChatMessageModel)
                        .where(
                            and_(
                                ChatMessageModel.tenant_id == tenant_id,
                                ChatMessageModel.user_id == user_id,
                                ChatMessageModel.conversation_id == msg.conversation_id,
                                ChatMessageModel.id > msg.id,
                                ChatMessageModel.role == "assistant",
                            )
                        )
                        .order_by(ChatMessageModel.id.asc())
                        .limit(1)
                    ).first()
            pairs.append((msg, reply))
        return pairs

    def get_latest_summary(
        self, tenant_id: str, user_id: str, conversation_id: str
    ) -> Optional[ConversationSummaryModel]:
        stmt = (
            select(ConversationSummaryModel)
            .where(
                and_(
                    ConversationSummaryModel.tenant_id == tenant_id,
                    ConversationSummaryModel.user_id == user_id,
                    ConversationSummaryModel.conversation_id == conversation_id,
                )
            )
            .order_by(ConversationSummaryModel.updated_at.desc())
            .limit(1)
        )
        return self.session.scalars(stmt).first()

    def save_summary(
        self,
        *,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
        summary_text: str,
        message_start_id: str,
        message_end_id: str,
        summary_id: Optional[str] = None,
    ) -> ConversationSummaryModel:
        existing = self.session.scalars(
            select(ConversationSummaryModel).where(
                and_(
                    ConversationSummaryModel.tenant_id == tenant_id,
                    ConversationSummaryModel.user_id == user_id,
                    ConversationSummaryModel.conversation_id == conversation_id,
                    ConversationSummaryModel.message_start_id == message_start_id,
                    ConversationSummaryModel.message_end_id == message_end_id,
                )
            )
        ).first()
        if existing:
            return existing

        now = datetime.now(timezone.utc)
        rec = ConversationSummaryModel(
            summary_id=summary_id or f"SUM-{uuid.uuid4().hex[:16].upper()}",
            conversation_id=conversation_id,
            tenant_id=tenant_id,
            user_id=user_id,
            summary=summary_text,
            message_start_id=message_start_id,
            message_end_id=message_end_id,
            updated_at=now,
        )
        self.session.add(rec)
        self.session.commit()
        self.session.refresh(rec)
        return rec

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
        message_metadata: Optional[dict[str, Any]] = None,
    ) -> ChatMessageModel:
        """Idempotently appends a user/assistant/system turn and updates conversation timestamp."""
        if request_id:
            existing = self.session.scalars(
                select(ChatMessageModel).where(
                    and_(
                        ChatMessageModel.tenant_id == tenant_id,
                        ChatMessageModel.user_id == user_id,
                        ChatMessageModel.conversation_id == conversation_id,
                        ChatMessageModel.request_id == request_id,
                        ChatMessageModel.role == role,
                    )
                )
            ).first()
            if existing:
                return existing

        now = datetime.now(timezone.utc)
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
            message_metadata=message_metadata or {},
            created_at=now,
        )
        self.session.add(msg)
        conv = self.get_conversation_for_tenant(conversation_id=conversation_id, tenant_id=tenant_id)
        if conv and str(conv.user_id) == str(user_id):
            conv.updated_at = now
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

    def delete_conversation(
        self, tenant_id: str, user_id: str, conversation_id: str
    ) -> bool:
        """Deletes a conversation, its messages, and its sessions strictly for owner in tenant."""
        conv = self.get_conversation_for_tenant(
            conversation_id=conversation_id, tenant_id=tenant_id
        )
        if not conv or str(conv.user_id) != user_id:
            return False

        self.session.execute(
            delete(ConversationSummaryModel).where(
                and_(
                    ConversationSummaryModel.conversation_id == conversation_id,
                    ConversationSummaryModel.tenant_id == tenant_id,
                    ConversationSummaryModel.user_id == user_id,
                )
            )
        )
        self.session.execute(
            delete(LangGraphCheckpointModel).where(
                and_(
                    LangGraphCheckpointModel.thread_id == conversation_id,
                    LangGraphCheckpointModel.tenant_id == tenant_id,
                    LangGraphCheckpointModel.user_id == user_id,
                )
            )
        )
        self.session.execute(
            delete(ChatMessageModel).where(
                and_(
                    ChatMessageModel.conversation_id == conversation_id,
                    ChatMessageModel.tenant_id == tenant_id,
                    ChatMessageModel.user_id == user_id,
                )
            )
        )
        self.session.execute(
            delete(UserSessionModel).where(
                and_(
                    UserSessionModel.conversation_id == conversation_id,
                    UserSessionModel.tenant_id == tenant_id,
                    UserSessionModel.user_id == user_id,
                )
            )
        )
        self.session.delete(conv)
        self.session.commit()
        return True
