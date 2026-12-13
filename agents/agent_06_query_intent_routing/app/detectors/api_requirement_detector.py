"""External/Internal API Requirement Detector (routing metadata only)."""
import re
from typing import Dict, Any

from agents.agent_06_query_intent_routing.app.classifiers.rule_classifier import RuleClassifier
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    APIToolRequirement,
    IntentType,
)


class APIRequirementDetector:
    """Detects live API or action-tool invocation requirements without executing HTTP calls."""

    @staticmethod
    def detect(*, query: str, intent: IntentType | None = None) -> APIToolRequirement:
        if intent in {IntentType.GREETING, IntentType.CONVERSATION}:
            return APIToolRequirement(requires_api_call=False, confidence=0.95)

        q_low = query.lower()
        signals = RuleClassifier.extract_signals(query)

        if not signals["has_api_signal"] and intent != IntentType.ACTION_REQUEST:
            return APIToolRequirement(
                requires_api_call=False,
                confidence=0.92,
                reason="No external API or action execution signal detected.",
            )

        action_type = "api_query"
        target_service = "enterprise_api_gateway"
        params: Dict[str, Any] = {}

        if "ticket" in q_low:
            action_type = "create_support_ticket"
            target_service = "ticketing_api"
        elif "email" in q_low:
            action_type = "draft_notification"
            target_service = "notification_api"
        elif "live" in q_low or "fetch" in q_low or "api" in q_low:
            action_type = "fetch_live_status"
            target_service = "status_api"

        return APIToolRequirement(
            requires_api_call=True,
            action_type=action_type,
            target_service=target_service,
            parameters=params,
            confidence=0.88,
            reason=f"Detected API/action workflow '{action_type}' targeting '{target_service}'.",
        )
