"""Module 7 Detector wrapper for greeting, conversational, and follow-up signals."""
from typing import List, Optional

from agents.agent_06_query_intent_routing.app.classifiers.followup_classifier import FollowUpClassifier
from agents.agent_06_query_intent_routing.app.schemas.classification import ConversationSignal
from agents.agent_06_query_intent_routing.app.schemas.request import ConversationTurn
from agents.agent_06_query_intent_routing.app.services.llm_helper import StructuredLLMClient


class ConversationDetector:
    """Detects greetings, chitchat, and follow-up turns."""

    def __init__(self, llm_client: Optional[StructuredLLMClient] = None):
        self.classifier = FollowUpClassifier(llm_client=llm_client)

    def detect(self, query: str, history: List[ConversationTurn]) -> ConversationSignal:
        return self.classifier.classify(query, history)
