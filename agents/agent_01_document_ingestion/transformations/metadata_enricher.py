"""Enriches elements and documents with language, tags, and spatial metadata."""
from typing import Any
from multi_agent_rag.shared.schemas.manifest import ElementReference


class MetadataEnricher:
    """Enriches elements with computed metadata (word counts, tokens, language)."""

    @classmethod
    def enrich(cls, elements: list[ElementReference], tenant_id: str, custom_metadata: dict[str, Any] | None = None) -> list[ElementReference]:
        """Appends telemetry and semantic tags to extracted elements."""
        for elem in elements:
            word_count = len(elem.text.split()) if elem.text else 0
            elem.properties["word_count"] = word_count
            elem.properties["tenant_id"] = tenant_id

            if custom_metadata:
                for k, v in custom_metadata.items():
                    elem.properties.setdefault(k, v)

        return elements

