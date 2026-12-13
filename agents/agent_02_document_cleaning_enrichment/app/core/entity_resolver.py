"""Entity resolution and deduplication across multiple document mentions."""
import re
from agents.agent_02_document_cleaning_enrichment.app.schemas.entity_schema import (
    EntityCategory,
    ExtractedEntity,
    ResolvedEntity,
)


class EntityResolver:
    """Groups surface entity mentions into canonical entities with aliases and frequency counts."""

    CORP_SUFFIXES = re.compile(r"\b(pvt\s+ltd|private\s+limited|ltd|limited|llc|inc|corp|corporation|gmbh)\b", re.IGNORECASE)

    @classmethod
    def resolve_entities(cls, entities: list[ExtractedEntity]) -> list[ResolvedEntity]:
        """Clusters extracted entities by category and fuzzy/stem canonical key."""
        if not entities:
            return []

        # Group by Category -> Canonical Key -> Group
        grouped: dict[tuple[EntityCategory, str], list[ExtractedEntity]] = {}

        for ent in entities:
            canon_key = cls._compute_canonical_key(ent.text, ent.type)
            group_id = (ent.type, canon_key)
            grouped.setdefault(group_id, []).append(ent)

        resolved_list: list[ResolvedEntity] = []

        for (category, canon_key), mentions in grouped.items():
            # Pick the longest/most formal mention as the canonical representation
            canonical_name = max(mentions, key=lambda m: len(m.text)).text
            aliases = sorted(list({m.text for m in mentions if m.text != canonical_name}))
            pages = sorted(list({m.page for m in mentions}))

            # Pick normalized_value from mention if available
            norm_val = next((m.normalized_value for m in mentions if m.normalized_value), canonical_name)

            resolved_list.append(
                ResolvedEntity(
                    canonical_name=canonical_name,
                    type=category,
                    normalized_value=norm_val,
                    aliases=aliases,
                    mention_count=len(mentions),
                    pages=pages,
                    confidence=0.95,
                )
            )

        return resolved_list

    @classmethod
    def _compute_canonical_key(cls, text: str, category: EntityCategory) -> str:
        """Derives a normalized grouping key."""
        cleaned = text.strip().lower()
        if category == EntityCategory.ORGANIZATION:
            cleaned = cls.CORP_SUFFIXES.sub("", cleaned)
            cleaned = re.sub(r"[^\w\s]", "", cleaned)
            return " ".join(cleaned.split())
        elif category in (EntityCategory.INVOICE_NUMBER, EntityCategory.PURCHASE_ORDER, EntityCategory.TAX_ID):
            return re.sub(r"[-_:\s]", "", cleaned)
        elif category == EntityCategory.MONEY:
            return re.sub(r"[^\d.]", "", cleaned)
        elif category == EntityCategory.DATE:
            return re.sub(r"[^\w]", "", cleaned)

        return cleaned

