"""Tenant-Configurable Authority, Freshness, Sufficiency & Contradiction Resolution Policies."""
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class SufficiencyWeights:
    """Default configurable scoring weights totaling 1.00."""

    coverage: float = 0.25
    relevance: float = 0.30
    consistency: float = 0.15
    authority: float = 0.10
    freshness: float = 0.10
    diversity: float = 0.10

    def normalized(self) -> Dict[str, float]:
        total = (
            self.coverage
            + self.relevance
            + self.consistency
            + self.authority
            + self.freshness
            + self.diversity
        )
        if total <= 0:
            return {
                "coverage": 0.25,
                "relevance": 0.30,
                "consistency": 0.15,
                "authority": 0.10,
                "freshness": 0.10,
                "diversity": 0.10,
            }
        return {
            "coverage": self.coverage / total,
            "relevance": self.relevance / total,
            "consistency": self.consistency / total,
            "authority": self.authority / total,
            "freshness": self.freshness / total,
            "diversity": self.diversity / total,
        }


DEFAULT_AUTHORITY_TIERS: Dict[str, int] = {
    "STATUTORY_LAW": 1,
    "REGULATORY_DIRECTIVE": 1,
    "BOARD_APPROVED_POLICY": 2,
    "OFFICIAL_POLICY": 2,
    "EXECUTED_CONTRACT": 2,
    "MSA": 2,
    "SOW": 3,
    "SOP": 3,
    "HANDBOOK": 3,
    "APPROVED_SPEC": 3,
    "INTERNAL_WIKI": 4,
    "KB_ARTICLE": 4,
    "MEMO": 4,
    "MEETING_NOTE": 5,
    "DRAFT": 6,
    "UNAPPROVED": 6,
    "UNKNOWN": 5,
}

# Max age in days per document type before freshness decays (configurable per tenant)
DEFAULT_FRESHNESS_MAX_AGE_DAYS: Dict[str, int] = {
    "STATUTORY_LAW": 1825,
    "OFFICIAL_POLICY": 730,
    "HR_POLICY": 365,
    "LEAVE_POLICY": 365,
    "FINANCE_REPORT": 180,
    "TAX_CIRCULAR": 365,
    "PRODUCT_PRICING": 90,
    "SOP": 540,
    "HANDBOOK": 365,
    "CONTRACT": 1095,
    "DRAFT": 30,
    "MEETING_NOTE": 60,
    "DEFAULT": 365,
}


@dataclass(frozen=True)
class TenantPolicyConfig:
    """Policy bundle resolved per tenant (supports runtime overrides without code edits)."""

    tenant_id: str
    policy_version: str = "v1.0.0"
    weights: SufficiencyWeights = field(default_factory=SufficiencyWeights)
    authority_tiers: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_AUTHORITY_TIERS))
    freshness_max_age_days: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_FRESHNESS_MAX_AGE_DAYS))
    allow_draft_when_no_approved: bool = False
    allow_expired_for_historical_queries: bool = True
    require_authority_for_compliance: bool = True
    crag_correct_threshold: float = 0.68
    crag_incorrect_threshold: float = 0.35
    allow_partial_answer: bool = True
    contradiction_resolution_hierarchy: List[str] = field(
        default_factory=lambda: [
            "effective_date",
            "jurisdiction_or_scope",
            "exception_or_condition",
            "approval_status",
            "authority_level",
            "document_version",
            "supersession_status",
        ]
    )


class PolicyRegistry:
    """In-memory tenant-scoped policy store with safe default fallback."""

    def __init__(self) -> None:
        self._overrides: Dict[str, TenantPolicyConfig] = {}

    def register_tenant_policy(self, policy: TenantPolicyConfig) -> None:
        self._overrides[policy.tenant_id] = policy

    def get_policy(self, tenant_id: str, override: Optional[Dict] = None) -> TenantPolicyConfig:
        base = self._overrides.get(tenant_id, TenantPolicyConfig(tenant_id=tenant_id))
        if not override:
            return base
        weights = base.weights
        if isinstance(override.get("weights"), dict):
            w = override["weights"]
            weights = SufficiencyWeights(
                coverage=float(w.get("coverage", weights.coverage)),
                relevance=float(w.get("relevance", weights.relevance)),
                consistency=float(w.get("consistency", weights.consistency)),
                authority=float(w.get("authority", weights.authority)),
                freshness=float(w.get("freshness", weights.freshness)),
                diversity=float(w.get("diversity", weights.diversity)),
            )
        tiers = dict(base.authority_tiers)
        if isinstance(override.get("authority_tiers"), dict):
            for k, v in override["authority_tiers"].items():
                tiers[str(k).upper()] = int(v)
        fresh = dict(base.freshness_max_age_days)
        if isinstance(override.get("freshness_max_age_days"), dict):
            for k, v in override["freshness_max_age_days"].items():
                fresh[str(k).upper()] = int(v)
        return TenantPolicyConfig(
            tenant_id=tenant_id,
            policy_version=str(override.get("policy_version", base.policy_version)),
            weights=weights,
            authority_tiers=tiers,
            freshness_max_age_days=fresh,
            allow_draft_when_no_approved=bool(override.get("allow_draft_when_no_approved", base.allow_draft_when_no_approved)),
            allow_expired_for_historical_queries=bool(override.get("allow_expired_for_historical_queries", base.allow_expired_for_historical_queries)),
            require_authority_for_compliance=bool(override.get("require_authority_for_compliance", base.require_authority_for_compliance)),
            crag_correct_threshold=float(override.get("crag_correct_threshold", base.crag_correct_threshold)),
            crag_incorrect_threshold=float(override.get("crag_incorrect_threshold", base.crag_incorrect_threshold)),
            allow_partial_answer=bool(override.get("allow_partial_answer", base.allow_partial_answer)),
        )


policy_registry = PolicyRegistry()
