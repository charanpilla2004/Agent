"""Residency, Privacy & Capability-Aware Provider Fallback Policy Manager."""
from typing import List, Optional

from agents.agent_14_grounded_answer_generation.app.config import settings
from agents.agent_14_grounded_answer_generation.app.models.request_models import Agent14GenerateRequest
from agents.agent_14_grounded_answer_generation.app.providers.provider_factory import ProviderFactory


class FallbackManager:
    """Selects ordered fallback providers respecting tenant data residency, privacy allowlists & capability limits."""

    @staticmethod
    def resolve_provider_chain(
        *,
        factory: ProviderFactory,
        request: Agent14GenerateRequest,
        requested_provider: Optional[str],
        requested_model: Optional[str],
        min_context_window: int = 2048,
    ) -> List[tuple[str, str]]:
        cfg = request.generation_config
        allowed_set = {
            p.strip().lower()
            for p in (cfg.allowed_providers if cfg.allowed_providers is not None else settings.DEFAULT_ALLOWED_PROVIDERS)
            if p.strip()
        }
        local_only = (
            cfg.local_only_residency
            if cfg.local_only_residency is not None
            else settings.LOCAL_ONLY_DATA_RESIDENCY
        )

        primary = (requested_provider or settings.DEFAULT_PROVIDER).strip().lower()
        candidates = [primary] + [
            p for p in settings.FALLBACK_PROVIDERS if p != primary
        ]
        if cfg.allowed_providers:
            for ap in cfg.allowed_providers:
                ap_norm = ap.strip().lower()
                if ap_norm and ap_norm not in candidates:
                    candidates.append(ap_norm)

        chain: List[tuple[str, str]] = []
        for pname in candidates:
            if pname not in allowed_set:
                continue
            try:
                prov = factory.get_provider(pname)
            except Exception:
                continue
            target_model = factory.resolve_model(pname, requested_model if pname == primary else None)
            caps = prov.get_model_capabilities(target_model)
            if local_only and not caps.local_only:
                continue
            if caps.context_window < min_context_window:
                continue
            chain.append((pname, target_model))

        return chain
