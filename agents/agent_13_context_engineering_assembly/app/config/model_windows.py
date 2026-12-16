"""Model Context Windows & Default Tokenizer Mapping for Agent 13."""
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ModelContextSpec:
    model_name: str
    provider: str
    context_window: int
    default_output_reserve: int
    safety_margin: int
    preferred_ordering: str  # lost_in_the_middle | relevance_desc | structural | chronological
    tokenizer_family: str


MODEL_SPECS: Dict[str, ModelContextSpec] = {
    "gemini-1.5-flash": ModelContextSpec(
        model_name="gemini-1.5-flash",
        provider="google_gemini",
        context_window=32768,
        default_output_reserve=2048,
        safety_margin=512,
        preferred_ordering="lost_in_the_middle",
        tokenizer_family="sentencepiece_approx",
    ),
    "gemini-1.5-pro": ModelContextSpec(
        model_name="gemini-1.5-pro",
        provider="google_gemini",
        context_window=65536,
        default_output_reserve=4096,
        safety_margin=1024,
        preferred_ordering="lost_in_the_middle",
        tokenizer_family="sentencepiece_approx",
    ),
    "gpt-4o": ModelContextSpec(
        model_name="gpt-4o",
        provider="openai",
        context_window=32768,
        default_output_reserve=2048,
        safety_margin=512,
        preferred_ordering="lost_in_the_middle",
        tokenizer_family="cl100k_approx",
    ),
    "qwen/qwen3.8-27b": ModelContextSpec(
        model_name="qwen/qwen3.8-27b",
        provider="groq",
        context_window=32768,
        default_output_reserve=2048,
        safety_margin=512,
        preferred_ordering="relevance_desc",
        tokenizer_family="bpe_approx",
    ),
    "openai/gpt-oss-120b": ModelContextSpec(
        model_name="openai/gpt-oss-120b",
        provider="groq",
        context_window=32768,
        default_output_reserve=2048,
        safety_margin=512,
        preferred_ordering="relevance_desc",
        tokenizer_family="bpe_approx",
    ),
    "openai/gpt-oss-20b": ModelContextSpec(
        model_name="openai/gpt-oss-20b",
        provider="groq",
        context_window=32768,
        default_output_reserve=2048,
        safety_margin=512,
        preferred_ordering="relevance_desc",
        tokenizer_family="bpe_approx",
    ),
    "gemini-3.1-flash-lite-preview": ModelContextSpec(
        model_name="gemini-3.1-flash-lite-preview",
        provider="google_gemini",
        context_window=32768,
        default_output_reserve=2048,
        safety_margin=512,
        preferred_ordering="lost_in_the_middle",
        tokenizer_family="sentencepiece_approx",
    ),
}


def resolve_model_spec(model_name: str, override_window: int | None = None) -> ModelContextSpec:
    key = (model_name or "gemini-1.5-flash").strip().lower()
    base = MODEL_SPECS.get(
        key,
        ModelContextSpec(
            model_name=model_name or "gemini-1.5-flash",
            provider="generic",
            context_window=16384,
            default_output_reserve=1536,
            safety_margin=384,
            preferred_ordering="lost_in_the_middle",
            tokenizer_family="bpe_approx",
        ),
    )
    if override_window and override_window >= 128:
        reserve = min(base.default_output_reserve, max(64, override_window // 6))
        margin = min(base.safety_margin, max(16, override_window // 16))
        return ModelContextSpec(
            model_name=base.model_name,
            provider=base.provider,
            context_window=override_window,
            default_output_reserve=reserve,
            safety_margin=margin,
            preferred_ordering=base.preferred_ordering,
            tokenizer_family=base.tokenizer_family,
        )
    return base
