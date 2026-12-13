"""Production PyTorch HuggingFace Cross-Encoder Implementation (BGE Reranker v2 M3 & Shared Base)."""
import math
from pathlib import Path
from typing import Any, List, Optional, Tuple
import torch

from agents.agent_11_cross_encoder_reranking.app.config.reranker_config import RerankerModelSpec
from agents.agent_11_cross_encoder_reranking.app.config.settings import settings
from agents.agent_11_cross_encoder_reranking.app.exceptions import (
    InferenceExecutionError,
    ModelUnavailableError,
)
from agents.agent_11_cross_encoder_reranking.app.models.base_reranker import BaseReranker
from agents.agent_11_cross_encoder_reranking.app.schemas.model_schema import RerankerModelInfo


def resolve_device(requested: str = "auto") -> str:
    req = (requested or "auto").strip().lower()
    if req != "auto":
        return req
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class TransformersCrossEncoder(BaseReranker):
    """Thread-safe PyTorch AutoModelForSequenceClassification Cross-Encoder runner."""

    def __init__(
        self,
        spec: RerankerModelSpec,
        *,
        device: Optional[str] = None,
        local_files_only: Optional[bool] = None,
        model_path_override: Optional[str] = None,
    ):
        self.spec = spec
        self.device = resolve_device(device or settings.MODEL_DEVICE)
        self.local_files_only = settings.LOCAL_FILES_ONLY if local_files_only is None else local_files_only
        self.model_path_override = model_path_override
        self._tokenizer: Any = None
        self._model: Any = None
        self._loaded: bool = False

    def load_model(self) -> None:
        if self._loaded and self._model is not None and self._tokenizer is not None:
            return
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            source = self.model_path_override or self.spec.model_name
            is_local_dir = bool(self.model_path_override and Path(self.model_path_override).exists())

            tok_kwargs: dict[str, Any] = {"local_files_only": self.local_files_only}
            mod_kwargs: dict[str, Any] = {"local_files_only": self.local_files_only}
            if not is_local_dir:
                tok_kwargs["revision"] = self.spec.tokenizer_revision
                mod_kwargs["revision"] = self.spec.model_revision

            self._tokenizer = AutoTokenizer.from_pretrained(source, **tok_kwargs)
            self._model = AutoModelForSequenceClassification.from_pretrained(source, **mod_kwargs)
            self._model.eval()
            self._model.to(self.device)

            if self.spec.precision == "fp16" and self.device == "cuda":
                self._model.half()
            elif self.spec.precision == "bf16" and self.device in {"cuda", "cpu"}:
                self._model.to(dtype=torch.bfloat16)

            self._loaded = True
        except Exception as exc:
            self._loaded = False
            self._model = None
            self._tokenizer = None
            raise ModelUnavailableError(
                f"Unable to initialize Cross-Encoder '{self.spec.model_name}' (rev={self.spec.model_revision}): {exc}",
                retryable=False,
            ) from exc

    def get_tokenizer(self) -> Optional[Any]:
        return self._tokenizer

    def predict(self, query: str, document: str) -> float:
        scores = self.predict_batch([(query, document)])
        return scores[0]

    def predict_batch(self, pairs: List[Tuple[str, str]]) -> List[float]:
        if not pairs:
            return []
        if not self._loaded or self._model is None or self._tokenizer is None:
            self.load_model()

        queries = [p[0] for p in pairs]
        docs = [p[1] for p in pairs]

        try:
            with torch.inference_mode():
                encoded = self._tokenizer(
                    queries,
                    docs,
                    padding=True,
                    truncation=True,
                    max_length=self.spec.max_seq_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                outputs = self._model(**encoded)
                logits = outputs.logits

                if logits.ndim == 2:
                    raw_tensor = logits[:, 0] if logits.shape[1] == 1 else logits[:, -1]
                elif logits.ndim == 1:
                    raw_tensor = logits
                else:
                    raise InferenceExecutionError(
                        f"Unexpected logit shape {tuple(logits.shape)} from model '{self.spec.model_id}'.",
                        retryable=False,
                    )

                values = [float(x) for x in raw_tensor.detach().cpu().tolist()]
                if len(values) != len(pairs):
                    raise InferenceExecutionError(
                        f"Batch prediction size mismatch: expected {len(pairs)}, got {len(values)}.",
                        retryable=False,
                    )
                for idx, val in enumerate(values):
                    if math.isnan(val) or math.isinf(val):
                        raise InferenceExecutionError(
                            f"Cross-Encoder produced non-finite score at index {idx}.",
                            retryable=False,
                        )
                return values
        except InferenceExecutionError:
            raise
        except RuntimeError as exc:
            msg = str(exc).lower()
            is_oom = "out of memory" in msg or "cuda error" in msg
            raise InferenceExecutionError(
                f"Runtime error during Cross-Encoder batch inference: {exc}",
                retryable=is_oom,
            ) from exc
        except Exception as exc:
            raise InferenceExecutionError(
                f"Cross-Encoder batch inference failed: {exc}",
                retryable=True,
            ) from exc

    def get_model_info(self) -> RerankerModelInfo:
        return RerankerModelInfo(
            model_id=self.spec.model_id,
            model_name=self.spec.model_name,
            model_revision=self.spec.model_revision,
            tokenizer_revision=self.spec.tokenizer_revision,
            max_seq_length=self.spec.max_seq_length,
            precision=self.spec.precision,
            device=self.device,
            provider=self.spec.provider,
            status=self.spec.status.value,
            loaded=self._loaded,
            config_version=self.spec.config_version,
        )

    def health_check(self) -> bool:
        return bool(self._loaded and self._model is not None and self._tokenizer is not None)

    def unload_model(self) -> None:
        self._model = None
        self._tokenizer = None
        self._loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class BGEReranker(TransformersCrossEncoder):
    """Concrete runner specialized for BAAI/bge-reranker-v2-m3."""
