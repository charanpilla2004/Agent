"""Thread-Safe Worker Singleton Model Loader (Never Reloads Per Request)."""
import threading
from typing import Dict, Optional

from agents.agent_11_cross_encoder_reranking.app.config.reranker_config import RerankerModelSpec
from agents.agent_11_cross_encoder_reranking.app.models.base_reranker import BaseReranker
from agents.agent_11_cross_encoder_reranking.app.models.bge_reranker import BGEReranker
from agents.agent_11_cross_encoder_reranking.app.models.minilm_reranker import MiniLMReranker


class ModelLoader:
    """Caches instantiated & loaded Cross-Encoder models keyed by (model_id, revision)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._instances: Dict[tuple[str, str], BaseReranker] = {}

    def register_instance(self, spec: RerankerModelSpec, instance: BaseReranker) -> None:
        key = (spec.model_id, spec.model_revision)
        with self._lock:
            self._instances[key] = instance

    def get_or_load(
        self,
        spec: RerankerModelSpec,
        *,
        model_path_override: Optional[str] = None,
        local_files_only: Optional[bool] = None,
    ) -> BaseReranker:
        key = (spec.model_id, spec.model_revision)
        with self._lock:
            existing = self._instances.get(key)
            if existing is not None:
                if not existing.health_check():
                    existing.load_model()
                return existing

            if "minilm" in spec.model_id.lower() or "minilm" in spec.model_name.lower():
                runner: BaseReranker = MiniLMReranker(
                    spec,
                    model_path_override=model_path_override,
                    local_files_only=local_files_only,
                )
            else:
                runner = BGEReranker(
                    spec,
                    model_path_override=model_path_override,
                    local_files_only=local_files_only,
                )
            runner.load_model()
            self._instances[key] = runner
            return runner

    def is_loaded(self, model_id: str, model_revision: str) -> bool:
        with self._lock:
            inst = self._instances.get((model_id, model_revision))
            return bool(inst and inst.health_check())

    def unload_all(self) -> None:
        with self._lock:
            for inst in self._instances.values():
                inst.unload_model()
            self._instances.clear()
