"""Memory & Device Resource Monitor (Zero Optional External Dependencies)."""
import resource
import sys
import torch

from agents.agent_11_cross_encoder_reranking.app.schemas.model_schema import ResourceSnapshot


class ResourceMonitor:
    """Captures process RSS & CUDA memory telemetry cleanly via Python stdlib + PyTorch."""

    @staticmethod
    def capture(device: str = "cpu") -> ResourceSnapshot:
        # macOS ru_maxrss is in bytes; Linux ru_maxrss is in kilobytes
        raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mb = raw_rss / (1024.0 * 1024.0) if sys.platform == "darwin" else raw_rss / 1024.0
        cuda_mb = None
        if device.startswith("cuda") and torch.cuda.is_available():
            cuda_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
        return ResourceSnapshot(
            current_memory_mb=round(peak_mb, 2),
            peak_memory_mb=round(peak_mb, 2),
            device=device,
            cuda_allocated_mb=cuda_mb,
        )
