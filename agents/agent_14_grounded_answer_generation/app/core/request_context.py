"""Request & Trace Execution Context Carrier for Agent 14."""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class GenerationRequestContext:
    request_id: str
    tenant_id: str
    verified_tenant_id: str
    user_id: Optional[str]
    trace_id: str
    context_package_id: str
