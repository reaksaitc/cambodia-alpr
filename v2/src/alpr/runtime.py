"""Device-policy contract only; no CUDA import, probe, allocation or selection on import."""
from dataclasses import dataclass
from typing import Protocol
from .results import ComponentResult


@dataclass(frozen=True)
class DeviceRequest:
    preferred: str = "auto"
    allow_cpu_fallback: bool = True
    strict_research_device: bool = False


@dataclass(frozen=True)
class DeviceSelection:
    requested: str
    actual: str
    fallback_reason: str | None = None


class DeviceResolver(Protocol):
    def select(self, request: DeviceRequest) -> ComponentResult[DeviceSelection]:
        """Future implementation must test runtime capability, not rely on nvidia-smi alone."""
        ...
