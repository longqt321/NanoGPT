import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """Standard LayerNorm with optional bias."""

    def __init__(self, ndim: int, bias: bool = False, eps: float = 1e-5) -> None:
        super().__init__()
        raise NotImplementedError("Implement LayerNorm.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input/output shape: (B, T, C)."""
        raise NotImplementedError("Implement LayerNorm.forward")


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (used in LLaMA/Qwen)."""

    def __init__(self, ndim: int, eps: float = 1e-6) -> None:
        super().__init__()
        raise NotImplementedError("Implement RMSNorm.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input/output shape: (B, T, C)."""
        raise NotImplementedError("Implement RMSNorm.forward")


NORM_REGISTRY: dict[str, type[nn.Module]] = {
    "layernorm": LayerNorm,
    "rmsnorm": RMSNorm,
}


def build_norm(norm_type: str, ndim: int, bias: bool = False) -> nn.Module:
    if norm_type not in NORM_REGISTRY:
        raise ValueError(f"Unknown norm_type={norm_type!r}. Available: {list(NORM_REGISTRY)}")
    if norm_type == "layernorm":
        return LayerNorm(ndim=ndim, bias=bias)
    return RMSNorm(ndim=ndim)
