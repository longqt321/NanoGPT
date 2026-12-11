import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """Standard LayerNorm with optional bias."""

    def __init__(self, ndim: int, bias: bool = False, eps: float = 1e-5) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(ndim, eps=eps, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (used in LLaMA/Qwen)."""

    def __init__(self, ndim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(ndim, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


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
