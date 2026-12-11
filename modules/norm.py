import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """Pure PyTorch LayerNorm with optional bias."""

    def __init__(self, ndim: int, bias: bool = False, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        mean = x_fp32.mean(dim=-1, keepdim=True)
        var = ((x_fp32 - mean) ** 2).mean(dim=-1, keepdim=True)
        normed = ((x_fp32 - mean) * torch.rsqrt(var + self.eps)).to(x.dtype)
        out = normed * self.weight
        if self.bias is not None:
            out = out + self.bias
        return out


class RMSNorm(nn.Module):
    """Pure PyTorch Root Mean Square Layer Normalization (LLaMA/Qwen style)."""

    def __init__(self, ndim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(ndim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * inv_rms).to(x.dtype) * self.weight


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
