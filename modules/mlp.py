import torch
import torch.nn as nn


class GELUMLP(nn.Module):
    """Standard GPT-2 Feed-Forward Network (Linear -> GELU -> Linear)."""

    def __init__(self, n_embd: int, dropout: float = 0.0, bias: bool = False) -> None:
        super().__init__()
        raise NotImplementedError("Implement GELUMLP.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input/output shape: (B, T, C)."""
        raise NotImplementedError("Implement GELUMLP.forward")


class SwiGLUMLP(nn.Module):
    """SwiGLU Feed-Forward Network (used in LLaMA/Mistral/Qwen)."""

    def __init__(self, n_embd: int, dropout: float = 0.0, bias: bool = False) -> None:
        super().__init__()
        raise NotImplementedError("Implement SwiGLUMLP.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input/output shape: (B, T, C)."""
        raise NotImplementedError("Implement SwiGLUMLP.forward")


MLP_REGISTRY: dict[str, type[nn.Module]] = {
    "gelu": GELUMLP,
    "swiglu": SwiGLUMLP,
}


def build_mlp(mlp_type: str, n_embd: int, dropout: float = 0.0, bias: bool = False) -> nn.Module:
    if mlp_type not in MLP_REGISTRY:
        raise ValueError(f"Unknown mlp_type={mlp_type!r}. Available: {list(MLP_REGISTRY)}")
    return MLP_REGISTRY[mlp_type](n_embd=n_embd, dropout=dropout, bias=bias)
