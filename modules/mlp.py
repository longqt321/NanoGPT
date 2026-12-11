import math

import torch
import torch.nn as nn


def _pure_dropout(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    if not training or p <= 0.0:
        return x
    keep_prob = 1.0 - p
    mask = (torch.rand_like(x) < keep_prob).to(x.dtype) / keep_prob
    return x * mask


class GELUMLP(nn.Module):
    """Pure PyTorch GPT-2 Feed-Forward Network (explicit tanh GELU)."""

    def __init__(self, n_embd: int, dropout: float = 0.0, bias: bool = False) -> None:
        super().__init__()
        self.dropout = dropout
        self.c_fc = nn.Linear(n_embd, 4 * n_embd, bias=bias)
        self.c_proj = nn.Linear(4 * n_embd, n_embd, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c_fc(x)
        h = 0.5 * h * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (h + 0.044715 * h.pow(3))))
        return _pure_dropout(self.c_proj(h), self.dropout, self.training)


class SwiGLUMLP(nn.Module):
    """Pure PyTorch SwiGLU Feed-Forward Network (explicit SiLU = x * sigmoid(x))."""

    def __init__(self, n_embd: int, dropout: float = 0.0, bias: bool = False) -> None:
        super().__init__()
        self.dropout = dropout
        hidden_dim = ((int(8 * n_embd / 3) + 63) // 64) * 64
        self.w_gate = nn.Linear(n_embd, hidden_dim, bias=bias)
        self.w_up = nn.Linear(n_embd, hidden_dim, bias=bias)
        self.c_proj = nn.Linear(hidden_dim, n_embd, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.w_gate(x)
        silu_gate = gate * torch.sigmoid(gate)
        h = silu_gate * self.w_up(x)
        return _pure_dropout(self.c_proj(h), self.dropout, self.training)


MLP_REGISTRY: dict[str, type[nn.Module]] = {
    "gelu": GELUMLP,
    "swiglu": SwiGLUMLP,
}


def build_mlp(mlp_type: str, n_embd: int, dropout: float = 0.0, bias: bool = False) -> nn.Module:
    if mlp_type not in MLP_REGISTRY:
        raise ValueError(f"Unknown mlp_type={mlp_type!r}. Available: {list(MLP_REGISTRY)}")
    return MLP_REGISTRY[mlp_type](n_embd=n_embd, dropout=dropout, bias=bias)
