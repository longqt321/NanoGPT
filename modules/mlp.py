import torch
import torch.nn as nn
import torch.nn.functional as F


class GELUMLP(nn.Module):
    """Standard GPT-2 Feed-Forward Network (Linear -> GELU -> Linear)."""

    def __init__(self, n_embd: int, dropout: float = 0.0, bias: bool = False) -> None:
        super().__init__()
        self.c_fc = nn.Linear(n_embd, 4 * n_embd, bias=bias)
        self.c_proj = nn.Linear(4 * n_embd, n_embd, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.c_fc(x), approximate="tanh")
        return self.dropout(self.c_proj(x))


class SwiGLUMLP(nn.Module):
    """SwiGLU Feed-Forward Network (used in LLaMA/Mistral/Qwen)."""

    def __init__(self, n_embd: int, dropout: float = 0.0, bias: bool = False) -> None:
        super().__init__()
        hidden_dim = ((int(8 * n_embd / 3) + 63) // 64) * 64
        self.w_gate = nn.Linear(n_embd, hidden_dim, bias=bias)
        self.w_up = nn.Linear(n_embd, hidden_dim, bias=bias)
        self.c_proj = nn.Linear(hidden_dim, n_embd, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.dropout(self.c_proj(x))


MLP_REGISTRY: dict[str, type[nn.Module]] = {
    "gelu": GELUMLP,
    "swiglu": SwiGLUMLP,
}


def build_mlp(mlp_type: str, n_embd: int, dropout: float = 0.0, bias: bool = False) -> nn.Module:
    if mlp_type not in MLP_REGISTRY:
        raise ValueError(f"Unknown mlp_type={mlp_type!r}. Available: {list(MLP_REGISTRY)}")
    return MLP_REGISTRY[mlp_type](n_embd=n_embd, dropout=dropout, bias=bias)
