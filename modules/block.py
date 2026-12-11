import torch
import torch.nn as nn

from modules.attention import build_attention
from modules.mlp import build_mlp
from modules.norm import build_norm


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer Block assembled from registry builders."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        block_size: int,
        dropout: float = 0.0,
        bias: bool = False,
        norm_type: str = "layernorm",
        attn_type: str = "mha",
        mlp_type: str = "gelu",
        n_kv_head: int | None = None,
        rope: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.ln_1 = build_norm(norm_type, ndim=n_embd, bias=bias)
        self.attn = build_attention(
            attn_type=attn_type,
            n_embd=n_embd,
            n_head=n_head,
            block_size=block_size,
            dropout=dropout,
            bias=bias,
            n_kv_head=n_kv_head,
            rope=rope,
        )
        self.ln_2 = build_norm(norm_type, ndim=n_embd, bias=bias)
        self.mlp = build_mlp(mlp_type=mlp_type, n_embd=n_embd, dropout=dropout, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input/output shape: (B, T, C)."""
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x
