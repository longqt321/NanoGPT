import torch
import torch.nn as nn


class CausalSelfAttention(nn.Module):
    """Multi-Head Causal Self-Attention (MHA)."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        block_size: int,
        dropout: float = 0.0,
        bias: bool = False,
        rope: nn.Module | None = None,
    ) -> None:
        super().__init__()
        raise NotImplementedError("Implement CausalSelfAttention.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input/output shape: (B, T, C)."""
        raise NotImplementedError("Implement CausalSelfAttention.forward")


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention (GQA) with fewer KV heads than Q heads."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        n_kv_head: int,
        block_size: int,
        dropout: float = 0.0,
        bias: bool = False,
        rope: nn.Module | None = None,
    ) -> None:
        super().__init__()
        raise NotImplementedError("Implement GroupedQueryAttention.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input/output shape: (B, T, C)."""
        raise NotImplementedError("Implement GroupedQueryAttention.forward")


ATTN_REGISTRY: dict[str, type[nn.Module]] = {
    "mha": CausalSelfAttention,
    "gqa": GroupedQueryAttention,
}


def build_attention(
    attn_type: str,
    n_embd: int,
    n_head: int,
    block_size: int,
    dropout: float = 0.0,
    bias: bool = False,
    n_kv_head: int | None = None,
    rope: nn.Module | None = None,
) -> nn.Module:
    if attn_type not in ATTN_REGISTRY:
        raise ValueError(f"Unknown attn_type={attn_type!r}. Available: {list(ATTN_REGISTRY)}")
    if attn_type == "mha":
        return CausalSelfAttention(
            n_embd=n_embd,
            n_head=n_head,
            block_size=block_size,
            dropout=dropout,
            bias=bias,
            rope=rope,
        )
    return GroupedQueryAttention(
        n_embd=n_embd,
        n_head=n_head,
        n_kv_head=n_kv_head or n_head,
        block_size=block_size,
        dropout=dropout,
        bias=bias,
        rope=rope,
    )
