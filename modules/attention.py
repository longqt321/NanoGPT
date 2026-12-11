import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Multi-Head Causal Self-Attention (MHA) using PyTorch SDPA / FlashAttention."""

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
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.dropout = dropout
        self.rope = rope

        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=bias)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=bias)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.c_attn(x).split(c, dim=2)
        q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)

        if self.rope is not None:
            q, k = self.rope(q, k)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.resid_dropout(self.c_proj(y))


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
        assert n_embd % n_head == 0
        assert n_head % n_kv_head == 0
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.n_rep = n_head // n_kv_head
        self.head_dim = n_embd // n_head
        self.dropout = dropout
        self.rope = rope

        self.q_proj = nn.Linear(n_embd, n_head * self.head_dim, bias=bias)
        self.kv_proj = nn.Linear(n_embd, 2 * n_kv_head * self.head_dim, bias=bias)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=bias)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q = self.q_proj(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k, v = self.kv_proj(x).split(self.n_kv_head * self.head_dim, dim=2)
        k = k.view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)

        if self.rope is not None:
            q, k = self.rope(q, k)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.resid_dropout(self.c_proj(y))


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
