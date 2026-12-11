import math

import torch
import torch.nn as nn


def _pure_dropout(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    if not training or p <= 0.0:
        return x
    keep_prob = 1.0 - p
    mask = (torch.rand_like(x) < keep_prob).to(x.dtype) / keep_prob
    return x * mask


def _causal_sdpa_pure(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal_mask: torch.Tensor,
    dropout_p: float,
    training: bool,
) -> torch.Tensor:
    """Explicit scaled dot-product attention with causal mask (no F.sdpa)."""
    t = q.size(-2)
    scale = 1.0 / math.sqrt(q.size(-1))
    scores = (q @ k.transpose(-2, -1)) * scale
    scores = scores.masked_fill(causal_mask[:, :, :t, :t] == 0, float("-inf"))
    attn = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    attn = _pure_dropout(attn, dropout_p, training)
    return attn @ v


class CausalSelfAttention(nn.Module):
    """Pure PyTorch Multi-Head Causal Self-Attention (MHA)."""

    causal_mask: torch.Tensor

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
        mask = torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.c_attn(x).split(c, dim=2)
        q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)

        if self.rope is not None:
            q, k = self.rope(q, k)

        y = _causal_sdpa_pure(q, k, v, self.causal_mask, self.dropout, self.training)
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return _pure_dropout(self.c_proj(y), self.dropout, self.training)


class GroupedQueryAttention(nn.Module):
    """Pure PyTorch Grouped-Query Attention (GQA)."""

    causal_mask: torch.Tensor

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
        mask = torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
        self.register_buffer("causal_mask", mask, persistent=False)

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

        y = _causal_sdpa_pure(q, k, v, self.causal_mask, self.dropout, self.training)
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return _pure_dropout(self.c_proj(y), self.dropout, self.training)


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
