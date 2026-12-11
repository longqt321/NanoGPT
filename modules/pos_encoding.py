import torch
import torch.nn as nn


class LearnedPositionalEmbedding(nn.Module):
    """Absolute learned positional embedding (GPT-2 style)."""

    def __init__(self, block_size: int, n_embd: int) -> None:
        super().__init__()
        self.wpe = nn.Embedding(block_size, n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        pos = torch.arange(0, t, dtype=torch.long, device=x.device)
        return self.wpe(pos)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class RotaryPositionalEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE) applied to Q and K."""

    def __init__(self, head_dim: int, block_size: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(block_size, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t = q.size(2)
        cos = self.cos_cached[:, :, :t, :].to(dtype=q.dtype)
        sin = self.sin_cached[:, :, :t, :].to(dtype=q.dtype)
        q_rot = (q * cos) + (_rotate_half(q) * sin)
        k_rot = (k * cos) + (_rotate_half(k) * sin)
        return q_rot, k_rot


POS_REGISTRY: dict[str, type[nn.Module]] = {
    "learned": LearnedPositionalEmbedding,
    "rope": RotaryPositionalEmbedding,
}


def build_pos_encoding(
    pos_type: str,
    block_size: int,
    n_embd: int,
    n_head: int,
) -> nn.Module:
    if pos_type not in POS_REGISTRY:
        raise ValueError(f"Unknown pos_type={pos_type!r}. Available: {list(POS_REGISTRY)}")
    if pos_type == "learned":
        return LearnedPositionalEmbedding(block_size=block_size, n_embd=n_embd)
    return RotaryPositionalEmbedding(head_dim=n_embd // n_head, block_size=block_size)
