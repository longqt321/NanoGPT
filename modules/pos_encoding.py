import torch
import torch.nn as nn


class LearnedPositionalEmbedding(nn.Module):
    """Absolute learned positional embedding (GPT-2 style)."""

    def __init__(self, block_size: int, n_embd: int) -> None:
        super().__init__()
        raise NotImplementedError("Implement LearnedPositionalEmbedding.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return positional embeddings for sequence length T, shape (1, T, C) or (T, C)."""
        raise NotImplementedError("Implement LearnedPositionalEmbedding.forward")


class RotaryPositionalEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE) applied to Q and K."""

    def __init__(self, head_dim: int, block_size: int, base: float = 10000.0) -> None:
        super().__init__()
        raise NotImplementedError("Implement RotaryPositionalEmbedding.__init__")

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate Q and K of shape (B, n_head, T, head_dim)."""
        raise NotImplementedError("Implement RotaryPositionalEmbedding.forward")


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
