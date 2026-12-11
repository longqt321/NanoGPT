from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class GPTConfig:
    block_size: int = 256
    vocab_size: int = 50304
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    bias: bool = False
    # Plug-and-play module variants for ablation / comparison
    norm_type: str = "layernorm"  # "layernorm" | "rmsnorm"
    pos_type: str = "learned"  # "learned" | "rope"
    attn_type: str = "mha"  # "mha" | "gqa"
    n_kv_head: int | None = None  # used by GQA
    mlp_type: str = "gelu"  # "gelu" | "swiglu"


class GPT(nn.Module):
    """GPT language model skeleton. Assemble blocks from `modules/` here."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        raise NotImplementedError("Implement GPT.__init__ in model.py")

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return (logits, loss). Loss is cross-entropy when targets is provided."""
        raise NotImplementedError("Implement GPT.forward in model.py")
