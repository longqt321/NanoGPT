import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from modules import TransformerBlock, build_norm, build_pos_encoding


@dataclass
class GPTConfig:
    block_size: int = 256
    vocab_size: int = 50304
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    bias: bool = False
    norm_type: str = "rmsnorm"  # "layernorm" | "rmsnorm"
    pos_type: str = "rope"  # "learned" | "rope"
    attn_type: str = "mha"  # "mha" | "gqa"
    n_kv_head: int | None = None
    mlp_type: str = "swiglu"  # "gelu" | "swiglu"
    emb_dim: int = 0  # 0 = plain embedding; >0 = factorized (V x emb_dim -> n_embd)


class FactorizedEmbedding(nn.Module):
    """ALBERT-style factorized embedding: V x emb_dim lookup + emb_dim -> C projection."""

    def __init__(self, vocab_size: int, emb_dim: int, n_embd: int) -> None:
        super().__init__()
        self.token = nn.Embedding(vocab_size, emb_dim)
        self.proj = nn.Linear(emb_dim, n_embd, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.proj(self.token(ids))


class TiedFactorizedHead(nn.Module):
    """Output head that reuses the factorized embedding weights (no extra parameters).

    logits = (h @ proj.W^T) @ token.W^T
    """

    def __init__(self, embedding: FactorizedEmbedding) -> None:
        super().__init__()
        self.embedding = embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.linear(x, self.embedding.proj.weight.T)
        return F.linear(hidden, self.embedding.token.weight)


class GPT(nn.Module):
    """Compact GPT with optional factorized embedding and tied output head."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        if config.emb_dim > 0:
            self.wte: nn.Module = FactorizedEmbedding(
                config.vocab_size, config.emb_dim, config.n_embd
            )
            self.lm_head: nn.Module = TiedFactorizedHead(self.wte)  # type: ignore[arg-type]
        else:
            self.wte = nn.Embedding(config.vocab_size, config.n_embd)
            self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
            self.lm_head.weight = self.wte.weight  # weight tying

        pos_enc = build_pos_encoding(
            pos_type=config.pos_type,
            block_size=config.block_size,
            n_embd=config.n_embd,
            n_head=config.n_head,
        )
        self.wpe = pos_enc if config.pos_type == "learned" else None
        rope = pos_enc if config.pos_type == "rope" else None

        self.drop = nn.Dropout(config.dropout)
        self.h = nn.ModuleList(
            [
                TransformerBlock(
                    n_embd=config.n_embd,
                    n_head=config.n_head,
                    block_size=config.block_size,
                    dropout=config.dropout,
                    bias=config.bias,
                    norm_type=config.norm_type,
                    attn_type=config.attn_type,
                    mlp_type=config.mlp_type,
                    n_kv_head=config.n_kv_head,
                    rope=rope,
                )
                for _ in range(config.n_layer)
            ]
        )
        self.ln_f = build_norm(config.norm_type, ndim=config.n_embd, bias=config.bias)

        self.apply(self._init_weights)
        for name, param in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, t = idx.shape
        if t > self.config.block_size:
            raise ValueError(f"Sequence length {t} > block_size {self.config.block_size}")

        x = self.wte(idx)
        if self.wpe is not None:
            x = x + self.wpe(x)
        x = self.drop(x)

        for block in self.h:
            x = block(x)
        x = self.ln_f(x)

        if targets is None:
            logits = self.lm_head(x[:, [-1], :])
            return logits, None

        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        return logits, loss
