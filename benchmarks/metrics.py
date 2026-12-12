import math
from pathlib import Path
from typing import Any

import torch
import yaml

from data import create_dataloaders


def measure_tokens_per_byte(config_path: Path, max_rows: int = 2000) -> float:
    from datasets import load_dataset

    from prepare_data import load_encoder

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))["data"]
    enc, _ = load_encoder(cfg)
    ds = load_dataset(cfg["dataset_name"], split="train")
    ds = ds.select(range(min(max_rows, len(ds))))

    text_bytes = 0
    text_tokens = 0
    batch: list[str] = []
    for row in ds:
        batch.append(row["text"])
        if len(batch) >= 256:
            text_bytes += sum(len(t.encode("utf-8")) for t in batch)
            text_tokens += _count_tokens(enc, batch)
            batch.clear()
    if batch:
        text_bytes += sum(len(t.encode("utf-8")) for t in batch)
        text_tokens += _count_tokens(enc, batch)

    if text_bytes == 0:
        raise ValueError("no sample text to measure tokens/byte")
    return text_tokens / text_bytes


def _count_tokens(enc: Any, texts: list[str]) -> int:
    if hasattr(enc, "encode_ordinary_batch"):
        return sum(len(ids) for ids in enc.encode_ordinary_batch(texts))
    return sum(len(ids) for ids in enc.encode_batch(texts))


@torch.no_grad()
def evaluate_val_loss(
    model: torch.nn.Module,
    data_dir: Path,
    block_size: int,
    batch_size: int,
    device: torch.device,
    max_batches: int = 50,
) -> float:
    _, val_loader = create_dataloaders(
        data_dir=data_dir,
        block_size=block_size,
        batch_size=batch_size,
        num_workers=0,
        pin_memory=False,
    )
    model.eval()
    losses: list[float] = []
    for i, (x, y) in enumerate(val_loader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        losses.append(float(loss.item()))
    model.train()
    if not losses:
        raise ValueError("val loader produced no batches")
    return sum(losses) / len(losses)


def val_loss_to_metrics(val_loss: float, tokens_per_byte: float) -> dict[str, float]:
    return {
        "val_loss": round(val_loss, 4),
        "perplexity": round(math.exp(min(val_loss, 50.0)), 2),
        "bits_per_byte": round(val_loss / math.log(2) / tokens_per_byte, 4),
        "tokens_per_byte": round(tokens_per_byte, 4),
    }
