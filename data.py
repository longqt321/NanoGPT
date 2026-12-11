from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class TokenMemmapDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Memory-mapped uint16 token dataset yielding (x, y) blocks."""

    def __init__(self, bin_path: Path, block_size: int) -> None:
        if not bin_path.exists():
            raise FileNotFoundError(
                f"Missing {bin_path}. Run `python prepare_data.py` first."
            )
        self.bin_path = bin_path
        self.block_size = block_size
        self._data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self._num_chunks = (len(self._data) - 1) // block_size
        if self._num_chunks <= 0:
            raise ValueError(f"{bin_path} has fewer than block_size + 1 ({block_size + 1}) tokens.")

    def __len__(self) -> int:
        return self._num_chunks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.block_size
        end = start + self.block_size
        x = torch.from_numpy(self._data[start:end].astype(np.int64))
        y = torch.from_numpy(self._data[start + 1 : end + 1].astype(np.int64))
        return x, y


def create_dataloaders(
    data_dir: Path,
    block_size: int,
    batch_size: int,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader]:
    """Create train and validation DataLoaders from train.bin and val.bin."""
    train_ds = TokenMemmapDataset(data_dir / "train.bin", block_size)
    val_ds = TokenMemmapDataset(data_dir / "val.bin", block_size)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader
