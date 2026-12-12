import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

STATE_FILE = "trainer_state.json"
MODEL_FILE = "model.safetensors"
OPTIM_FILE = "optimizer.pt"
SCALER_FILE = "scaler.pt"


def _hash_file(path: Path, chunk: int = 1 << 20, sample: int = 4) -> str:
    if not path.exists():
        return "missing"
    size = path.stat().st_size
    digest = hashlib.sha256()
    digest.update(str(size).encode())
    if size == 0:
        return digest.hexdigest()
    with path.open("rb") as f:
        offsets = [int(size * i / sample) for i in range(sample)]
        for offset in offsets:
            f.seek(min(offset, max(0, size - chunk)))
            digest.update(f.read(chunk))
    return digest.hexdigest()


def compute_data_fingerprint(data_dir: Path, tokenizer_path: Path | None) -> str:
    digest = hashlib.sha256()
    for name in ("train.bin", "val.bin"):
        digest.update(_hash_file(data_dir / name).encode())
    if tokenizer_path is not None:
        digest.update(_hash_file(tokenizer_path, chunk=1 << 20, sample=1).encode())
    return digest.hexdigest()[:16]


@dataclass
class TrainerState:
    phase: str
    step: int
    best_val_loss: float
    data_fingerprint: str
    tokens_seen: int
    model_cfg: dict[str, Any]
    train_cfg: dict[str, Any]
    rng_seed: int

    @classmethod
    def load(cls, ckpt_dir: Path) -> "TrainerState | None":
        state_path = ckpt_dir / STATE_FILE
        if not state_path.exists():
            return None
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "step": self.step,
            "best_val_loss": self.best_val_loss,
            "data_fingerprint": self.data_fingerprint,
            "tokens_seen": self.tokens_seen,
            "model_cfg": self.model_cfg,
            "train_cfg": self.train_cfg,
            "rng_seed": self.rng_seed,
        }


def save_checkpoint(
    ckpt_dir: Path,
    raw_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    state: TrainerState,
) -> None:
    from safetensors.torch import save_model

    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model_tmp = ckpt_dir / f"{MODEL_FILE}.tmp"
    save_model(raw_model, str(model_tmp))
    os.replace(model_tmp, ckpt_dir / MODEL_FILE)

    optim_tmp = ckpt_dir / f"{OPTIM_FILE}.tmp"
    torch.save(optimizer.state_dict(), optim_tmp)
    os.replace(optim_tmp, ckpt_dir / OPTIM_FILE)

    if scaler is not None and getattr(scaler, "is_enabled", lambda: False)():
        scaler_tmp = ckpt_dir / f"{SCALER_FILE}.tmp"
        torch.save(scaler.state_dict(), scaler_tmp)
        os.replace(scaler_tmp, ckpt_dir / SCALER_FILE)

    state_tmp = ckpt_dir / f"{STATE_FILE}.tmp"
    state_tmp.write_text(json.dumps(state.to_dict(), indent=2), encoding="utf-8")
    os.replace(state_tmp, ckpt_dir / STATE_FILE)


def load_checkpoint(
    ckpt_dir: Path,
    raw_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
) -> TrainerState | None:
    from safetensors.torch import load_model

    state = TrainerState.load(ckpt_dir)
    if state is None:
        return None
    model_path = ckpt_dir / MODEL_FILE
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} missing but {STATE_FILE} exists")
    load_model(raw_model, str(model_path))

    optim_path = ckpt_dir / OPTIM_FILE
    if optim_path.exists():
        optimizer.load_state_dict(torch.load(optim_path, map_location="cpu", weights_only=False))

    if scaler is not None and (ckpt_dir / SCALER_FILE).exists():
        scaler.load_state_dict(
            torch.load(ckpt_dir / SCALER_FILE, map_location="cpu", weights_only=False)
        )
    return state
