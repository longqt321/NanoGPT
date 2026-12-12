import argparse
import math
import time
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from safetensors.torch import save_model
from torch.utils.tensorboard import SummaryWriter

from checkpoint import (
    TrainerState,
    compute_data_fingerprint,
    load_checkpoint,
    save_checkpoint,
)
from data import create_dataloaders
from model import GPT, GPTConfig


def get_lr(step: int, train_cfg: dict) -> float:
    lr = float(train_cfg["learning_rate"])
    min_lr = float(train_cfg["min_lr"])
    warmup = int(train_cfg["warmup_iters"])
    decay_iters = int(train_cfg["lr_decay_iters"])

    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    if step >= decay_iters:
        return min_lr
    ratio = (step - warmup) / max(1, decay_iters - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (lr - min_lr)


def configure_optimizer(model: GPT, train_cfg: dict) -> torch.optim.AdamW:
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [
        {"params": decay, "weight_decay": float(train_cfg["weight_decay"])},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups,
        lr=float(train_cfg["learning_rate"]),
        betas=(float(train_cfg["beta1"]), float(train_cfg["beta2"])),
    )


@torch.no_grad()
def evaluate(
    model: GPT,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    amp_ctx: AbstractContextManager[Any],
    eval_iters: int,
) -> float:
    model.eval()
    losses: list[float] = []
    for step, (x, y) in enumerate(val_loader):
        if step >= eval_iters:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with amp_ctx:
            _, loss = model(x, y)
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(1, len(losses))


def tokenizer_path_of(data_cfg: dict) -> Path | None:
    if data_cfg.get("tokenizer") != "custom":
        return None
    return Path(data_cfg["tokenizer_path"])


def inherit_latest_phase(root: Path, phase: str) -> tuple[TrainerState | None, Path]:
    candidates = [
        p
        for p in root.glob("*/trainer_state.json")
        if p.parent.name != phase
    ]
    if not candidates:
        return None, root / phase
    newest = max(candidates, key=lambda p: p.stat().st_mtime)
    return TrainerState.load(newest.parent), newest.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NanoGPT")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--phase", type=str, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_cfg, model_cfg, train_cfg = cfg["data"], cfg["model"], cfg["train"]

    phase = args.phase or str(train_cfg.get("phase", "phase1"))
    seed = int(data_cfg["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    data_dir = Path(data_cfg["data_dir"])
    tok_path = tokenizer_path_of(data_cfg)
    fingerprint = compute_data_fingerprint(data_dir, tok_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.set_float32_matmul_precision("high")
    use_bf16 = (
        use_cuda
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_capability(device)[0] >= 8
    )
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)
    amp_ctx: AbstractContextManager[Any] = (
        torch.autocast("cuda", dtype=amp_dtype) if use_cuda else nullcontext()
    )
    scaler = torch.GradScaler("cuda", enabled=(use_cuda and amp_dtype == torch.float16))

    train_loader, val_loader = create_dataloaders(
        data_dir=data_dir,
        block_size=int(model_cfg["block_size"]),
        batch_size=int(train_cfg["batch_size"]),
        num_workers=2 if use_cuda else 0,
        pin_memory=use_cuda,
    )

    raw_model = GPT(GPTConfig(**model_cfg)).to(device)
    n_params = sum(p.numel() for p in raw_model.parameters()) / 1e6
    print(f"Device: {device} ({amp_dtype}) | Params: {n_params:.2f}M", flush=True)
    model: Any = torch.compile(raw_model) if use_cuda else raw_model
    optimizer = configure_optimizer(raw_model, train_cfg)

    ckpt_dir = Path(train_cfg["checkpoint_dir"]) / phase
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(Path(train_cfg["log_dir"]) / phase))

    previous = TrainerState.load(ckpt_dir) if not args.no_resume else None
    start_step = 0
    best_val_loss = float("inf")
    tokens_seen = 0

    if previous is None and not args.no_resume:
        previous, ckpt_dir = inherit_latest_phase(ckpt_dir.parent, phase)

    if previous is not None:
        if previous.model_cfg != model_cfg:
            raise SystemExit(
                f"model config changed since {ckpt_dir}; start a new --phase or --no-resume"
            )
        if previous.phase != phase:
            print(
                f"New phase '{phase}' seeded from '{previous.phase}': "
                "keeping weights+optimizer, resetting step/LR",
                flush=True,
            )
            load_checkpoint(ckpt_dir, raw_model, optimizer, scaler)
            ckpt_dir = Path(train_cfg["checkpoint_dir"]) / phase
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            save_model(raw_model, str(ckpt_dir / "best.safetensors"))
        elif previous.data_fingerprint != fingerprint:
            raise SystemExit(
                f"data fingerprint changed inside phase '{phase}' "
                f"({previous.data_fingerprint} -> {fingerprint}); declare a new train.phase"
            )
        else:
            load_checkpoint(ckpt_dir, raw_model, optimizer, scaler)
            start_step = previous.step + 1
            best_val_loss = previous.best_val_loss
            tokens_seen = previous.tokens_seen
            print(f"Resumed phase '{phase}' at step {start_step}", flush=True)

    grad_accum = int(train_cfg["gradient_accumulation_steps"])
    max_iters = int(train_cfg["max_iters"])
    eval_interval = int(train_cfg["eval_interval"])
    eval_iters = int(train_cfg["eval_iters"])
    log_interval = int(train_cfg["log_interval"])
    save_interval = int(train_cfg.get("save_interval", 500))
    grad_clip = float(train_cfg["grad_clip"])
    tokens_per_step = int(train_cfg["batch_size"]) * int(model_cfg["block_size"]) * grad_accum

    def snapshot(step: int, val_loss: float) -> None:
        state = TrainerState(
            phase=phase,
            step=step,
            best_val_loss=best_val_loss if best_val_loss < float("inf") else val_loss,
            data_fingerprint=fingerprint,
            tokens_seen=tokens_seen,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            rng_seed=seed,
        )
        save_checkpoint(ckpt_dir, raw_model, optimizer, scaler, state)
        save_model(raw_model, str(ckpt_dir / "last.safetensors"))
        if val_loss <= best_val_loss:
            save_model(raw_model, str(ckpt_dir / "best.safetensors"))

    train_iter = iter(train_loader)
    t0 = time.perf_counter()
    model.train()
    last_eval = float("inf")

    try:
        for step in range(start_step, max_iters):
            lr = get_lr(step, train_cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(grad_accum):
                try:
                    x, y = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    x, y = next(train_iter)

                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with amp_ctx:
                    _, loss = model(x, y)
                    scaled_loss = loss / grad_accum
                accum_loss += float(loss.item()) / grad_accum
                scaler.scale(scaled_loss).backward()

            scaler.unscale_(optimizer)
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            tokens_seen += tokens_per_step

            if step % log_interval == 0:
                dt = time.perf_counter() - t0
                t0 = time.perf_counter()
                tok_sec = 0.0
                if step > start_step and dt > 0:
                    tok_sec = tokens_per_step * log_interval / dt
                writer.add_scalar("loss/train", accum_loss, step)
                writer.add_scalar("lr", lr, step)
                if tok_sec > 0:
                    writer.add_scalar("perf/tokens_per_sec", tok_sec, step)
                writer.flush()
                print(
                    f"step {step:5d} | train_loss {accum_loss:.4f} | lr {lr:.2e}",
                    flush=True,
                )

            should_eval = step > 0 and (step % eval_interval == 0 or step == max_iters - 1)
            if should_eval:
                last_eval = evaluate(model, val_loader, device, amp_ctx, eval_iters)
                writer.add_scalar("loss/val", last_eval, step)
                writer.flush()
                print(f"step {step:5d} | val_loss   {last_eval:.4f}", flush=True)
                best_val_loss = min(best_val_loss, last_eval)
                snapshot(step, last_eval)
            elif step > 0 and step % save_interval == 0:
                snapshot(step, last_eval)
                print(f"step {step:5d} | checkpoint saved", flush=True)
    except KeyboardInterrupt:
        snapshot(step, last_eval)
        print(f"Interrupted at step {step}: checkpoint saved", flush=True)
    finally:
        writer.close()


if __name__ == "__main__":
    main()
