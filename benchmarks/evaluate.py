import argparse
import json
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import load_dataset
from safetensors.torch import load_model
from tokenizers import Tokenizer
from tqdm import tqdm

from benchmarks.coding.sandbox import evaluate_task, summarize
from benchmarks.metrics import (
    evaluate_val_loss,
    measure_tokens_per_byte,
    val_loss_to_metrics,
)
from model import GPT, GPTConfig


def load_model_and_tokenizer(config_path: Path, ckpt: Path, device: torch.device):
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model = GPT(GPTConfig(**cfg["model"])).to(device)
    load_model(model, str(ckpt), device=str(device))
    model.eval()
    tok = Tokenizer.from_file(str(cfg["data"]["tokenizer_path"]))
    return cfg, model, tok


def greedy_completion(
    model: GPT,
    tok: Tokenizer,
    prompt: str,
    max_new_tokens: int,
    eot: int,
    device: torch.device,
) -> str:
    ids = tok.encode(prompt).ids
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    block = model.config.block_size
    out: list[int] = []
    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -block:])
        next_id = int(torch.argmax(logits[:, -1, :], dim=-1).item())
        if next_id == eot:
            break
        idx = torch.cat((idx, torch.tensor([[next_id]], dtype=torch.long, device=device)), dim=1)
        out.append(next_id)
    return tok.decode(out)


def run_humaneval(model, tok, eot, device, limit: int | None) -> dict[str, Any]:
    ds = load_dataset("openai/openai_humaneval", split="test")
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    results = []
    for row in tqdm(ds, desc="HumanEval"):
        completion = greedy_completion(model, tok, row["prompt"], 256, eot, device)
        results.append(
            evaluate_task(
                task_id=row["task_id"],
                prompt=row["prompt"],
                completion=completion,
                tests=[row["test"] + f"\ncheck({row['entry_point']})"],
                entry_point=row["entry_point"],
            )
        )
    return summarize(results, "humaneval")


def run_mbpp(model, tok, eot, device, limit: int | None) -> dict[str, Any]:
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    results = []
    for row in tqdm(ds, desc="MBPP"):
        prompt = row["text"] + '\n'
        completion = greedy_completion(model, tok, prompt, 256, eot, device)
        tests = list(row["test_list"])
        results.append(
            evaluate_task(
                task_id=str(row["task_id"]),
                prompt=prompt,
                completion=completion,
                tests=tests,
                entry_point=None,
            )
        )
    return summarize(results, "mbpp")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark NanoGPT checkpoints")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/best.safetensors"))
    parser.add_argument("--phase", type=str, default=None)
    parser.add_argument("--tasks", type=str, default="val")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if not args.ckpt.exists():
        raise FileNotFoundError(f"checkpoint not found: {args.ckpt}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, model, tok = load_model_and_tokenizer(args.config, args.ckpt, device)
    eot = tok.token_to_id("<|endoftext|>")
    if eot is None:
        raise ValueError("tokenizer missing <|endoftext|>")

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    results: dict[str, Any] = {"ckpt": str(args.ckpt), "phase": args.phase, "tasks": {}}

    if "val" in tasks:
        data_dir = Path(cfg["data"]["data_dir"])
        val_loss = evaluate_val_loss(
            model,
            data_dir=data_dir,
            block_size=int(cfg["model"]["block_size"]),
            batch_size=16,
            device=device,
        )
        tpb = measure_tokens_per_byte(args.config)
        results["tasks"]["val"] = val_loss_to_metrics(val_loss, tpb)

    if "humaneval" in tasks:
        results["tasks"]["humaneval"] = run_humaneval(model, tok, eot, device, args.limit)

    if "mbpp" in tasks:
        results["tasks"]["mbpp"] = run_mbpp(model, tok, eot, device, args.limit)

    phase = args.phase or "unknown"
    out = args.out or Path("benchmarks/results") / f"{phase}-{args.ckpt.stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== Benchmark results ===")
    for name, value in results["tasks"].items():
        if isinstance(value, dict) and "pass@1" in value:
            print(f"{name:12s} pass@1={value['pass@1']:.2%} ({value['passed']}/{value['total']})")
        else:
            print(f"{name:12s} {value}")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
