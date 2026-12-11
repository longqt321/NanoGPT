import argparse
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
import yaml
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError
from tqdm import tqdm


def write_split_bin(
    texts: Iterable[Any],
    enc: tiktoken.Encoding,
    out_path: Path,
    total_examples: int | None = None,
    batch_size: int = 2048,
) -> int:
    """Batch-tokenize text examples and stream uint16 token IDs to a binary file."""
    eot = enc.eot_token
    num_threads = max(1, os.cpu_count() or 4)
    buffer: list[int] = []
    batch: list[str] = []
    total_tokens = 0
    flush_size = 1_000_000

    with out_path.open("wb") as f:
        for row in tqdm(texts, total=total_examples, desc=f"Tokenizing -> {out_path.name}"):
            batch.append(row["text"] if isinstance(row, Mapping) else str(row))
            if len(batch) < batch_size:
                continue
            for ids in enc.encode_ordinary_batch(batch, num_threads=num_threads):
                ids.append(eot)
                buffer.extend(ids)
            batch.clear()
            if len(buffer) >= flush_size:
                arr = np.asarray(buffer, dtype=np.uint16)
                f.write(arr.tobytes())
                total_tokens += len(arr)
                buffer.clear()

        if batch:
            for ids in enc.encode_ordinary_batch(batch, num_threads=num_threads):
                ids.append(eot)
                buffer.extend(ids)
        if buffer:
            arr = np.asarray(buffer, dtype=np.uint16)
            f.write(arr.tobytes())
            total_tokens += len(arr)

    return total_tokens


def try_download_cache(repo_id: str, data_dir: Path) -> bool:
    """Download pre-tokenized train.bin and val.bin from Hugging Face Hub if available."""
    try:
        for name in ("train.bin", "val.bin"):
            hf_hub_download(
                repo_id=repo_id,
                filename=name,
                repo_type="dataset",
                local_dir=data_dir,
            )
        print(f"Downloaded pre-tokenized cache from hf://{repo_id} -> {data_dir}")
        return True
    except (EntryNotFoundError, RepositoryNotFoundError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare tokenized .bin files from Hugging Face")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap per split for quick local testing",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Ignore Hugging Face .bin cache and re-tokenize from raw dataset",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="Upload generated train.bin and val.bin to hf_cache_repo",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))["data"]
    dataset_name: str = cfg["dataset_name"]
    tokenizer_name: str = cfg["tokenizer"]
    data_dir = Path(cfg["data_dir"])
    cache_repo: str | None = cfg.get("hf_cache_repo")
    seed: int = int(cfg["seed"])

    data_dir.mkdir(parents=True, exist_ok=True)

    if (
        cache_repo
        and args.max_samples is None
        and not args.rebuild
        and try_download_cache(cache_repo, data_dir)
    ):
        return

    enc = tiktoken.get_encoding(tokenizer_name)
    ds = load_dataset(dataset_name)
    if "validation" not in ds:
        split = ds["train"].train_test_split(test_size=0.01, seed=seed, shuffle=True)
        train_split, val_split = split["train"], split["test"]
    else:
        train_split = ds["train"].shuffle(seed=seed)
        val_split = ds["validation"].shuffle(seed=seed)

    if args.max_samples is not None:
        train_split = train_split.select(range(min(args.max_samples, len(train_split))))
        val_cap = max(1, min(args.max_samples // 10, len(val_split)))
        val_split = val_split.select(range(val_cap))

    train_tokens = write_split_bin(train_split, enc, data_dir / "train.bin", len(train_split))
    val_tokens = write_split_bin(val_split, enc, data_dir / "val.bin", len(val_split))
    print(f"Done: train={train_tokens:,} tokens, val={val_tokens:,} tokens in {data_dir}")

    if args.push and cache_repo:
        api = HfApi()
        api.create_repo(repo_id=cache_repo, repo_type="dataset", exist_ok=True)
        api.upload_folder(
            folder_path=data_dir,
            repo_id=cache_repo,
            repo_type="dataset",
            allow_patterns=["*.bin"],
        )
        print(f"Uploaded *.bin cache to https://huggingface.co/datasets/{cache_repo}")


if __name__ == "__main__":
    main()
