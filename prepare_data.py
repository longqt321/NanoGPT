import argparse
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
import yaml
from datasets import load_dataset
from tqdm import tqdm


def write_split_bin(
    texts: Iterable[Any],
    enc: tiktoken.Encoding,
    out_path: Path,
    total_examples: int | None = None,
) -> int:
    """Tokenize text examples and stream uint16 token IDs to a binary file."""
    eot = enc.eot_token
    buffer: list[int] = []
    total_tokens = 0
    flush_size = 1_000_000

    with out_path.open("wb") as f:
        for row in tqdm(texts, total=total_examples, desc=f"Tokenizing -> {out_path.name}"):
            text = row["text"] if isinstance(row, Mapping) else str(row)
            ids = enc.encode_ordinary(text)
            ids.append(eot)
            buffer.extend(ids)
            if len(buffer) >= flush_size:
                arr = np.asarray(buffer, dtype=np.uint16)
                f.write(arr.tobytes())
                total_tokens += len(arr)
                buffer.clear()

        if buffer:
            arr = np.asarray(buffer, dtype=np.uint16)
            f.write(arr.tobytes())
            total_tokens += len(arr)

    return total_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare tokenized .bin files from Hugging Face")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap per split for quick local testing",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))["data"]
    dataset_name: str = cfg["dataset_name"]
    tokenizer_name: str = cfg["tokenizer"]
    data_dir = Path(cfg["data_dir"])
    seed: int = int(cfg["seed"])

    data_dir.mkdir(parents=True, exist_ok=True)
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


if __name__ == "__main__":
    main()
