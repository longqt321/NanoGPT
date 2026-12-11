import argparse
from pathlib import Path

import yaml
from datasets import load_dataset
from tokenizers import ByteLevelBPETokenizer
from tqdm import tqdm


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a small byte-level BPE tokenizer")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--max-samples", type=int, default=500_000)
    parser.add_argument("--out", type=Path, default=Path("tokenizer/tokenizer.json"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))["data"]
    dataset_name = cfg["dataset_name"]
    seed = int(cfg.get("seed", 42))

    print(f"Loading {dataset_name} (first {args.max_samples:,} rows)...", flush=True)
    ds = load_dataset(dataset_name, split="train")
    if args.max_samples and args.max_samples < len(ds):
        ds = ds.select(range(args.max_samples))
    ds = ds.shuffle(seed=seed)

    texts_path = Path("/tmp/tokenizer_corpus.txt")
    print(f"Writing corpus to {texts_path}...", flush=True)
    with texts_path.open("w", encoding="utf-8") as f:
        for row in tqdm(ds, desc="Corpus"):
            f.write(row["text"].replace("\n", " ") + "\n")

    tok = ByteLevelBPETokenizer()
    print(f"Training BPE (vocab={args.vocab_size})...", flush=True)
    tok.train(
        files=[str(texts_path)],
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>"],
        show_progress=True,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(args.out))
    size = args.out.stat().st_size / 1024
    print(f"Saved tokenizer ({size:.0f} KB) -> {args.out} | vocab={tok.get_vocab_size()}")


if __name__ == "__main__":
    main()
