import argparse
import re
from pathlib import Path

import tiktoken
import torch
import yaml
from safetensors.torch import load_model

from model import GPT, GPTConfig


@torch.no_grad()
def stream_generate(
    model: GPT,
    enc: tiktoken.Encoding,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    device: torch.device,
) -> str:
    """Generate tokens autoregressively and stream decoded text to stdout."""
    ids = enc.encode_ordinary(prompt)
    if not ids:
        ids = [enc.eot_token]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    block_size = model.config.block_size
    generated: list[int] = []

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]

        if temperature <= 0:
            next_id = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = torch.softmax(logits.float(), dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)

        token = int(next_id.item())
        if token == enc.eot_token:
            break
        idx = torch.cat((idx, next_id), dim=1)
        generated.append(token)
        print(enc.decode([token]), end="", flush=True)

    print()
    return enc.decode(generated)


def highest_version(repo_id: str) -> int:
    """Return the highest NNN among sibling repos named <repo_id>-vNNN (0 if none)."""
    from huggingface_hub import HfApi

    author, name = repo_id.split("/", 1)
    highest = 0
    for model in HfApi().list_models(author=author, search=name):
        match = re.fullmatch(rf"{re.escape(name)}-v(\d+)", model.id.split("/")[-1])
        if match:
            highest = max(highest, int(match.group(1)))
    return highest


def versioned_repo_id(repo_id: str, version: int) -> str:
    return f"{repo_id}-v{version:03d}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive text generation with trained NanoGPT")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/best.safetensors"))
    parser.add_argument(
        "--hf-repo",
        type=str,
        default=None,
        help="HF model repo; 'latest' (default when flag used) auto-detects highest -vNNN",
    )
    parser.add_argument("--prompt", type=str, default=None, help="Run once and exit")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    if not args.ckpt.exists():
        if args.hf_repo is not None:
            from huggingface_hub import hf_hub_download

            hf_repo = "longqt321/nanogpt-tinystories" if args.hf_repo == "latest" else args.hf_repo
            if args.hf_repo == "latest":
                latest = highest_version(hf_repo)
                if latest:
                    hf_repo = versioned_repo_id(hf_repo, latest)

            args.ckpt.parent.mkdir(parents=True, exist_ok=True)
            print(f"Checkpoint missing locally, downloading from hf://{hf_repo}...", flush=True)
            args.ckpt = Path(
                hf_hub_download(
                    repo_id=hf_repo,
                    filename=args.ckpt.name,
                    local_dir=str(args.ckpt.parent),
                )
            )
        else:
            raise FileNotFoundError(
                f"Checkpoint not found: {args.ckpt}\n"
                "Download it from the machine that trained the model (on Colab: \n"
                "  /content/NanoGPT/checkpoints/best.safetensors\n"
                ") into ./checkpoints/, or pass --hf-repo <user/repo> to fetch it from the Hub."
            )

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = GPT(GPTConfig(**cfg["model"])).to(device)
    load_model(model, str(args.ckpt), device=str(device))
    model.eval()

    enc = tiktoken.get_encoding(cfg["data"]["tokenizer"])
    print(f"Loaded {args.ckpt} on {device}", flush=True)

    if args.prompt is not None:
        print(args.prompt, end="", flush=True)
        stream_generate(
            model, enc, args.prompt, args.max_new_tokens, args.temperature, args.top_k, device
        )
        return

    print("Enter a prompt (or 'exit' to quit):", flush=True)
    while True:
        try:
            prompt = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt or prompt.lower() in {"exit", "quit"}:
            break
        print(prompt, end="", flush=True)
        stream_generate(
            model, enc, prompt, args.max_new_tokens, args.temperature, args.top_k, device
        )


if __name__ == "__main__":
    main()
