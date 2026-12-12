import argparse
import json
from pathlib import Path

from lm_eval import simple_evaluate
from lm_eval.utils import make_table

from benchmarks.lm_adapter import NanoGPTLM


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EleutherAI lm-evaluation-harness on NanoGPT")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--tasks", type=str, default="hellaswag,arc_easy,piqa")
    parser.add_argument("--num-fewshot", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=float, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if not args.ckpt.exists():
        raise FileNotFoundError(f"checkpoint not found: {args.ckpt}")

    model = NanoGPTLM(
        ckpt=str(args.ckpt),
        config=str(args.config),
        batch_size=args.batch_size,
    )
    results = simple_evaluate(
        model=model,
        tasks=[t.strip() for t in args.tasks.split(",") if t.strip()],
        num_fewshot=args.num_fewshot,
        batch_size=args.batch_size,
        limit=args.limit,
        log_samples=False,
    )
    if results is None:
        raise SystemExit("lm-eval returned no results")

    table = make_table(results)
    print(table)

    summary = {
        name: {key: value for key, value in metrics.items() if not key.endswith("_stderr")}
        for name, metrics in results["results"].items()
    }
    out = args.out or Path("benchmarks/results") / f"lm-eval-{args.ckpt.stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
