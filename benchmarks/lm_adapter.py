from pathlib import Path
from typing import Any

import torch
import yaml
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from safetensors.torch import load_model
from tokenizers import Tokenizer
from tqdm import tqdm

from model import GPT, GPTConfig


@register_model("nanogpt")
class NanoGPTLM(LM):
    def __init__(
        self,
        ckpt: str,
        config: str = "config.yaml",
        batch_size: int = 1,
        device: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
        self.model_cfg = cfg["model"]
        self.batch_size_per_gpu = batch_size
        self._device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.model = GPT(GPTConfig(**self.model_cfg)).to(self._device)
        load_model(self.model, ckpt, device=str(self._device))
        self.model.eval()

        self.tokenizer = Tokenizer.from_file(str(cfg["data"]["tokenizer_path"]))
        eot = self.tokenizer.token_to_id("<|endoftext|>")
        if eot is None:
            raise ValueError("tokenizer missing <|endoftext|>")
        self._eot = eot
        self._max_length = int(self.model_cfg["block_size"])

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def eot_token_id(self) -> int:
        return self._eot

    @property
    def max_gen_toks(self) -> int:
        return 256

    @property
    def batch_size(self) -> int:
        return self.batch_size_per_gpu

    @property
    def tokenizer_name(self) -> str:
        return "nanogpt-bpe16k"

    def tok_encode(self, string: str, **kwargs: Any) -> list[int]:
        return self.tokenizer.encode(string).ids

    def tok_decode(self, tokens: list[int] | torch.Tensor, skip_special_tokens: bool = True) -> str:
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()
        return self.tokenizer.decode(tokens, skip_special_tokens=skip_special_tokens)

    def _score(self, ids: list[int], n_cont: int) -> tuple[float, bool]:
        window = ids[-self._max_length :]
        n_cont = min(n_cont, len(window) - 1)
        inp = torch.tensor([window], dtype=torch.long, device=self._device)
        with torch.no_grad():
            logits, _ = self.model(inp[:, :-1], targets=inp[:, 1:])
        sel = logits[0, -n_cont:].float()
        targets = inp[0, -n_cont:]
        log_probs = torch.log_softmax(sel, dim=-1)
        total = float(log_probs.gather(-1, targets.unsqueeze(-1)).sum().item())
        greedy = bool(torch.equal(torch.argmax(sel, dim=-1), targets))
        return total, greedy

    def loglikelihood(self, requests: list[Instance]) -> list[tuple[float, bool]]:
        results: list[tuple[float, bool]] = []
        for request in tqdm(requests, desc="loglikelihood", leave=False):
            context, continuation = request.args
            context_ids = self.tok_encode(context)
            cont_ids = self.tok_encode(continuation)
            if not cont_ids:
                results.append((0.0, True))
                continue
            results.append(self._score(context_ids + cont_ids, len(cont_ids)))
        return results

    def loglikelihood_rolling(self, requests: list[Instance]) -> list[float]:
        results: list[float] = []
        stride = self._max_length - 1
        for request in tqdm(requests, desc="rolling", leave=False):
            (text,) = request.args
            ids = self.tok_encode(text)
            total = 0.0
            for start in range(0, max(1, len(ids) - 1), stride):
                window = ids[start : start + self._max_length]
                if len(window) < 2:
                    continue
                score, _ = self._score(window, len(window) - 1)
                total += score
            results.append(total)
        return results

    def generate_until(self, requests: list[Instance]) -> list[str]:
        results: list[str] = []
        for request in tqdm(requests, desc="generate_until", leave=False):
            context, gen_kwargs = request.args
            until = gen_kwargs.get("until", [])
            if isinstance(until, str):
                until = [until]
            max_gen = int(gen_kwargs.get("max_gen_toks", self.max_gen_toks))
            ids = self.tok_encode(context)
            inp = torch.tensor([ids], dtype=torch.long, device=self._device)
            stop_ids = {
                token_id
                for u in until
                if (token_id := self.tokenizer.token_to_id(u)) is not None
            }
            out_ids: list[int] = []
            for _ in range(max_gen):
                window = inp[:, -self._max_length :]
                with torch.no_grad():
                    logits, _ = self.model(window)
                next_id = int(torch.argmax(logits[:, -1, :], dim=-1).item())
                if next_id == self._eot or next_id in stop_ids:
                    break
                step = torch.tensor([[next_id]], dtype=torch.long, device=self._device)
                inp = torch.cat((inp, step), dim=1)
                out_ids.append(next_id)
            text = self.tok_decode(out_ids)
            for stop_word in until:
                text = text.split(stop_word)[0]
            results.append(text)
        return results
