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
        batch_size: int = 8,
        device: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self._config_path = config
        cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
        self.data_cfg = cfg["data"]
        self.model_cfg = cfg["model"]
        self.batch_size_per_gpu = batch_size
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.model = GPT(GPTConfig(**self.model_cfg)).to(self.device)
        load_model(self.model, ckpt, device=str(self.device))
        self.model.eval()

        self.tokenizer = Tokenizer.from_file(str(self.data_cfg["tokenizer_path"]))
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

    def tok_encode(
        self,
        string: str,
        add_special_tokens: bool | None = None,
        **kwargs: Any,
    ) -> list[int]:
        return self.tokenizer.encode(string).ids

    def tok_decode(self, tokens: list[int] | torch.Tensor, skip_special_tokens: bool = True) -> str:
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()
        return self.tokenizer.decode(tokens, skip_special_tokens=skip_special_tokens)

    def _model_call(self, inps: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            logits, _ = self.model(inps.to(self.device))
        return logits

    def _model_generate(
        self,
        context: torch.Tensor,
        max_length: int,
        stop: list[str] | None = None,
    ) -> torch.Tensor:
        generated = context
        stop_ids = [
            token_id
            for s in (stop or [])
            if (token_id := self.tokenizer.token_to_id(s)) is not None
        ]
        for _ in range(max_length - context.shape[1]):
            window = generated[:, -self._max_length :]
            logits, _ = self.model(window)
            next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            generated = torch.cat((generated, next_id), dim=1)
            if stop_ids and int(next_id.item()) in stop_ids:
                break
        return generated

    def loglikelihood(self, requests: list[Instance]) -> list[tuple[float, bool]]:
        results: list[tuple[float, bool]] = []
        for request in tqdm(requests, desc="loglikelihood"):
            context, continuation = request.args
            context_ids = self.tok_encode(context)
            cont_ids = self.tok_encode(continuation)
            full = torch.tensor([context_ids + cont_ids], dtype=torch.long, device=self.device)
            if full.shape[1] > self._max_length:
                full = full[:, -self._max_length :]
                cont_len = max(0, self._max_length - len(context_ids))
                cont_ids = cont_ids[-len(cont_ids) :][:cont_len]
            with torch.no_grad():
                logits, _ = self.model(full[:, :-1])
            logits = logits[0, len(context_ids) - 1 : len(context_ids) - 1 + len(cont_ids)]
            targets = torch.tensor(cont_ids, dtype=torch.long, device=self.device)
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            token_lls = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            greedy = torch.equal(torch.argmax(logits, dim=-1), targets)
            results.append((float(token_lls.sum().item()), bool(greedy)))
        return results

    def loglikelihood_rolling(self, requests: list[Instance]) -> list[float]:
        results: list[float] = []
        for request in tqdm(requests, desc="loglikelihood_rolling"):
            (text,) = request.args
            ids = self.tok_encode(text)
            total = 0.0
            for start in range(0, len(ids), self._max_length):
                window = ids[start : start + self._max_length]
                if len(window) < 2:
                    continue
                inp = torch.tensor([window], dtype=torch.long, device=self.device)
                with torch.no_grad():
                    logits, _ = self.model(inp[:, :-1])
                log_probs = torch.log_softmax(logits[0].float(), dim=-1)
                targets = inp[0, 1:]
                total += float(log_probs.gather(-1, targets.unsqueeze(-1)).sum().item())
            results.append(total)
        return results

    def generate_until(self, requests: list[Instance]) -> list[str]:
        results: list[str] = []
        for request in tqdm(requests, desc="generate_until"):
            context, gen_kwargs = request.args
            until = gen_kwargs.get("until", [])
            if isinstance(until, str):
                until = [until]
            max_gen = int(gen_kwargs.get("max_gen_toks", self.max_gen_toks))
            ids = self.tok_encode(context)
            inp = torch.tensor([ids], dtype=torch.long, device=self.device)
            stop_ids = {
                token_id
                for u in until
                if (token_id := self.tokenizer.token_to_id(u)) is not None
            }
            out_ids = list(ids)
            for _ in range(max_gen):
                window = inp[:, -self._max_length :]
                with torch.no_grad():
                    logits, _ = self.model(window)
                next_id = int(torch.argmax(logits[:, -1, :], dim=-1).item())
                if next_id == self._eot or next_id in stop_ids:
                    break
                inp = torch.cat(
                    (inp, torch.tensor([[next_id]], dtype=torch.long, device=self.device)), dim=1
                )
                out_ids.append(next_id)
            text = self.tok_decode(out_ids[len(ids) :])
            for stop_word in until:
                text = text.split(stop_word)[0]
            results.append(text)
        return results
