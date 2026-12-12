# NanoGPT

Tự triển khai mô hình GPT cỡ nhỏ bằng PyTorch. Toàn bộ hạ tầng dữ liệu, training loop, TensorBoard và VS Code đã được chuẩn bị sẵn — bạn chỉ cần hoàn thiện kiến trúc trong `model.py`.

## 1. Local (PyTorch CPU + VS Code)

```bash
uv sync
```

Chuẩn bị dữ liệu mẫu trên local để test/debug:

```bash
uv run python prepare_data.py --max-samples 5000
```

Mở TensorBoard (hoặc dùng VS Code Task `TensorBoard: Launch` / extension `ms-toolsai.tensorboard`):

```bash
uv run tensorboard --logdir runs
```

## 2. Google Colab (PyTorch CUDA có sẵn)

```python
!git clone https://github.com/longqt321/NanoGPT.git
%cd NanoGPT
!pip install -q --no-build-isolation -e .

# Chuẩn bị full dataset TinyStories giống hệt local (seed=42)
!python prepare_data.py

# Bắt đầu train
!python train.py --config config.yaml
```

Theo dõi TensorBoard ngay trong Colab:

```python
%load_ext tensorboard
%tensorboard --logdir runs
```

## Resume & multi-phase training

Checkpoints are self-contained under `checkpoints/<phase>/`:

- `model.safetensors` — weights
- `optimizer.pt` — AdamW momentum/variance
- `scaler.pt` — AMP GradScaler state (fp16 only)
- `trainer_state.json` — step, best val loss, tokens seen, data fingerprint, configs

```bash
python train.py                      # creates/resumes checkpoints/phase1_tinystories
python train.py --phase phase2_plus  # new phase: keep weights+optimizer, reset step/LR
python train.py --no-resume          # train from scratch
```

Resuming inside the same phase is refused when the dataset fingerprint changes
(`train.bin`/`val.bin`/tokenizer), so declare a new `train.phase` when you add data.

## Benchmarks

```bash
uv run python -m benchmarks.evaluate --tasks val --phase phase1_tinystories \
  --ckpt checkpoints/phase1_tinystories/best.safetensors
```

Reports `val_loss`, `perplexity`, `bits_per_byte` (comparable across tokenizers)
to `benchmarks/results/<phase>-<ckpt>.json`.

Language benchmarks use EleutherAI's harness through
[benchmarks/lm_adapter.py](benchmarks/lm_adapter.py) (`uv sync --group eval`):

```bash
uv run python -m benchmarks.lm_eval_run --tasks hellaswag,arc_easy,piqa \
  --ckpt checkpoints/phase1_tinystories/best.safetensors
```

Coding benchmarks (`HumanEval`, `MBPP`) execute generated code inside a locked-down
Docker container (`--network none`, read-only FS, 512MB, 10s timeout):

```bash
uv run python -m benchmarks.evaluate --tasks val,humaneval,mbpp --limit 20
```

Always invoke the benchmark entry points as modules (`python -m`), so that
`import benchmarks` resolves from the repo root.
