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
