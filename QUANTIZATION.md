# OpenMontageQ — Quantization Guide

OpenMontageQ extends OpenMontage with **quantized model inference**, letting you run larger video and image generation models on smaller VRAM budgets. Works on both CUDA (NVIDIA) and ROCm (AMD).

## Quick Start

```bash
# 1. Install core deps
make install-gpu

# 2. Install quant backend (choice between two)
make install-quanto    # ✅ ROCm-compatible, pure PyTorch — recommended default
# OR
make install-bnb       # Extra VRAM savings, needs BNB_ROCM=1 on AMD
```

## How It Works

OpenMontageQ auto-generates **quantized model variants** for each supported local video gen tool. When you load a variant like `wan2.1-14b-quanto_int4`, the pipeline:

1. Loads the model in full bf16 precision
2. Applies `optimum-quanto` to quantize `transformer` and `text_encoder` weights post-load
3. Keeps the VAE in full precision (quality-critical, small VRAM fraction)

No changes to your existing code — just select a different `model_variant`.

## Model Variants Available

Each base model auto-generates quantized variants. Int8 is created for ≥5B param models, int4 for all.

| Variant Key | Full Name | VRAM (bf16) | VRAM (qint4) |
|---|---|---|---|
| `wan2.1-14b` | Wan 2.1 (14B) | 24GB | ~7GB |
| `wan2.1-14b-quanto_int8` | Wan 2.1 (14B) (qint8) | — | ~12GB |
| `wan2.1-1.3b` | Wan 2.1 (1.3B) | 8GB | ~2.5GB |
| `hunyuan-1.5` | HunyuanVideo 1.5 | 14GB | ~4.5GB |
| `hunyuan-1.5-quanto_int8` | HunyuanVideo 1.5 (qint8) | — | ~7GB |
| `ltx2-local` | LTX-2 (Local) | 12GB | ~3.5GB |
| `cogvideo-5b` | CogVideoX 1.5 (5B) | 12GB | ~3.5GB |

**Note:** The Wan 2.1 I2V model (14B) is NOT quantized by default — it uses a different `hf_i2v_id`. I2V quantization is planned.

## Image Gen (SD) Quantization

The `local_diffusion` tool accepts `quant_method` and `quant_level` parameters:

```python
result = local_diffusion.execute({
    "prompt": "a astronaut riding a horse",
    "model": "segmind/SD1.4-Turbo",
    "quant_method": "quanto",
    "quant_level": "int4",
    "num_inference_steps": 4,
})
```

## ROCm Compatibility

| Quant Backend | ROCm Status | Notes |
|---|---|---|
| `optimum-quanto` | ✅ Full | Pure PyTorch, no special kernels. Default choice. |
| `bitsandbytes` | ✅ With env | Set `BNB_ROCM=1` before pip install. May need `--force-reinstall`. |

### ROCm Install
```bash
# ROCm PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.2

# OpenMontageQ stack
make install-gpu
make install-quanto

# Optional: bitsandbytes on ROCm
BNB_ROCM=1 pip install bitsandbytes --force-reinstall
```

## Architecture

```
tools/video/_shared.py
├── build_quantized_variants()    # Auto-generates qint8/qint4 variants from base tables
├── load_diffusers_pipeline()     # Extended: accepts quant_method/quant_config
│   ├── bitsandbytes path         # Load-time quantization via transformers config
│   └── quanto path               # Post-load via optimum.quanto.quantize()
│       └── _apply_quantization() # Targets transformer, text_encoder; skips VAE
└── generate_local_video()        # Passes quant params through to pipeline loader

tools/graphics/local_diffusion.py
└── LocalDiffusion.execute()      # Extended: quant_method, quant_level parameters
```

## Future

- **bitsandbytes variant entries** in variant tables (currently only quanto is auto-generated)
- **I2V quantized variants** for Wan 14B
- **torchao** as a third quant backend (PyTorch built-in)
- **Config-driven defaults** via `QUANT_METHOD` and `QUANT_LEVEL` env vars
