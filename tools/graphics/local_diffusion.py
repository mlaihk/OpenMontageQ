"""Local Stable Diffusion image generation via diffusers.
OpenMontageQ — extends with quantized model support (quanto, bitsandbytes)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    RetryPolicy,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolStatus,
    ToolTier,
)

QUANTIZED_MODELS = {
    "stabilityai/stable-diffusion-2-1-base": {
        "name": "Stable Diffusion 2.1 Base",
        "vram_mb_full": 4000,
    },
    "dreamshaper-8-inpainting": {
        "name": "DreamShaper 8 Inpainting",
        "vram_mb_full": 5000,
    },
    "segmind/SD1.4-Turbo": {
        "name": "SD1.4 Turbo", 
        "vram_mb_full": 3000,
    },
}


def _apply_quanto(pipe, weight_level: str = "qint4"):
    """Apply quanto quantization to a loaded SD pipeline."""
    import torch
    from optimum.quanto import quantize

    weight_map = {"qint4": torch.qint4, "qint8": torch.qint8, "float8": torch.float8}
    weight_dtype = weight_map.get(weight_level, torch.qint4)

    for comp_name in ["unet", "text_encoder"]:
        comp = getattr(pipe, comp_name, None)
        if comp is not None:
            try:
                quantize(comp, weights=weight_dtype)
            except Exception as exc:
                print(f"[quant] Skipped {comp_name}: {exc}")

    return pipe


class LocalDiffusion(BaseTool):
    name = "local_diffusion"
    version = "0.2.0"
    tier = ToolTier.GENERATE
    capability = "image_generation"
    provider = "local_diffusion"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.SEEDED
    runtime = ToolRuntime.LOCAL_GPU

    dependencies = []  # checked dynamically
    install_instructions = (
        "Install diffusers for local Stable Diffusion:\n"
        "  pip install diffusers transformers accelerate torch\n"
        "For quantized models:\n"
        "  pip install optimum-quanto   # ROCm-compatible quantization\n"
        "  pip install bitsandbytes      # Optional, bigger savings"
    )
    agent_skills = []

    capabilities = ["generate_image", "generate_illustration", "text_to_image"]
    supports = {
        "negative_prompt": True,
        "seed": True,
        "offline": True,
        "custom_size": True,
        "quantized": True,
    }
    best_for = [
        "offline/air-gapped generation",
        "free image generation (no API cost)",
        "privacy-sensitive workflows",
    ]
    not_good_for = [
        "CPU-only machines (very slow)",
        "highest quality output (API models are better)",
    ]

    input_schema = {
        "type": "object",
        "required": ["prompt"],
        "properties": {
            "prompt": {"type": "string"},
            "negative_prompt": {"type": "string", "default": ""},
            "width": {"type": "integer", "default": 512},
            "height": {"type": "integer", "default": 512},
            "model": {
                "type": "string",
                "default": "stabilityai/stable-diffusion-2-1-base",
            },
            "seed": {"type": "integer"},
            "num_inference_steps": {"type": "integer", "default": 30},
            "guidance_scale": {"type": "number", "default": 7.5},
            "output_path": {"type": "string"},
            "quant_method": {
                "type": "string",
                "enum": ["none", "quanto", "bitsandbytes"],
                "default": "none",
                "description": "Quantization method. 'quanto' works on CUDA and ROCm.",
            },
            "quant_level": {
                "type": "string",
                "enum": ["int4", "int8", "float8"],
                "default": "int4",
                "description": "Quantization level (quanto). int4 = 4x VRAM reduction.",
            },
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=2, ram_mb=8000, vram_mb=4000, disk_mb=5000, network_required=False
    )
    retry_policy = RetryPolicy(max_retries=1)
    idempotency_key_fields = ["prompt", "width", "height", "seed", "model"]
    side_effects = ["writes image file to output_path", "may download model weights on first run"]
    user_visible_verification = ["Inspect generated image for relevance and quality"]

    def get_status(self) -> ToolStatus:
        try:
            import diffusers  # noqa: F401
            return ToolStatus.AVAILABLE
        except ImportError:
            return ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        return 30.0

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        if self.get_status() != ToolStatus.AVAILABLE:
            return ToolResult(
                success=False,
                error="diffusers not installed. " + self.install_instructions,
            )

        import torch
        from diffusers import StableDiffusionPipeline

        start = time.time()
        prompt = inputs["prompt"]
        negative = inputs.get("negative_prompt", "")
        width = inputs.get("width", 512)
        height = inputs.get("height", 512)
        seed = inputs.get("seed")
        model_id = inputs.get("model", "stabilityai/stable-diffusion-2-1-base")
        steps = inputs.get("num_inference_steps", 30)
        guidance = inputs.get("guidance_scale", 7.5)
        quant_method = inputs.get("quant_method", "none")
        quant_level = inputs.get("quant_level", "int4")

        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if device == "cuda" else torch.float32

            if quant_method == "bitsandbytes":
                from transformers import BitsAndBytesConfig

                load_in_4bit = quant_level == "int4"
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=load_in_4bit,
                    load_in_8bit=not load_in_4bit,
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
                pipe = StableDiffusionPipeline.from_pretrained(
                    model_id,
                    quantization_config=bnb_config,
                    device_map="auto",
                    torch_dtype=dtype,
                )
            else:
                pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
                pipe = pipe.to(device)

                if quant_method == "quanto":
                    pipe = _apply_quanto(pipe, quant_level)

            generator = None
            if seed is not None:
                generator = torch.Generator(device=device).manual_seed(seed)

            image = pipe(
                prompt,
                negative_prompt=negative,
                width=width,
                height=height,
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=generator,
            ).images[0]

            output_path = Path(inputs.get("output_path", "generated_image.png"))
            output_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(str(output_path))

        except Exception as e:
            return ToolResult(success=False, error=f"Local diffusion generation failed: {e}")

        return ToolResult(
            success=True,
            data={
                "provider": "local_diffusion",
                "model": model_id,
                "prompt": prompt,
                "output": str(output_path),
                "quant_method": quant_method if quant_method != "none" else None,
                "quant_level": quant_level if quant_method != "none" else None,
            },
            artifacts=[str(output_path)],
            cost_usd=0.0,
            duration_seconds=round(time.time() - start, 2),
            seed=seed,
            model=model_id,
        )
