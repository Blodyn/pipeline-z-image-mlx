"""
orchestrator.py
================
Programmatic entry point for the Z-Image pipeline (Z-Image and Z-Image-Turbo).

This module replaces the original CLI of mflux for the Z-Image model. Instead
of calling a command-line tool, you import this module and call the `run_*`
functions directly from your own Python code.

All exposed pipeline operations are prefixed with `run_`:

    - run_generate          → generate an image from a prompt (txt2img or img2img)
    - run_load_model        → load a ZImage model and return it (for repeated use)
    - run_save_model        → save (and optionally quantize) a model to disk
    - run_list_models       → list the available Z-Image model configurations
    - run_get_model_config  → get a ModelConfig object by name

Typical usage:
--------------
    from orchestrator import run_generate

    image = run_generate(
        prompt="A futuristic cityscape at sunset",
        seed=42,
        steps=9,
        width=1024,
        height=1024,
        model="z-image-turbo",
        output_path="output.png",
    )

Or, for repeated generation with a single model load:

    from orchestrator import run_load_model, run_generate

    model = run_load_model(model="z-image-turbo", quantize=8)
    img1 = run_generate(prompt="A cat", seed=1, model=model)
    img2 = run_generate(prompt="A dog", seed=2, model=model)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

# Re-export the main public types so users can import them from orchestrator if useful
from z_image import ZImage, ZImageTurbo  # noqa: F401
from z_image.common.config.model_config import AVAILABLE_MODELS, ModelConfig
from z_image.utils.dimension_resolver import DimensionResolver
from z_image.utils.exceptions import StopImageGenerationException

# Default values mirroring mflux defaults but with Z-Image-friendly numbers
_DEFAULT_WIDTH = 1024
_DEFAULT_HEIGHT = 1024
_DEFAULT_STEPS_PER_MODEL = {
    "z-image": 50,
    "z-image-turbo": 9,
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _resolve_model_config(model: str | ModelConfig | None) -> ModelConfig:
    """Resolve a model identifier into a concrete ModelConfig instance."""
    if model is None:
        return ModelConfig.z_image_turbo()
    if isinstance(model, ModelConfig):
        return model
    if isinstance(model, str):
        return ModelConfig.from_name(model_name=model)
    raise TypeError(
        f"`model` must be a str, a ModelConfig, or None. Got {type(model).__name__}."
    )


def _resolve_default_steps(model_config: ModelConfig, steps: int | None) -> int:
    """Pick a sensible default for `num_inference_steps` based on the model."""
    if steps is not None:
        return int(steps)

    for alias in model_config.aliases:
        if alias in _DEFAULT_STEPS_PER_MODEL:
            return _DEFAULT_STEPS_PER_MODEL[alias]
    # Final fallback: turbo-style defaults
    return 9 if model_config.supports_guidance is False else 50


def _coerce_to_model(
    instance: ZImage | None,
    *,
    model: str | ModelConfig | None,
    quantize: int | None,
    model_path: str | None,
    lora_paths: list[str] | None,
    lora_scales: list[float] | None,
) -> ZImage:
    """
    Return an existing ZImage instance if provided; otherwise build one.
    Useful so generation calls can either reuse a loaded model or load on the fly.
    """
    if instance is not None:
        return instance
    return run_load_model(
        model=model,
        quantize=quantize,
        model_path=model_path,
        lora_paths=lora_paths,
        lora_scales=lora_scales,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def run_list_models() -> list[str]:
    """
    Return the list of available Z-Image model identifiers.

    Returns
    -------
    list[str]
        Identifiers like ``["z-image", "z-image-turbo"]``.
    """
    return list(AVAILABLE_MODELS.keys())


def run_get_model_config(model: str = "z-image-turbo") -> ModelConfig:
    """
    Return the :class:`ModelConfig` matching the given model identifier.

    Parameters
    ----------
    model : str
        Model alias or full HuggingFace name (e.g. ``"z-image"``,
        ``"z-image-turbo"``, ``"zimage"``, ``"Tongyi-MAI/Z-Image-Turbo"``).
    """
    return _resolve_model_config(model)


def run_load_model(
    *,
    model: str | ModelConfig | None = "z-image-turbo",
    quantize: int | None = None,
    model_path: str | None = None,
    lora_paths: list[str] | None = None,
    lora_scales: list[float] | None = None,
) -> ZImage:
    """
    Load a Z-Image model and return the ready-to-use :class:`ZImage` instance.

    Parameters
    ----------
    model : str | ModelConfig | None
        Either a model alias (``"z-image"``, ``"z-image-turbo"``), an explicit
        :class:`ModelConfig`, or ``None`` to use Z-Image-Turbo. Default: ``"z-image-turbo"``.
    quantize : int | None
        Optional quantization bits (one of ``3, 4, 5, 6, 8``). ``None`` means full precision.
    model_path : str | None
        Local directory or alternate HuggingFace repo to load from. Defaults to the
        model_name declared by the model config (i.e. official upstream repo).
    lora_paths : list[str] | None
        Optional list of LoRA file paths or HuggingFace repo references.
    lora_scales : list[float] | None
        Optional list of LoRA scaling factors (one per LoRA file).

    Returns
    -------
    ZImage
        A loaded model ready to call :func:`run_generate`.
    """
    model_config = _resolve_model_config(model)
    return ZImage(
        quantize=quantize,
        model_path=model_path,
        lora_paths=lora_paths,
        lora_scales=lora_scales,
        model_config=model_config,
    )


def run_generate(
    prompt: str,
    *,
    seed: int = 0,
    steps: int | None = None,
    width: int = _DEFAULT_WIDTH,
    height: int = _DEFAULT_HEIGHT,
    guidance: float | None = None,
    negative_prompt: str | None = None,
    image_path: str | Path | None = None,
    image_strength: float | None = None,
    scheduler: str | None = None,
    # Model loading parameters (used when `model_instance` is not provided)
    model: str | ModelConfig | None = "z-image-turbo",
    quantize: int | None = None,
    model_path: str | None = None,
    lora_paths: list[str] | None = None,
    lora_scales: list[float] | None = None,
    # Reuse a previously-loaded model instead of loading a fresh one
    model_instance: ZImage | None = None,
    # Output handling
    output_path: str | Path | None = None,
    export_metadata: bool = False,
) -> Any:
    """
    Generate an image with the Z-Image model.

    This is the primary function of the orchestrator. It supports both
    text-to-image (txt2img) and image-to-image (img2img) generation: pass
    ``image_path`` together with ``image_strength`` to enable img2img.

    Parameters
    ----------
    prompt : str
        The text prompt to condition the generation on.
    seed : int
        Random seed for reproducibility. Default: ``0``.
    steps : int | None
        Number of inference steps. If ``None``, uses model-specific defaults
        (``9`` for ``z-image-turbo``, ``50`` for ``z-image``).
    width, height : int
        Output dimensions in pixels. Both will be rounded down to a multiple of 16.
    guidance : float | None
        Classifier-free guidance scale. Has no effect on Z-Image-Turbo.
    negative_prompt : str | None
        Negative prompt (only used when ``guidance > 1.0``).
    image_path : str | Path | None
        Optional reference image for img2img generation.
    image_strength : float | None
        How much to deviate from the reference image (0.0 = no change, 1.0 = full denoise).
    scheduler : str | None
        Override the scheduler. Defaults to ``"flow_match_euler_discrete"`` if
        the model supports guidance, otherwise ``"linear"``.
    model : str | ModelConfig | None
        Used only when ``model_instance`` is ``None``. See :func:`run_load_model`.
    quantize, model_path, lora_paths, lora_scales :
        Forwarded to :func:`run_load_model` when loading a fresh model.
    model_instance : ZImage | None
        A previously-loaded model. When provided, ``model``/``quantize``/etc. are ignored.
        Use this to amortize loading cost across many generations.
    output_path : str | Path | None
        Optional path to save the generated image. ``{seed}`` placeholder is supported.
    export_metadata : bool
        If ``True``, write a sidecar ``.metadata.json`` next to the image.

    Returns
    -------
    GeneratedImage
        The generated image object. Call ``.save(...)`` on it for additional
        formats, or read the underlying ``PIL.Image.Image`` via ``.image``.
    """
    z_model = _coerce_to_model(
        model_instance,
        model=model,
        quantize=quantize,
        model_path=model_path,
        lora_paths=lora_paths,
        lora_scales=lora_scales,
    )

    resolved_steps = _resolve_default_steps(z_model.model_config, steps)

    # Resolve dynamic dimensions (e.g. ScaleFactor inputs aren't accepted from the
    # public API, but DimensionResolver also handles plain int passthrough cleanly).
    resolved_width, resolved_height = DimensionResolver.resolve(
        width=width,
        height=height,
        reference_image_path=image_path,
    )

    try:
        generated = z_model.generate_image(
            seed=seed,
            prompt=prompt,
            num_inference_steps=resolved_steps,
            width=resolved_width,
            height=resolved_height,
            guidance=guidance,
            image_path=image_path,
            image_strength=image_strength,
            scheduler=scheduler,
            negative_prompt=negative_prompt,
        )
    except StopImageGenerationException as exc:
        # Surface as a regular exception so callers can catch it explicitly.
        raise RuntimeError(str(exc)) from exc

    if output_path is not None:
        formatted = str(output_path).format(seed=seed)
        generated.save(path=formatted, export_json_metadata=export_metadata)

    return generated


def run_save_model(
    base_path: str | Path,
    *,
    model: str | ModelConfig | None = "z-image-turbo",
    quantize: int | None = None,
    model_path: str | None = None,
    model_instance: ZImage | None = None,
) -> None:
    """
    Save a Z-Image model (optionally quantized) to a local directory.

    Parameters
    ----------
    base_path : str | Path
        Destination directory. It will be created if it does not exist.
    model, quantize, model_path :
        Used only when ``model_instance`` is ``None``. See :func:`run_load_model`.
    model_instance : ZImage | None
        A previously-loaded model to save. When provided the loading parameters are ignored.
    """
    z_model = _coerce_to_model(
        model_instance,
        model=model,
        quantize=quantize,
        model_path=model_path,
        lora_paths=None,
        lora_scales=None,
    )
    z_model.save_model(base_path=str(base_path))


__all__ = [
    "run_generate",
    "run_load_model",
    "run_save_model",
    "run_list_models",
    "run_get_model_config",
    # Re-exports for convenience
    "ZImage",
    "ZImageTurbo",
    "ModelConfig",
]
