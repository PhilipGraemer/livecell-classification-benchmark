"""Unified model factory.

Supports ``timm`` models (including ``hf_hub:timm/<name>`` fallback),
the two custom architectures defined in this package, local pretrained
checkpoints (including PhaseDINO DINOv3 ViT-L/16 checkpoints), and
``full`` vs ``linear`` probing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import timm
import torch.nn as nn

from livecell_classification.config import NUM_CLASSES
from livecell_classification.models.checkpoints import (
    PROBE_MODES,
    configure_probe_mode,
    load_local_pretrained_weights,
    set_train_mode_for_probe,
)
from livecell_classification.models.custom_cnn import CustomCNN
from livecell_classification.models.resnet2 import ResidualBlock, ResNet2

# Registry of custom (non-timm) architectures.
_CUSTOM_MODELS = {
    "custom_cnn": CustomCNN,
    "resnet2": ResNet2,
}


def _create_timm_with_fallback(name: str, **kwargs: Any) -> nn.Module:
    """Create timm model, falling back to ``hf_hub:timm/<name>`` and retrying without img_size."""
    names_to_try = [name]
    if not name.startswith("hf_hub:"):
        names_to_try.append(f"hf_hub:timm/{name}")

    kw_without_img = {k: v for k, v in kwargs.items() if k != "img_size"}
    last_err: Optional[Exception] = None

    for candidate in names_to_try:
        variants = (kwargs, kw_without_img) if "img_size" in kwargs else (kwargs,)
        for local_kwargs in variants:
            try:
                return timm.create_model(candidate, **local_kwargs)
            except TypeError as exc:
                last_err = exc
                continue
            except RuntimeError as exc:
                last_err = exc
                if (
                    "Unknown model" in str(exc)
                    and candidate == name
                    and not name.startswith("hf_hub:")
                ):
                    break
                raise
    assert last_err is not None
    raise last_err


def create_model_with_info(
    name: str,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = False,
    *,
    img_size: Optional[int] = None,
    global_pool: Optional[str] = None,
    patch_size_override: int = 0,
    pretrained_weights: Optional[str | Path] = None,
    checkpoint_key: Optional[str] = None,
    checkpoint_branch: Optional[str] = None,
    strict_backbone: bool = True,
    probe_mode: str = "full",
    **kwargs: Any,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Create a model by name and return ``(model, info_dict)``."""
    info: Dict[str, Any] = {
        "model_name": name,
        "probe_mode": probe_mode,
        "checkpoint_load_info": None,
    }

    if name in _CUSTOM_MODELS:
        if pretrained and pretrained_weights is None:
            print(f"[warn] pretrained weights ignored for custom model '{name}'")
        model = _CUSTOM_MODELS[name](num_classes=num_classes)
        if pretrained_weights is not None:
            info["checkpoint_load_info"] = load_local_pretrained_weights(
                model,
                pretrained_weights,
                checkpoint_key=checkpoint_key,
                checkpoint_branch=checkpoint_branch,
                strict_backbone=strict_backbone,
            )
        configure_probe_mode(model, probe_mode=probe_mode)
        return model, info

    timm_kwargs: Dict[str, Any] = {
        "pretrained": False if pretrained_weights is not None else pretrained,
        "num_classes": num_classes,
        **kwargs,
    }
    if img_size is not None:
        timm_kwargs["img_size"] = int(img_size)
    if global_pool not in (None, "", "default"):
        timm_kwargs["global_pool"] = global_pool

    model = _create_timm_with_fallback(name, **timm_kwargs)

    if patch_size_override and int(patch_size_override) > 0:
        target_img = int(img_size or 224)
        p = int(patch_size_override)
        if target_img % p != 0:
            raise ValueError(
                f"img_size={target_img} is not divisible by patch_size_override={p}"
            )
        if not hasattr(model, "set_input_size"):
            raise AttributeError(
                f"Model {model.__class__.__name__} does not support set_input_size()"
            )
        model.set_input_size(img_size=(target_img, target_img), patch_size=(p, p))

    if pretrained_weights is not None:
        load_info = load_local_pretrained_weights(
            model,
            pretrained_weights,
            checkpoint_key=checkpoint_key,
            checkpoint_branch=checkpoint_branch,
            strict_backbone=strict_backbone,
        )
        info["checkpoint_load_info"] = load_info

    configure_probe_mode(model, probe_mode=probe_mode)
    return model, info


def create_model(
    name: str,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = False,
    **kwargs: Any,
) -> nn.Module:
    """Create a model by name (backward-compatible wrapper around :func:`create_model_with_info`)."""
    model, _ = create_model_with_info(
        name, num_classes=num_classes, pretrained=pretrained, **kwargs
    )
    return model


def is_custom_model(name: str) -> bool:
    """Check whether *name* refers to a custom (non-timm) architecture."""
    return name in _CUSTOM_MODELS


__all__ = [
    "PROBE_MODES",
    "create_model",
    "create_model_with_info",
    "is_custom_model",
    "configure_probe_mode",
    "load_local_pretrained_weights",
    "set_train_mode_for_probe",
    "CustomCNN",
    "ResNet2",
    "ResidualBlock",
]
