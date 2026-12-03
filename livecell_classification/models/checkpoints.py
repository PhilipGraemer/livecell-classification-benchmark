"""Minimal local pretrained / SSL checkpoint loader and linear-probe configuration."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn as nn

PROBE_MODES: Tuple[str, ...] = ("full", "linear")

_COMMON_NESTED_KEYS: Tuple[str, ...] = (
    "teacher",
    "student",
    "model_state_dict",
    "state_dict",
    "model",
    "backbone",
)

_COMMON_PREFIXES: Tuple[str, ...] = (
    "module.",
    "_orig_mod.",
    "teacher.backbone.",
    "student.backbone.",
    "backbone.",
    "encoder.",
)

_HEAD_KEY_PREFIXES: Tuple[str, ...] = ("head.", "fc.", "classifier.")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_state_dict(
    raw_obj: Any,
    checkpoint_key: Optional[str] = None,
) -> Tuple[Dict[str, torch.Tensor], str]:
    """Extract a tensor state_dict from common PyTorch / SSL checkpoint containers."""
    selected = "<raw>"
    obj = raw_obj

    if isinstance(obj, Mapping):
        if checkpoint_key is not None:
            if checkpoint_key not in obj:
                raise KeyError(
                    f"Requested checkpoint_key={checkpoint_key!r} not found in checkpoint; "
                    f"available keys: {list(obj.keys())}"
                )
            obj = obj[checkpoint_key]
            selected = checkpoint_key
        else:
            for k in _COMMON_NESTED_KEYS:
                if k in obj and isinstance(obj[k], Mapping):
                    obj = obj[k]
                    selected = k
                    break

    if not isinstance(obj, Mapping):
        raise ValueError(
            f"Checkpoint payload under {selected!r} is not a state_dict mapping (got {type(obj).__name__})"
        )

    tensor_dict: Dict[str, torch.Tensor] = {
        str(k): v for k, v in obj.items() if isinstance(v, torch.Tensor)
    }
    if not tensor_dict:
        raise ValueError(f"No tensor parameters found in checkpoint under {selected!r}")
    return tensor_dict, selected


def _strip_prefixes(state_dict: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        new_k = k
        changed = True
        while changed:
            changed = False
            for prefix in _COMMON_PREFIXES:
                if new_k.startswith(prefix):
                    new_k = new_k[len(prefix) :]
                    changed = True
                    break
        out[new_k] = v
    return out


def _is_head_key(key: str, model_head_prefix: Optional[str]) -> bool:
    if model_head_prefix and key.startswith(model_head_prefix + "."):
        return True
    return key.startswith(_HEAD_KEY_PREFIXES)


def _classifier_attr_name(model: nn.Module) -> Optional[str]:
    cfg = getattr(model, "default_cfg", None)
    if isinstance(cfg, Mapping) and cfg.get("classifier"):
        return str(cfg["classifier"]).split(".")[0]
    for attr in ("head", "fc", "classifier"):
        if hasattr(model, attr):
            return attr
    return None


def load_local_pretrained_weights(
    model: nn.Module,
    checkpoint_path: str | Path,
    *,
    checkpoint_key: Optional[str] = None,
    strict_backbone: bool = True,
) -> Dict[str, Any]:
    """Load local pretrained weights (e.g., PhaseDINO DINOv3 ViT-L/16) into ``model``.

    Strips common DDP/compile/SSL wrapper prefixes, drops mismatched classifier/projection
    head tensors, and fails loudly if any non-head backbone weights are missing or
    unexpected when ``strict_backbone=True``.
    """
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Local pretrained checkpoint not found: {ckpt_path}")

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_dict, selected_key = _extract_state_dict(raw, checkpoint_key=checkpoint_key)
    cleaned = _strip_prefixes(state_dict)

    model_sd = model.state_dict()
    head_attr = _classifier_attr_name(model)

    filtered: Dict[str, torch.Tensor] = {}
    dropped_head_keys: List[str] = []
    for k, v in cleaned.items():
        if _is_head_key(k, head_attr):
            if k in model_sd and tuple(model_sd[k].shape) == tuple(v.shape):
                filtered[k] = v
            else:
                dropped_head_keys.append(k)
        else:
            filtered[k] = v

    incompatible = model.load_state_dict(filtered, strict=False)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)

    non_head_missing = [k for k in missing if not _is_head_key(k, head_attr)]
    non_head_unexpected = [k for k in unexpected if not _is_head_key(k, head_attr)]

    if strict_backbone and (non_head_missing or non_head_unexpected):
        raise RuntimeError(
            f"Backbone key mismatch loading {ckpt_path} (key={selected_key!r}): "
            f"missing={non_head_missing[:10]} (total {len(non_head_missing)}), "
            f"unexpected={non_head_unexpected[:10]} (total {len(non_head_unexpected)})"
        )

    return {
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": _sha256_file(ckpt_path),
        "selected_key": selected_key,
        "loaded_keys_count": len(filtered) - len(non_head_unexpected),
        "dropped_head_keys": dropped_head_keys,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
    }


def _find_classifier_module(model: nn.Module) -> nn.Module:
    if hasattr(model, "get_classifier"):
        head = model.get_classifier()
        if isinstance(head, nn.Module) and not isinstance(head, nn.Identity):
            if any(True for _ in head.parameters()):
                return head
    for attr in ("head", "fc", "classifier"):
        mod = getattr(model, attr, None)
        if isinstance(mod, nn.Module) and any(True for _ in mod.parameters()):
            return mod
    raise ValueError(
        f"Could not locate trainable classification head on {model.__class__.__name__} for linear probing"
    )


def configure_probe_mode(model: nn.Module, probe_mode: str = "full") -> List[str]:
    """Configure ``requires_grad`` for ``full`` fine-tuning or ``linear`` probing."""
    if probe_mode not in PROBE_MODES:
        raise ValueError(f"Unknown probe_mode={probe_mode!r}; expected one of {PROBE_MODES}")

    if probe_mode == "full":
        for p in model.parameters():
            p.requires_grad = True
        return [n for n, p in model.named_parameters() if p.requires_grad]

    for p in model.parameters():
        p.requires_grad = False

    head = _find_classifier_module(model)
    for p in head.parameters():
        p.requires_grad = True

    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("Linear probing enabled, but zero trainable head parameters found")
    return trainable


def set_train_mode_for_probe(model: nn.Module, probe_mode: str = "full") -> None:
    """Set train/eval mode cleanly for full fine-tuning vs linear probing."""
    if probe_mode == "full":
        model.train()
        return
    if probe_mode == "linear":
        model.eval()
        head = _find_classifier_module(model)
        head.train()
        return
    raise ValueError(f"Unknown probe_mode={probe_mode!r}; expected one of {PROBE_MODES}")
