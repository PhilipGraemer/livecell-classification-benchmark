"""Optimiser utilities: architecture-specific LLRD parameter groups and EMA.

Preserves the exact historical parameter-group and weight-decay exclusion logic
from the ARCHIE rerun scripts (``nigoki_reruns.py``, ``swin_reruns.py``,
``dinov3_reruns.py``, ``nigiri_reruns.py``, ``CNN_reruns.py``, ``enb5_reruns.py``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from livecell_classification.config import NO_DECAY_KEYWORDS

WD_EXCLUSION_POLICIES: Dict[str, Tuple[str, ...]] = {
    "none": (),
    "default": NO_DECAY_KEYWORDS,
    "vit": NO_DECAY_KEYWORDS,
    "swin": ("bias", "norm", "relative_position_bias_table"),
    "dinov3": ("bias", "norm", "cls_token", "pos_embed", "rope"),
    "nigiri": ("bias", "norm", "bn", "cls_token", "pos_embed", "rope"),
    "efficientnet": ("bias", "bn", "norm"),
}


def _detect_num_blocks(model: nn.Module, fallback: int = 12) -> int:
    block_ids = [
        int(name.split(".")[1])
        for name, _ in model.named_parameters()
        if name.startswith("blocks.") and name.split(".")[1].isdigit()
    ]
    return max(block_ids) + 1 if block_ids else fallback


# ──────────────────────────────────────────────────────────────────────
# LLRD parameter group builders
# ──────────────────────────────────────────────────────────────────────

def get_vit_param_groups(
    model: nn.Module,
    base_lr: float,
    weight_decay: float,
    llrd_factor: float = 1.0,
    num_blocks: Optional[int] = None,
    no_decay_keywords: Tuple[str, ...] = NO_DECAY_KEYWORDS,
) -> List[Dict[str, Any]]:
    """Build per-parameter groups for flat ViT / EVA models with optional LLRD."""
    if llrd_factor >= 1.0:
        decay, no_decay = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if no_decay_keywords and any(kw in name.lower() for kw in no_decay_keywords):
                no_decay.append(p)
            else:
                decay.append(p)
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    resolved_blocks = int(num_blocks) if num_blocks is not None else _detect_num_blocks(model, 12)
    num_layers = resolved_blocks + 2  # embed + N blocks + head

    def _layer_id(name: str) -> int:
        if any(name.startswith(p) for p in ("patch_embed", "cls_token", "pos_embed", "rope")):
            return 0
        if name.startswith("blocks.") and name.split(".")[1].isdigit():
            return int(name.split(".")[1]) + 1
        return num_layers - 1

    scales = {i: llrd_factor ** (num_layers - 1 - i) for i in range(num_layers)}
    groups: List[Dict[str, Any]] = []
    seen = set()

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        lid = _layer_id(name)
        skip_wd = bool(no_decay_keywords) and any(kw in name.lower() for kw in no_decay_keywords)
        groups.append({
            "params": [p],
            "lr": base_lr * scales[lid],
            "weight_decay": 0.0 if skip_wd else weight_decay,
        })
    return groups


def get_swin_param_groups(
    model: nn.Module,
    base_lr: float,
    weight_decay: float,
    llrd_factor: float = 0.85,
    depths: Sequence[int] = (2, 2, 18, 2),
    no_decay_keywords: Tuple[str, ...] = WD_EXCLUSION_POLICIES["swin"],
) -> List[Dict[str, Any]]:
    """Build Swin-B parameter groups matching ``swin_reruns.py``."""
    depths_list = [int(d) for d in depths]
    num_layer_ids = sum(depths_list) + 2

    def _layer_id(name: str) -> int:
        if "patch_embed" in name:
            return 0
        if name.startswith("layers."):
            parts = name.split(".")
            stage_idx = int(parts[1])
            if "downsample" in name:
                return sum(depths_list[: stage_idx + 1])
            if "blocks." in name:
                block_idx = int(parts[3])
                return sum(depths_list[:stage_idx]) + block_idx + 1
        return num_layer_ids - 1

    scales = {lid: llrd_factor ** (num_layer_ids - 1 - lid) for lid in range(num_layer_ids)}
    groups: List[Dict[str, Any]] = []
    seen = set()

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        lid = _layer_id(name)
        skip_wd = bool(no_decay_keywords) and any(kw in name.lower() for kw in no_decay_keywords)
        groups.append({
            "params": [p],
            "lr": base_lr * scales[lid],
            "weight_decay": 0.0 if skip_wd else weight_decay,
        })
    return groups


def get_dinov3_param_groups(
    model: nn.Module,
    base_lr: float,
    weight_decay: float,
    llrd_factor: float = 0.85,
    num_blocks: Optional[int] = None,
    no_decay_keywords: Tuple[str, ...] = WD_EXCLUSION_POLICIES["dinov3"],
) -> List[Dict[str, Any]]:
    """Build DINOv3 ViT parameter groups matching ``dinov3_reruns.py`` (auto-detects ViT-B/L)."""
    resolved_blocks = int(num_blocks) if num_blocks is not None else _detect_num_blocks(model, 12)
    num_layers = resolved_blocks + 2

    nwd_names = set()
    if hasattr(model, "no_weight_decay"):
        try:
            nwd_names = set(model.no_weight_decay())
        except TypeError:
            nwd_names = set(model.no_weight_decay)

    def _layer_id(name: str) -> int:
        if "patch_embed" in name:
            return 0
        if name.startswith("blocks.") and name.split(".")[1].isdigit():
            return int(name.split(".")[1]) + 1
        return num_layers - 1

    scales = {lid: llrd_factor ** (num_layers - 1 - lid) for lid in range(num_layers)}
    groups: List[Dict[str, Any]] = []
    seen = set()

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        lid = _layer_id(name)
        skip_wd = (
            name in nwd_names
            or p.ndim <= 1
            or (bool(no_decay_keywords) and any(kw in name.lower() for kw in no_decay_keywords))
        )
        groups.append({
            "params": [p],
            "lr": base_lr * scales[lid],
            "weight_decay": 0.0 if skip_wd else weight_decay,
        })
    return groups


def get_efficientnet_param_groups(
    model: nn.Module,
    base_lr: float,
    weight_decay: float,
    llrd_factor: float = 0.85,
    no_decay_keywords: Tuple[str, ...] = WD_EXCLUSION_POLICIES["efficientnet"],
) -> List[Dict[str, Any]]:
    """Build EfficientNet LLRD parameter groups matching ``nigoki_reruns.py``."""
    block_idxs = sorted({
        int(n.split(".")[1])
        for n, _ in model.named_parameters()
        if n.startswith("blocks.") and n.split(".")[1].isdigit()
    })
    stages = ["conv_stem"] + [f"blocks.{i}." for i in block_idxs] + ["conv_head", "classifier"]
    num_stages = len(stages)

    def _stage_id(name: str) -> int:
        for i, s in enumerate(stages):
            if name.startswith(s):
                return i
        return num_stages - 1

    scales = {i: llrd_factor ** (num_stages - 1 - i) for i in range(num_stages)}
    groups: List[Dict[str, Any]] = []
    seen = set()

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        sid = _stage_id(name)
        skip_wd = bool(no_decay_keywords) and any(kw in name.lower() for kw in no_decay_keywords)
        groups.append({
            "params": [p],
            "lr": base_lr * scales[sid],
            "weight_decay": 0.0 if skip_wd else weight_decay,
        })
    return groups


def _infer_llrd_family(model_name: str) -> str:
    n = model_name.lower()
    if "dinov3" in n:
        return "dinov3"
    if "swin" in n:
        return "swin"
    if any(tag in n for tag in ("vit_", "eva", "deit", "beit", "vit")):
        return "vit"
    if "efficientnet" in n:
        return "efficientnet"
    return "none"


def build_param_groups(
    model: nn.Module,
    *,
    model_name: str,
    base_lr: float,
    weight_decay: float,
    pretrained: bool,
    llrd_factor: float = 1.0,
    llrd_family: str = "auto",
    wd_exclusion_policy: str = "default",
    swin_depths: Sequence[int] = (2, 2, 18, 2),
    probe_mode: str = "full",
):
    """Build parameter groups faithfully matching the selected recipe/policy."""
    if wd_exclusion_policy not in WD_EXCLUSION_POLICIES:
        raise ValueError(
            f"Unknown wd_exclusion_policy={wd_exclusion_policy!r}; "
            f"expected one of {tuple(WD_EXCLUSION_POLICIES.keys())}"
        )

    no_decay_kw = WD_EXCLUSION_POLICIES[wd_exclusion_policy]

    # Linear probing or plain AdamW without WD exclusions (CNN_reruns / enb5_reruns).
    if probe_mode == "linear":
        trainable = [p for p in model.parameters() if p.requires_grad]
        return [{"params": trainable, "weight_decay": weight_decay}]

    if pretrained and llrd_factor < 1.0:
        family = _infer_llrd_family(model_name) if llrd_family == "auto" else llrd_family
        if family == "dinov3":
            return get_dinov3_param_groups(
                model,
                base_lr=base_lr,
                weight_decay=weight_decay,
                llrd_factor=llrd_factor,
                no_decay_keywords=no_decay_kw or WD_EXCLUSION_POLICIES["dinov3"],
            )
        if family == "swin":
            return get_swin_param_groups(
                model,
                base_lr=base_lr,
                weight_decay=weight_decay,
                llrd_factor=llrd_factor,
                depths=swin_depths,
                no_decay_keywords=no_decay_kw or WD_EXCLUSION_POLICIES["swin"],
            )
        if family == "efficientnet":
            return get_efficientnet_param_groups(
                model,
                base_lr=base_lr,
                weight_decay=weight_decay,
                llrd_factor=llrd_factor,
                no_decay_keywords=no_decay_kw or WD_EXCLUSION_POLICIES["efficientnet"],
            )
        if family == "vit":
            return get_vit_param_groups(
                model,
                base_lr=base_lr,
                weight_decay=weight_decay,
                llrd_factor=llrd_factor,
                no_decay_keywords=no_decay_kw,
            )

    if wd_exclusion_policy == "none":
        return [p for p in model.parameters() if p.requires_grad]

    nwd_names = set()
    if wd_exclusion_policy == "dinov3" and hasattr(model, "no_weight_decay"):
        try:
            nwd_names = set(model.no_weight_decay())
        except TypeError:
            nwd_names = set(model.no_weight_decay)

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = (
            (wd_exclusion_policy == "dinov3" and (name in nwd_names or p.ndim <= 1))
            or any(kw in name.lower() for kw in no_decay_kw)
        )
        if is_no_decay:
            no_decay.append(p)
        else:
            decay.append(p)

    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


# ──────────────────────────────────────────────────────────────────────
# EMA
# ──────────────────────────────────────────────────────────────────────

class EMA:
    """Exponential moving average of model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.9999) -> None:
        self.decay = decay
        self.shadow = {k: v.clone().detach() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k].mul_(self.decay).add_(v, alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return self.shadow
