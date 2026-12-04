"""Minimal local pretrained / SSL checkpoint loader and linear-probe configuration.

Supports:
- Official Meta DINOv3 flat checkpoints (``storage_tokens``, ``ls1.gamma``,
  ``ls2.gamma``, ``rope_embed.periods``, ``mask_token``, ``qkv.bias`` ->
  ``q_bias``/``v_bias`` on ``_qkvb`` or exact all-zero bias verification on
  non-``_qkvb`` models, SwiGLU ``w1``/``w2``/``w3`` or ``w12``/``w3``).
- Nested PhaseDINO / DINO continuation-pretraining checkpoints
  (``{"teacher": ..., "student": ...}``, ``{"model": {"teacher.backbone.*": ...}}``,
  ``{"teacher": {"backbone": ...}}``, ``model_state_dict``, ``state_dict``).
- Standard ``timm`` and custom CNN state dictionaries.

Strictly verifies architectural compatibility and refuses silent discarding of
incompatible backbone weights.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn as nn

PROBE_MODES: Tuple[str, ...] = ("full", "linear")

_COMMON_NESTED_KEYS: Tuple[str, ...] = (
    "teacher",
    "student",
    "model_ema",
    "model_state_dict",
    "state_dict",
    "model",
    "backbone",
)

_WRAPPER_PREFIXES: Tuple[str, ...] = (
    "module.",
    "_orig_mod.",
)

_BACKBONE_PREFIXES: Tuple[str, ...] = (
    "backbone.",
    "encoder.",
)

_HEAD_KEY_PREFIXES: Tuple[str, ...] = ("head.", "fc.", "classifier.")

_SSL_HEAD_PREFIXES: Tuple[str, ...] = (
    "dino_head.",
    "ibot_head.",
    "koleo.",
    "gram_teacher.",
    "projectors.",
    "lm_head.",
)

_BLOCK_RE = re.compile(r"^blocks\.(\d+)\.")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _unwrap_nested_container(
    raw_obj: Any,
    *,
    checkpoint_key: Optional[str] = None,
    checkpoint_branch: Optional[str] = None,
) -> Tuple[Dict[str, torch.Tensor], str, Optional[str]]:
    """Extract raw tensor state_dict and track selected container key & SSL branch."""
    if not isinstance(raw_obj, Mapping):
        raise ValueError(
            f"Expected mapping checkpoint payload, got {type(raw_obj).__name__}"
        )

    selected_key = "<raw>"
    selected_branch: Optional[str] = None
    obj: Any = raw_obj

    if checkpoint_key is not None:
        if checkpoint_key not in obj:
            raise KeyError(
                f"Requested checkpoint_key={checkpoint_key!r} not found in checkpoint; "
                f"available keys: {list(obj.keys())}"
            )
        obj = obj[checkpoint_key]
        selected_key = checkpoint_key
        if checkpoint_key in ("teacher", "student"):
            selected_branch = checkpoint_key
    else:
        # Check explicit branch dicts first (e.g. {"teacher": ..., "student": ...}).
        if "teacher" in obj or "student" in obj:
            branch = checkpoint_branch or ("teacher" if "teacher" in obj else "student")
            if branch not in obj:
                raise KeyError(
                    f"Requested checkpoint_branch={branch!r} not found; "
                    f"available keys: {list(obj.keys())}"
                )
            if isinstance(obj[branch], Mapping):
                obj = obj[branch]
                selected_key = branch
                selected_branch = branch
        if selected_key == "<raw>":
            for k in _COMMON_NESTED_KEYS:
                if k in obj and isinstance(obj[k], Mapping):
                    obj = obj[k]
                    selected_key = k
                    break

    # Unwrap doubly-nested {"backbone": {...}} inside teacher/student/model dicts.
    if isinstance(obj, Mapping) and "backbone" in obj and isinstance(obj["backbone"], Mapping):
        backbone_sub = {str(k): v for k, v in obj["backbone"].items() if isinstance(v, torch.Tensor)}
        if backbone_sub:
            selected_key = f"{selected_key}.backbone" if selected_key != "<raw>" else "backbone"
            # Preserve sibling SSL head keys in case we want them accounted for cleanly.
            merged: Dict[str, torch.Tensor] = dict(backbone_sub)
            for sibling in ("dino_head", "ibot_head", "head", "classifier"):
                sub = obj.get(sibling)
                if isinstance(sub, Mapping):
                    for sk, sv in sub.items():
                        if isinstance(sv, torch.Tensor):
                            merged[f"{sibling}.{sk}"] = sv
            obj = merged

    if not isinstance(obj, Mapping):
        raise ValueError(
            f"Checkpoint payload under {selected_key!r} is not a mapping (got {type(obj).__name__})"
        )

    tensor_dict: Dict[str, torch.Tensor] = {
        str(k): v for k, v in obj.items() if isinstance(v, torch.Tensor)
    }
    if not tensor_dict:
        raise ValueError(f"No tensor parameters found in checkpoint under {selected_key!r}")

    return tensor_dict, selected_key, selected_branch


def _strip_wrapper_prefixes(state_dict: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        new_k = k
        changed = True
        while changed:
            changed = False
            for prefix in _WRAPPER_PREFIXES:
                if new_k.startswith(prefix):
                    new_k = new_k[len(prefix) :]
                    changed = True
                    break
        out[new_k] = v
    return out


def _select_flat_branch_and_strip_backbone(
    state_dict: Mapping[str, torch.Tensor],
    *,
    model_sd: Mapping[str, torch.Tensor],
    checkpoint_branch: Optional[str],
    initial_branch: Optional[str],
) -> Tuple[Dict[str, torch.Tensor], Optional[str]]:
    """Select ``teacher.`` or ``student.`` branch if flat prefixed keys exist, then strip backbone prefix."""
    stripped = _strip_wrapper_prefixes(state_dict)
    has_teacher = any(k.startswith("teacher.") for k in stripped)
    has_student = any(k.startswith("student.") for k in stripped)

    selected_branch = initial_branch
    if has_teacher or has_student:
        target_branch = checkpoint_branch or ("teacher" if has_teacher else "student")
        branch_prefix = f"{target_branch}."
        filtered = {
            k[len(branch_prefix) :]: v
            for k, v in stripped.items()
            if k.startswith(branch_prefix)
        }
        if not filtered:
            available = [b for b, present in (("teacher", has_teacher), ("student", has_student)) if present]
            raise KeyError(
                f"Requested checkpoint_branch={target_branch!r} not found among flat keys; "
                f"available branches: {available}"
            )
        selected_branch = target_branch
        stripped = _strip_wrapper_prefixes(filtered)
    elif checkpoint_branch is not None and initial_branch is None:
        raise KeyError(
            f"Requested checkpoint_branch={checkpoint_branch!r}, but checkpoint contains neither "
            "nested nor prefixed 'teacher'/'student' weights."
        )

    active_prefixes = tuple(
        p for p in _BACKBONE_PREFIXES if not any(mk.startswith(p) for mk in model_sd)
    )
    out: Dict[str, torch.Tensor] = {}
    for k, v in stripped.items():
        new_k = k
        changed = True
        while changed:
            changed = False
            for prefix in active_prefixes:
                if new_k.startswith(prefix):
                    new_k = new_k[len(prefix) :]
                    changed = True
                    break
        if new_k in out:
            raise ValueError(f"Duplicate key after prefix stripping: {new_k!r} (from {k!r})")
        out[new_k] = v
    return out, selected_branch


def _is_head_key(key: str, model_head_prefix: Optional[str]) -> bool:
    if model_head_prefix and key.startswith(model_head_prefix + "."):
        return True
    return key.startswith(_HEAD_KEY_PREFIXES)


def _is_ssl_head_key(key: str) -> bool:
    return key.startswith(_SSL_HEAD_PREFIXES)


def _is_dinov3_pretrain_buffer(key: str) -> bool:
    return (
        key == "mask_token"
        or key == "rope_embed.periods"
        or key.endswith(".periods")
        or key.endswith(".bias_mask")
        or key.startswith("local_cls_norm")
    )


def _classifier_attr_name(model: nn.Module) -> Optional[str]:
    cfg = getattr(model, "default_cfg", None)
    if isinstance(cfg, Mapping) and cfg.get("classifier"):
        return str(cfg["classifier"]).split(".")[0]
    for attr in ("head", "fc", "classifier"):
        if hasattr(model, attr):
            return attr
    return None


def _is_meta_dinov3_state_dict(sd: Mapping[str, torch.Tensor]) -> bool:
    return any(
        k == "storage_tokens"
        or k == "rope_embed.periods"
        or ".ls1.gamma" in k
        or ".ls2.gamma" in k
        or ".mlp.w12." in k
        or ".mlp.w1." in k
        or ".mlp.w2." in k
        or ".mlp.w3." in k
        for k in sd
    )


def _remap_meta_dinov3_to_timm(
    sd: Mapping[str, torch.Tensor],
    model_sd: Mapping[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Remap official Meta DINOv3 checkpoint keys cleanly to timm Eva DINOv3 keys."""
    out: Dict[str, torch.Tensor] = {}
    has_qkv_split_bias = "blocks.0.attn.q_bias" in model_sd and "blocks.0.attn.v_bias" in model_sd

    for k, v in sd.items():
        if k.endswith("attn.qkv.bias"):
            if has_qkv_split_bias:
                qv, kv, vv = v.chunk(3, dim=-1)
                if kv.abs().max().item() > 1e-6:
                    raise RuntimeError(
                        f"Checkpoint key {k!r} has non-zero key bias (max={kv.abs().max().item():.3e}); "
                        "timm Eva DINOv3 requires zero key bias."
                    )
                out[k.replace("qkv.bias", "q_bias")] = qv
                out[k.replace("qkv.bias", "v_bias")] = vv
                continue
            elif k not in model_sd:
                # Distilled Meta DINOv3 B/L/H checkpoints store all-zero qkv.bias.
                if torch.all(v == 0):
                    continue
                raise RuntimeError(
                    f"Checkpoint contains non-zero {k!r} (max={v.abs().max().item():.3e}), "
                    "which is incompatible with a non-qkvb target model. Select a '*_qkvb' DINOv3 model variant."
                )

        nk = k
        nk = nk.replace("storage_tokens", "reg_token")
        nk = nk.replace("ls1.gamma", "gamma_1")
        nk = nk.replace("ls2.gamma", "gamma_2")
        nk = nk.replace("mlp.ffn_ln", "mlp.norm")
        nk = nk.replace("attn.inner_attn_ln", "attn.norm")
        nk = nk.replace("mlp.w12", "mlp.fc1")
        nk = nk.replace("mlp.w1", "mlp.fc1_g")
        nk = nk.replace("mlp.w2", "mlp.fc1_x")
        nk = nk.replace("mlp.w3", "mlp.fc2")
        out[nk] = v
    return out


def _verify_backbone_architecture(
    backbone_sd: Mapping[str, torch.Tensor],
    model: nn.Module,
    model_sd: Mapping[str, torch.Tensor],
    ckpt_path: Path,
) -> Dict[str, Any]:
    """Verify patch size, embed dim, depth, register count, FFN type, and tensor shapes before loading."""
    arch_summary: Dict[str, Any] = {}

    if "patch_embed.proj.weight" in model_sd and "patch_embed.proj.weight" in backbone_sd:
        ckpt_shape = tuple(backbone_sd["patch_embed.proj.weight"].shape)
        model_shape = tuple(model_sd["patch_embed.proj.weight"].shape)
        if ckpt_shape != model_shape:
            raise RuntimeError(
                f"Architectural mismatch in {ckpt_path} at patch_embed.proj.weight: "
                f"checkpoint={ckpt_shape} vs model={model_shape}"
            )
        arch_summary["embed_dim"] = int(model_shape[0])
        arch_summary["patch_size"] = [int(model_shape[2]), int(model_shape[3])]

    if "cls_token" in model_sd and "cls_token" in backbone_sd:
        c_shape = tuple(backbone_sd["cls_token"].shape)
        m_shape = tuple(model_sd["cls_token"].shape)
        if c_shape != m_shape:
            raise RuntimeError(
                f"Architectural mismatch in {ckpt_path} at cls_token: "
                f"checkpoint={c_shape} vs model={m_shape}"
            )

    if "reg_token" in model_sd and "reg_token" in backbone_sd:
        c_shape = tuple(backbone_sd["reg_token"].shape)
        m_shape = tuple(model_sd["reg_token"].shape)
        if c_shape != m_shape:
            raise RuntimeError(
                f"Architectural mismatch in {ckpt_path} at reg_token (register count / dim): "
                f"checkpoint={c_shape} vs model={m_shape}"
            )
        arch_summary["num_reg_tokens"] = int(m_shape[1])

    model_blocks = getattr(model, "blocks", None)
    if isinstance(model_blocks, (nn.ModuleList, nn.Sequential)):
        ckpt_block_ids = set()
        for k in backbone_sd:
            m = _BLOCK_RE.match(k)
            if m:
                ckpt_block_ids.add(int(m.group(1)))
        if ckpt_block_ids and (
            len(ckpt_block_ids) != len(model_blocks)
            or max(ckpt_block_ids) + 1 != len(model_blocks)
        ):
            raise RuntimeError(
                f"Transformer block depth mismatch in {ckpt_path}: "
                f"checkpoint has {len(ckpt_block_ids)} blocks (max_idx={max(ckpt_block_ids)}), "
                f"target model expects {len(model_blocks)} blocks"
            )
        arch_summary["depth"] = len(model_blocks)

    # FFN type compatibility (SwiGLU vs standard 2-layer MLP)
    ckpt_swiglu = any(".mlp.fc1_g." in k or ".mlp.fc1_x." in k for k in backbone_sd)
    model_swiglu = any(".mlp.fc1_g." in k or ".mlp.fc1_x." in k for k in model_sd)
    if ckpt_swiglu != model_swiglu:
        raise RuntimeError(
            f"FFN architecture mismatch in {ckpt_path}: "
            f"checkpoint SwiGLU={ckpt_swiglu} vs target model SwiGLU={model_swiglu}"
        )

    # Check shape compatibility for every overlapping backbone tensor upfront.
    shape_mismatches = []
    for k, v in backbone_sd.items():
        if k in model_sd and tuple(v.shape) != tuple(model_sd[k].shape):
            shape_mismatches.append((k, tuple(v.shape), tuple(model_sd[k].shape)))
    if shape_mismatches:
        preview = "; ".join(f"{k}: ckpt={cs} vs model={ms}" for k, cs, ms in shape_mismatches[:5])
        raise RuntimeError(
            f"Backbone tensor shape mismatch loading {ckpt_path}: {preview}"
        )

    return arch_summary


def load_local_pretrained_weights(
    model: nn.Module,
    checkpoint_path: str | Path,
    *,
    checkpoint_key: Optional[str] = None,
    checkpoint_branch: Optional[str] = None,
    strict_backbone: bool = True,
) -> Dict[str, Any]:
    """Load local pretrained weights (official DINOv3, PhaseDINO, or timm/custom) into ``model``.

    Verifies architectural compatibility (patch size, embed dim, depth, register tokens,
    FFN family, tensor shapes), strictly separates known SSL heads / DINOv3 pretrain buffers
    from backbone weights, and fails loudly if any backbone key is missing or unexpected
    when ``strict_backbone=True``.
    """
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Local pretrained checkpoint not found: {ckpt_path}")
    if checkpoint_branch is not None and checkpoint_branch not in ("teacher", "student"):
        raise ValueError(
            f"checkpoint_branch must be 'teacher', 'student', or None, got {checkpoint_branch!r}"
        )

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    tensor_dict, selected_key, initial_branch = _unwrap_nested_container(
        raw,
        checkpoint_key=checkpoint_key,
        checkpoint_branch=checkpoint_branch,
    )
    model_sd = model.state_dict()
    cleaned, selected_branch = _select_flat_branch_and_strip_backbone(
        tensor_dict,
        model_sd=model_sd,
        checkpoint_branch=checkpoint_branch,
        initial_branch=initial_branch,
    )
    head_attr = _classifier_attr_name(model)

    # Partition explicit SSL heads & DINOv3 pretraining buffers before remapping.
    ssl_dropped: List[str] = []
    buffer_ignored: List[str] = []
    remaining: Dict[str, torch.Tensor] = {}
    is_meta_dinov3 = _is_meta_dinov3_state_dict(cleaned)

    for k, v in cleaned.items():
        if _is_ssl_head_key(k):
            ssl_dropped.append(k)
        elif k not in model_sd and _is_dinov3_pretrain_buffer(k):
            buffer_ignored.append(k)
        else:
            remaining[k] = v

    if is_meta_dinov3:
        detected_format = "meta_dinov3"
        remapped = _remap_meta_dinov3_to_timm(remaining, model_sd)
    else:
        detected_format = "timm_or_native"
        remapped = remaining

    backbone_candidates: Dict[str, torch.Tensor] = {}
    filtered: Dict[str, torch.Tensor] = {}
    dropped_head_keys: List[str] = []
    for k, v in remapped.items():
        if _is_head_key(k, head_attr):
            if k in model_sd and tuple(model_sd[k].shape) == tuple(v.shape):
                filtered[k] = v
            else:
                dropped_head_keys.append(k)
        else:
            backbone_candidates[k] = v
            filtered[k] = v

    verified_arch = _verify_backbone_architecture(backbone_candidates, model, model_sd, ckpt_path)

    incompatible = model.load_state_dict(filtered, strict=False)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)

    non_head_missing = [k for k in missing if not _is_head_key(k, head_attr)]
    non_head_unexpected = [k for k in unexpected if not _is_head_key(k, head_attr)]

    if strict_backbone and (non_head_missing or non_head_unexpected):
        raise RuntimeError(
            f"Backbone key mismatch loading {ckpt_path} "
            f"(key={selected_key!r}, branch={selected_branch!r}, format={detected_format}): "
            f"missing={non_head_missing[:10]} (total {len(non_head_missing)}), "
            f"unexpected={non_head_unexpected[:10]} (total {len(non_head_unexpected)})"
        )

    return {
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": _sha256_file(ckpt_path),
        "selected_key": selected_key,
        "selected_branch": selected_branch,
        "detected_format": detected_format,
        "verified_architecture": verified_arch,
        "loaded_keys_count": len(filtered) - len(non_head_unexpected),
        "dropped_head_keys": sorted(dropped_head_keys),
        "dropped_ssl_head_keys": sorted(ssl_dropped),
        "ignored_buffer_keys": sorted(buffer_ignored),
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
