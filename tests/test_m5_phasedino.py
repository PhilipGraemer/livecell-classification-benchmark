"""Synthetic checkpoint-loading, linear-probe, and recipe-parity tests for M5 PhaseDINO support.

Note: These tests exercise real ``timm`` DINOv3 architectures using synthetic and
locally generated checkpoints. Verification against an actual continuation-pretrained
PhaseDINO checkpoint remains pending until that checkpoint artifact is supplied.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
import timm
import torch
from PIL import Image

from livecell_classification.config import CELL_TYPES, NUM_CLASSES
from livecell_classification.data import load_manifest_samples
from livecell_classification.dataset import build_verified_dataset
from livecell_classification.models import (
    configure_probe_mode,
    create_model_with_info,
    load_local_pretrained_weights,
    set_train_mode_for_probe,
)
from livecell_classification.recipes import get_recipe
from livecell_classification.training import run_train


def _rect_poly(x: int, y: int, w: int, h: int) -> List[List[float]]:
    return [[float(x), float(y), float(x + w), float(y), float(x + w), float(y + h), float(x), float(y + h)]]


def _timm_dinov3_to_meta_format(
    sd: Dict[str, torch.Tensor],
    *,
    qkv_bias_mode: str = "zero",
) -> Dict[str, torch.Tensor]:
    """Convert a timm DINOv3 state_dict into an official Meta DINOv3 flat checkpoint."""
    out: Dict[str, torch.Tensor] = {}
    qkv_bias_blocks: Dict[str, Dict[str, torch.Tensor]] = {}
    embed_dim = sd["cls_token"].shape[-1]

    for k, v in sd.items():
        if k.startswith("head."):
            continue
        if k.endswith(".attn.q_bias"):
            blk = k.split(".attn.")[0]
            qkv_bias_blocks.setdefault(blk, {})["q"] = v
            continue
        if k.endswith(".attn.v_bias"):
            blk = k.split(".attn.")[0]
            qkv_bias_blocks.setdefault(blk, {})["v"] = v
            continue

        nk = k.replace("reg_token", "storage_tokens")
        nk = nk.replace("gamma_1", "ls1.gamma").replace("gamma_2", "ls2.gamma")
        out[nk] = v.clone()

    if qkv_bias_mode == "zero":
        # Distilled Meta DINOv3 checkpoints include zeroed qkv.bias tensors.
        for k in list(sd.keys()):
            if k.endswith(".attn.qkv.weight"):
                blk = k.split(".attn.")[0]
                out[f"{blk}.attn.qkv.bias"] = torch.zeros(3 * embed_dim)
    elif qkv_bias_mode == "split_qkvb":
        for blk, parts in qkv_bias_blocks.items():
            q = parts["q"]
            v = parts["v"]
            zeros_k = torch.zeros_like(q)
            out[f"{blk}.attn.qkv.bias"] = torch.cat([q, zeros_k, v], dim=-1)
    elif qkv_bias_mode == "nonzero_all":
        for k in list(sd.keys()):
            if k.endswith(".attn.qkv.weight"):
                blk = k.split(".attn.")[0]
                out[f"{blk}.attn.qkv.bias"] = torch.ones(3 * embed_dim) * 0.25

    out["rope_embed.periods"] = torch.ones(embed_dim // 16)
    out["mask_token"] = torch.zeros(1, 1, embed_dim)
    return out


def _build_synthetic_dataset_800(root: Path) -> Path:
    """Build an 800-train-crop synthetic verified dataset to test 1%, 10%, 100% subsets."""
    raw = root / "raw"
    ann_dir = raw / "annotations"
    tv_dir = raw / "images_tv"
    test_dir = raw / "images_test"
    ann_dir.mkdir(parents=True, exist_ok=True)
    tv_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    H, W = 128, 128
    train_imgs, val_imgs, test_imgs = [], [], []
    train_anns, val_anns, test_anns = [], [], []
    img_id = 1
    ann_id = 1

    for c_idx, ct in enumerate(CELL_TYPES):
        # 5 images x 20 annotations = 100 train crops/class -> 800 total (1% = 8 crops, 1/class!)
        for j in range(5):
            fname = f"{ct}_TR_{j}.tif"
            arr = np.full((H, W, 3), 40 + (c_idx * 25) % 180, dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(tv_dir / fname, format="TIFF")
            train_imgs.append({"id": img_id, "file_name": fname, "height": H, "width": W})
            for k in range(20):
                x = 2 + (k % 5) * 20
                y = 2 + (k // 5) * 24
                train_anns.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": [float(x), float(y), 14.0, 14.0],
                    "segmentation": _rect_poly(x, y, 14, 14),
                    "area": 196.0,
                    "iscrowd": 0,
                })
                ann_id += 1
            img_id += 1

        # 1 val image x 2 crops
        vname = f"{ct}_VA.tif"
        Image.fromarray(np.full((H, W, 3), 90, dtype=np.uint8), mode="RGB").save(tv_dir / vname, format="TIFF")
        val_imgs.append({"id": img_id, "file_name": vname, "height": H, "width": W})
        for k in range(2):
            val_anns.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": 1,
                "bbox": [10.0 + k * 25, 10.0, 14.0, 14.0],
                "segmentation": _rect_poly(10 + k * 25, 10, 14, 14),
                "area": 196.0,
                "iscrowd": 0,
            })
            ann_id += 1
        img_id += 1

        # 1 test image x 2 crops
        tname = f"{ct}_TE.tif"
        Image.fromarray(np.full((H, W, 3), 120, dtype=np.uint8), mode="RGB").save(test_dir / tname, format="TIFF")
        test_imgs.append({"id": img_id, "file_name": tname, "height": H, "width": W})
        for k in range(2):
            test_anns.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": 1,
                "bbox": [10.0 + k * 25, 10.0, 14.0, 14.0],
                "segmentation": _rect_poly(10 + k * 25, 10, 14, 14),
                "area": 196.0,
                "iscrowd": 0,
            })
            ann_id += 1
        img_id += 1

    for fname, imgs, anns in (
        ("livecell_coco_train.json", train_imgs, train_anns),
        ("livecell_coco_val.json", val_imgs, val_anns),
        ("livecell_coco_test.json", test_imgs, test_anns),
    ):
        with (ann_dir / fname).open("w", encoding="utf-8") as f:
            json.dump({
                "info": {},
                "categories": [{"id": 1, "name": "cell"}],
                "images": imgs,
                "annotations": anns,
            }, f)

    out_dir = root / "verified_ds"
    build_verified_dataset(
        annotations_dir=ann_dir,
        train_val_images_dir=tv_dir,
        test_images_dir=test_dir,
        output_dir=out_dir,
        check_canonical_counts=False,
        subset_fractions=[0.01, 0.1],
        subset_seed=123,
    )
    return out_dir


class TestMetaDinov3AndNestedCheckpointLoading:
    def test_official_meta_dinov3_flat_format_and_qkv_bias_rules(self, tmp_path: Path):
        torch.manual_seed(0)
        src_small = timm.create_model("vit_small_patch16_dinov3", pretrained=False, num_classes=NUM_CLASSES)
        meta_zero = _timm_dinov3_to_meta_format(src_small.state_dict(), qkv_bias_mode="zero")
        ckpt_zero = tmp_path / "meta_dinov3_zero_bias.pth"
        torch.save(meta_zero, ckpt_zero)

        loaded, info = create_model_with_info(
            "vit_small_patch16_dinov3",
            num_classes=NUM_CLASSES,
            pretrained=True,
            pretrained_weights=ckpt_zero,
            strict_backbone=True,
        )
        load_info = info["checkpoint_load_info"]
        assert load_info["detected_format"] == "meta_dinov3"
        assert "mask_token" in load_info["ignored_buffer_keys"]
        assert "rope_embed.periods" in load_info["ignored_buffer_keys"]
        assert load_info["verified_architecture"]["depth"] == 12
        assert load_info["verified_architecture"]["patch_size"] == [16, 16]
        assert torch.equal(loaded.cls_token, src_small.cls_token)
        assert torch.equal(loaded.blocks[0].gamma_1, src_small.blocks[0].gamma_1)

        # Non-zero qkv.bias succeeds on _qkvb and FAILS on non-qkvb (never silently discarded).
        src_qkvb = timm.create_model("vit_tiny_patch16_dinov3_qkvb", pretrained=False, num_classes=NUM_CLASSES)
        with torch.no_grad():
            src_qkvb.blocks[0].attn.q_bias.fill_(0.42)
            src_qkvb.blocks[0].attn.v_bias.fill_(-0.17)
        meta_qkvb = _timm_dinov3_to_meta_format(src_qkvb.state_dict(), qkv_bias_mode="split_qkvb")
        ckpt_qkvb = tmp_path / "meta_dinov3_qkvb.pth"
        torch.save(meta_qkvb, ckpt_qkvb)

        loaded_qkvb, _ = create_model_with_info(
            "vit_tiny_patch16_dinov3_qkvb",
            num_classes=NUM_CLASSES,
            pretrained=True,
            pretrained_weights=ckpt_qkvb,
        )
        assert torch.allclose(loaded_qkvb.blocks[0].attn.q_bias, src_qkvb.blocks[0].attn.q_bias)
        assert torch.allclose(loaded_qkvb.blocks[0].attn.v_bias, src_qkvb.blocks[0].attn.v_bias)

        # Non-zero qkv.bias on non-qkvb target MUST fail loudly.
        meta_nonzero = _timm_dinov3_to_meta_format(src_small.state_dict(), qkv_bias_mode="nonzero_all")
        ckpt_nonzero = tmp_path / "meta_dinov3_nonzero.pth"
        torch.save(meta_nonzero, ckpt_nonzero)
        with pytest.raises(RuntimeError, match="non-qkvb"):
            create_model_with_info(
                "vit_small_patch16_dinov3",
                num_classes=NUM_CLASSES,
                pretrained=True,
                pretrained_weights=ckpt_nonzero,
            )

    def test_nested_teacher_student_phasedino_branch_isolation(self, tmp_path: Path):
        torch.manual_seed(11)
        teacher_src = timm.create_model("vit_tiny_patch16_dinov3_qkvb", pretrained=False, num_classes=NUM_CLASSES)
        student_src = timm.create_model("vit_tiny_patch16_dinov3_qkvb", pretrained=False, num_classes=NUM_CLASSES)
        with torch.no_grad():
            teacher_src.cls_token.fill_(1.25)
            student_src.cls_token.fill_(-3.5)

        t_meta = _timm_dinov3_to_meta_format(teacher_src.state_dict(), qkv_bias_mode="split_qkvb")
        s_meta = _timm_dinov3_to_meta_format(student_src.state_dict(), qkv_bias_mode="split_qkvb")

        # 1) Nested {"teacher": {"backbone": ...}, "student": {"backbone": ...}}
        nested_ckpt = tmp_path / "phasedino_nested.pth"
        torch.save(
            {
                "teacher": {"backbone": t_meta, "dino_head": {"last_layer.weight": torch.ones(64, 192)}},
                "student": {"backbone": s_meta, "dino_head": {"last_layer.weight": torch.zeros(64, 192)}},
            },
            nested_ckpt,
        )

        m_teacher, info_t = create_model_with_info(
            "vit_tiny_patch16_dinov3_qkvb",
            num_classes=NUM_CLASSES,
            pretrained=True,
            pretrained_weights=nested_ckpt,
        )
        assert info_t["checkpoint_load_info"]["selected_branch"] == "teacher"
        assert "dino_head.last_layer.weight" in info_t["checkpoint_load_info"]["dropped_ssl_head_keys"]
        assert torch.allclose(m_teacher.cls_token, torch.full_like(m_teacher.cls_token, 1.25))

        m_student, info_s = create_model_with_info(
            "vit_tiny_patch16_dinov3_qkvb",
            num_classes=NUM_CLASSES,
            pretrained=True,
            pretrained_weights=nested_ckpt,
            checkpoint_branch="student",
        )
        assert info_s["checkpoint_load_info"]["selected_branch"] == "student"
        assert torch.allclose(m_student.cls_token, torch.full_like(m_student.cls_token, -3.5))

        # 2) Flat DDP-style container {"model": {"module.teacher.backbone.*": ..., "module.student.backbone.*": ...}}
        flat_payload: Dict[str, torch.Tensor] = {}
        for k, v in t_meta.items():
            flat_payload[f"module.teacher.backbone.{k}"] = v
        for k, v in s_meta.items():
            flat_payload[f"module.student.backbone.{k}"] = v
        flat_payload["module.teacher.dino_head.mlp.weight"] = torch.ones(8, 8)
        ddp_ckpt = tmp_path / "phasedino_ddp_flat.pth"
        torch.save({"model": flat_payload}, ddp_ckpt)

        m_ddp_t, info_ddp = create_model_with_info(
            "vit_tiny_patch16_dinov3_qkvb",
            num_classes=NUM_CLASSES,
            pretrained=True,
            pretrained_weights=ddp_ckpt,
            checkpoint_branch="teacher",
        )
        assert info_ddp["checkpoint_load_info"]["selected_branch"] == "teacher"
        assert torch.allclose(m_ddp_t.cls_token, torch.full_like(m_ddp_t.cls_token, 1.25))

    def test_architectural_compatibility_rejections(self, tmp_path: Path):
        src = timm.create_model("vit_tiny_patch16_dinov3_qkvb", pretrained=False, num_classes=NUM_CLASSES)
        base_sd = src.state_dict()

        def _check_reject(mut_sd: Dict[str, torch.Tensor], name: str, err_match: str):
            p = tmp_path / f"{name}.pth"
            torch.save(mut_sd, p)
            target = timm.create_model("vit_tiny_patch16_dinov3_qkvb", pretrained=False, num_classes=NUM_CLASSES)
            with pytest.raises(RuntimeError, match=err_match):
                load_local_pretrained_weights(target, p, strict_backbone=True)

        # Wrong patch size (8x8 instead of 16x16)
        bad_patch = dict(base_sd)
        bad_patch["patch_embed.proj.weight"] = torch.zeros(192, 3, 8, 8)
        _check_reject(bad_patch, "bad_patch", "patch_embed.proj.weight")

        # Wrong depth (only 10 blocks instead of 12)
        bad_depth = {k: v for k, v in base_sd.items() if not k.startswith(("blocks.10.", "blocks.11."))}
        _check_reject(bad_depth, "bad_depth", "block depth mismatch")

        # Wrong register count (2 instead of 4)
        bad_reg = dict(base_sd)
        bad_reg["reg_token"] = torch.zeros(1, 2, 192)
        _check_reject(bad_reg, "bad_reg", "reg_token")

        # Missing non-head backbone key
        missing_key = {k: v for k, v in base_sd.items() if k != "norm.weight"}
        _check_reject(missing_key, "missing_norm", "Backbone key mismatch")

        # Unexpected non-head key
        unexpected_key = dict(base_sd)
        unexpected_key["rogue_backbone_layer.weight"] = torch.zeros(4, 4)
        _check_reject(unexpected_key, "unexpected_key", "Backbone key mismatch")

    def test_vitl16_dinov3_architecture_verification(self):
        # Verify DINOv3 ViT-L/16 structural compatibility and linear probe configuration cleanly.
        m, info = create_model_with_info(
            "vit_large_patch16_dinov3", num_classes=NUM_CLASSES, pretrained=False, probe_mode="linear"
        )
        assert info["probe_mode"] == "linear"
        sd = m.state_dict()
        assert tuple(sd["patch_embed.proj.weight"].shape) == (1024, 3, 16, 16)
        assert tuple(sd["reg_token"].shape) == (1, 4, 1024)
        assert len(m.blocks) == 24
        trainable = [n for n, p in m.named_parameters() if p.requires_grad]
        assert trainable == ["head.weight", "head.bias"]


class TestLinearProbeFullFineTuneAndSubsets:
    def test_linear_probe_keeps_backbone_frozen_and_eval_while_full_updates(self, tmp_path: Path):
        data_root = _build_synthetic_dataset_800(tmp_path)

        # Subset tests: 1%, 10%, 100% with subset_seed=123
        s1 = load_manifest_samples(data_root, "train", data_fraction=0.01, subset_seed=123)
        s10 = load_manifest_samples(data_root, "train", data_fraction=0.1, subset_seed=123)
        s100 = load_manifest_samples(data_root, "train", data_fraction=1.0)
        assert len(s1.sample_ids) == 8
        assert len(s10.sample_ids) == 80
        assert len(s100.sample_ids) == 800
        assert len(set(s1.class_ids)) == 8
        assert len(set(s10.class_ids)) == 8
        assert s1.subset_fingerprint != s10.subset_fingerprint

        # Create synthetic PhaseDINO checkpoint for vit_tiny_patch16_dinov3_qkvb
        torch.manual_seed(77)
        pre_model, _ = create_model_with_info(
            "vit_tiny_patch16_dinov3_qkvb", num_classes=NUM_CLASSES, pretrained=False
        )
        meta_sd = _timm_dinov3_to_meta_format(pre_model.state_dict(), qkv_bias_mode="split_qkvb")
        ckpt_path = tmp_path / "phasedino_tiny_ckpt.pth"
        torch.save({"teacher": {"backbone": meta_sd}}, ckpt_path)

        # Verify set_train_mode_for_probe directly
        configure_probe_mode(pre_model, "linear")
        set_train_mode_for_probe(pre_model, "linear")
        assert pre_model.blocks[0].training is False
        assert pre_model.head.training is True

        # Run 1-epoch linear probing with fixed_scale_pad + imagenet norm on 1% subset
        lin_dir = tmp_path / "out_linear"
        run_train(
            model_name="vit_tiny_patch16_dinov3_qkvb",
            method="pretrained",
            run_seed=42,
            subset_seed=123,
            data_fraction=0.01,
            img_size=64,
            batch_size=4,
            effective_batch_size=4,
            num_workers=0,
            epochs=1,
            patience=5,
            warmup_epochs=1,
            lr=1e-2,
            weight_decay=0.0,
            llrd_factor=0.85,
            llrd_family="dinov3",
            wd_exclusion_policy="dinov3",
            data_root=str(data_root),
            out_dir=str(lin_dir),
            use_amp=False,
            activation_checkpointing=False,
            preprocessing_mode="fixed_scale_pad",
            norm_preset="imagenet",
            pretrained_weights=str(ckpt_path),
            probe_mode="linear",
            checkpoint_selection="dual",
            early_stop_metric="val_loss",
        )

        lin_meta = json.loads((lin_dir / "train_meta.json").read_text(encoding="utf-8"))
        assert lin_meta["probe_mode"] == "linear"
        assert lin_meta["preprocessing_mode"] == "fixed_scale_pad"
        assert lin_meta["subset_fingerprint"] == s1.subset_fingerprint
        assert lin_meta["pretrained_weights_sha256"] is not None
        assert lin_meta["checkpoint_sha256"] is not None
        assert lin_meta["git_commit"] is not None

        saved_lin_sd = torch.load(lin_dir / "best_model.pth", map_location="cpu", weights_only=True)
        orig_backbone = {k: v for k, v in pre_model.state_dict().items() if not k.startswith("head.")}
        for k, v in orig_backbone.items():
            assert torch.equal(saved_lin_sd[k], v), f"Backbone parameter {k} mutated during linear probe!"

        # Run full fine-tuning with aspect_ratio_pad and confirm backbone weights update.
        full_dir = tmp_path / "out_full"
        run_train(
            model_name="vit_tiny_patch16_dinov3_qkvb",
            method="pretrained",
            run_seed=42,
            subset_seed=123,
            data_fraction=0.01,
            img_size=64,
            batch_size=4,
            effective_batch_size=4,
            num_workers=0,
            epochs=2,
            patience=5,
            warmup_epochs=1,
            lr=1e-2,
            weight_decay=0.0,
            llrd_factor=0.85,
            llrd_family="dinov3",
            wd_exclusion_policy="dinov3",
            data_root=str(data_root),
            out_dir=str(full_dir),
            use_amp=False,
            activation_checkpointing=False,
            preprocessing_mode="aspect_ratio_pad",
            norm_preset="imagenet",
            pretrained_weights=str(ckpt_path),
            probe_mode="full",
            checkpoint_selection="dual",
            early_stop_metric="val_loss",
        )
        saved_full_sd = torch.load(full_dir / "best_model.pth", map_location="cpu", weights_only=True)
        changed = any(not torch.equal(saved_full_sd[k], orig_backbone[k]) for k in orig_backbone)
        assert changed, "Full fine-tuning did not update backbone parameters"

    def test_controlled_baseline_and_phasedino_recipe_parity(self):
        base = get_recipe("dinov3_vitl16_baseline_template")
        pd = get_recipe("phasedino_dinov3_vitl16_template")
        assert base["config"] == pd["config"]
        assert base["config"]["data_fractions"] == [0.01, 0.1, 1.0]
        assert base["config"]["subset_seed"] == 123
