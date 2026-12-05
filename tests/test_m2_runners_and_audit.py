"""Tests for M1 hardening points and M2 recipes, checkpoints, probing, and runners."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

from livecell_classification.data import (
    AspectRatioPad,
    load_manifest_samples,
    make_eval_transform,
    make_train_transform,
)
from livecell_classification.dataset import (
    COMPLETION_MARKER_NAME,
    DatasetIntegrityError,
    audit_verified_dataset,
    build_verified_dataset,
)
from livecell_classification.models import (
    create_model_with_info,
    load_local_pretrained_weights,
    set_train_mode_for_probe,
)
from livecell_classification.optim import build_param_groups
from livecell_classification.recipes import get_recipe, list_recipes, load_recipes_inventory
from scripts.train import main as train_main
from tests.test_dataset_m1 import _create_synthetic_livecell_source


class TestM1Hardening:
    def test_completion_marker_blocks_incomplete_or_tampered_builds(self, tmp_path: Path) -> None:
        src = _create_synthetic_livecell_source(tmp_path / "raw")
        out_dir = tmp_path / "verified"
        build_verified_dataset(
            annotations_dir=src["annotations_dir"],
            train_val_images_dir=src["train_val_images_dir"],
            test_images_dir=src["test_images_dir"],
            output_dir=out_dir,
            check_canonical_counts=False,
        )

        marker_path = out_dir / COMPLETION_MARKER_NAME
        assert marker_path.is_file()

        # 1. Leftover .partial file blocks consumption & audit
        partial = out_dir / "hdf5" / "train" / "A172.h5.partial"
        partial.write_bytes(b"incomplete")
        with pytest.raises(DatasetIntegrityError, match="partial"):
            load_manifest_samples(out_dir, "train")
        partial.unlink()

        # 2. Missing completion marker blocks consumption & audit
        marker_backup = marker_path.read_text()
        marker_path.unlink()
        with pytest.raises(DatasetIntegrityError, match=COMPLETION_MARKER_NAME):
            load_manifest_samples(out_dir, "train")
        with pytest.raises(DatasetIntegrityError, match=COMPLETION_MARKER_NAME):
            audit_verified_dataset(out_dir, check_canonical_counts=False)

        # 3. Tampered marker sha256 blocks consumption
        bad_marker = json.loads(marker_backup)
        bad_marker["dataset_manifest_sha256"] = "0" * 64
        marker_path.write_text(json.dumps(bad_marker))
        with pytest.raises(DatasetIntegrityError, match="dataset_manifest_sha256"):
            load_manifest_samples(out_dir, "train")

    def test_independent_coco_and_pixel_reconstruction_audit(self, tmp_path: Path) -> None:
        src = _create_synthetic_livecell_source(tmp_path / "raw")
        out_dir = tmp_path / "verified"
        build_verified_dataset(
            annotations_dir=src["annotations_dir"],
            train_val_images_dir=src["train_val_images_dir"],
            test_images_dir=src["test_images_dir"],
            output_dir=out_dir,
            check_canonical_counts=False,
        )

        report = audit_verified_dataset(
            out_dir,
            check_canonical_counts=False,
            annotations_dir=src["annotations_dir"],
            train_val_images_dir=src["train_val_images_dir"],
            test_images_dir=src["test_images_dir"],
            pixel_reconstruction_samples=16,
            pixel_check_seed=123,
        )
        assert report["passed"] is True
        assert report["coco_verified"] is True
        assert report["pixel_reconstruction_checked"] == 16

        # Mutate 1 pixel in a train HDF5 and skip file hash checks -> pixel reconstruction must fail!
        tampered = tmp_path / "tampered"
        shutil.copytree(out_dir, tampered)
        train_tbl = pq.read_table(tampered / "manifests" / "train.parquet")
        first_rel = train_tbl["hdf5_relpath"].to_pylist()[0]
        first_idx = train_tbl["h5_index"].to_pylist()[0]
        with h5py.File(tampered / first_rel, "r+") as hf:
            arr = hf["images"][first_idx].copy()
            arr[0] = (int(arr[0]) + 17) % 256
            hf["images"][first_idx] = arr

        # Sample enough items (all of them) with verify_file_hashes=False to guarantee hitting first_rel
        with pytest.raises(DatasetIntegrityError, match="Pixel reconstruction array mismatch"):
            audit_verified_dataset(
                tampered,
                check_canonical_counts=False,
                verify_file_hashes=False,
                annotations_dir=src["annotations_dir"],
                train_val_images_dir=src["train_val_images_dir"],
                test_images_dir=src["test_images_dir"],
                pixel_reconstruction_samples=200,
                pixel_check_seed=123,
            )

        # Tamper with val.parquet reassigned_by_val_precedence -> COCO verification must catch it
        tampered_coco = tmp_path / "tampered_coco"
        shutil.copytree(out_dir, tampered_coco)
        val_pq = tampered_coco / "manifests" / "val.parquet"
        vtbl = pq.read_table(val_pq)
        flags = vtbl["reassigned_by_val_precedence"].to_pylist()
        flags[0] = not flags[0]
        cols = {c: vtbl[c] for c in vtbl.column_names}
        cols["reassigned_by_val_precedence"] = pa.array(flags, type=pa.bool_())
        pq.write_table(pa.Table.from_pydict(cols, schema=vtbl.schema), val_pq)

        with pytest.raises(DatasetIntegrityError, match="COCO mismatch"):
            audit_verified_dataset(
                tampered_coco,
                check_canonical_counts=False,
                verify_file_hashes=False,
                annotations_dir=src["annotations_dir"],
            )

    def test_aspect_ratio_pad_preserves_aspect_ratio_without_relative_scale(self) -> None:
        pad = AspectRatioPad(target_size=100, interpolation=Image.NEAREST)

        # Small 10x20 crop expands to 50x100 centered on 100x100 black canvas
        small = Image.new("RGB", (10, 20), color=(255, 128, 64))
        arr_small = np.array(pad(small))
        assert arr_small.shape == (100, 100, 3)
        nz_y, nz_x = np.where(arr_small.sum(axis=2) > 0)
        assert (nz_y.max() - nz_y.min() + 1) == 100
        assert (nz_x.max() - nz_x.min() + 1) == 50
        assert np.all(arr_small[:, 0] == 0)

        # Wide 200x100 crop downscales to 100x50 centered
        wide = Image.new("RGB", (200, 100), color=(100, 200, 50))
        arr_wide = np.array(pad(wide))
        nz_y2, nz_x2 = np.where(arr_wide.sum(axis=2) > 0)
        assert (nz_x2.max() - nz_x2.min() + 1) == 100
        assert (nz_y2.max() - nz_y2.min() + 1) == 50
        assert np.all(arr_wide[0, :] == 0)

        tf_train = make_train_transform(64, preprocessing_mode="aspect_ratio_pad")
        tf_eval = make_eval_transform(64, preprocessing_mode="aspect_ratio_pad")
        assert "AspectRatioPad" in [t.__class__.__name__ for t in tf_train.transforms]
        assert "AspectRatioPad" in [t.__class__.__name__ for t in tf_eval.transforms]


class TestM2RecipesCheckpointsAndRunner:
    def test_historical_recipes_inventory_and_unresolved_guard(self) -> None:
        inv = load_recipes_inventory()
        assert "recipes" in inv
        summaries = list_recipes()
        rids = {s["recipe_id"] for s in summaries}
        assert "custom_cnn_historical" in rids
        assert "enb5_historical" in rids
        assert "swin_b_historical" in rids
        assert "vit_b16_historical" in rids
        assert "dinov3_vitb16_historical" in rids
        assert "nigoki_eva02_default" in rids
        assert "phasedino_dinov3_vitl16_template" in rids

        cnn = get_recipe("custom_cnn_historical")
        assert cnn["config"]["optimizer"]["weight_decay"] == 0.01
        assert cnn["config"]["optimizer"]["wd_exclusion_policy"] == "none"
        assert cnn["config"]["scheduler"]["name"] == "reduce_on_plateau"
        assert cnn["config"]["augmentation"]["rot_deg"] == 5

        with pytest.raises(ValueError, match="unresolved"):
            get_recipe("resnet2_baseline_unresolved")
        with pytest.raises(ValueError, match="unresolved"):
            get_recipe("enb0_baseline_unresolved")

    def test_local_checkpoint_loader_and_probe_modes(self, tmp_path: Path) -> None:
        # Use vit_tiny_patch16_224 (no network download) to test ViT/SSL checkpoint loading + linear probe
        src_model, _ = create_model_with_info("vit_tiny_patch16_224", num_classes=1000, pretrained=False)
        ssl_sd = {f"backbone.{k}": v.clone() for k, v in src_model.state_dict().items()}
        ckpt_path = tmp_path / "phasedino_mock.pth"
        torch.save({"teacher": ssl_sd}, ckpt_path)

        # Full fine-tuning load
        model_full, info = create_model_with_info(
            "vit_tiny_patch16_224",
            num_classes=8,
            pretrained=False,
            pretrained_weights=ckpt_path,
            probe_mode="full",
        )
        assert info["checkpoint_load_info"]["selected_key"] == "teacher"
        assert len(info["checkpoint_load_info"]["dropped_head_keys"]) > 0
        assert all(p.requires_grad for p in model_full.parameters())

        # Linear probe freezes backbone, unfreezes head only, keeps backbone eval during train
        model_lin, _ = create_model_with_info(
            "vit_tiny_patch16_224",
            num_classes=8,
            pretrained=False,
            pretrained_weights=ckpt_path,
            probe_mode="linear",
        )
        trainable_names = [n for n, p in model_lin.named_parameters() if p.requires_grad]
        assert len(trainable_names) > 0
        assert all(n.startswith("head.") for n in trainable_names)
        set_train_mode_for_probe(model_lin, "linear")
        assert model_lin.head.training is True
        assert model_lin.blocks.training is False

        # Param groups work cleanly across ViT/DINOv3 LLRD & linear probe
        groups_lin = build_param_groups(
            model_lin,
            model_name="vit_large_patch16_dinov3.lvd1689m",
            base_lr=1e-3,
            weight_decay=0.05,
            pretrained=True,
            llrd_factor=0.85,
            probe_mode="linear",
        )
        assert len(groups_lin) == 1
        assert len(groups_lin[0]["params"]) == len(trainable_names)

        groups_llrd = build_param_groups(
            model_full,
            model_name="vit_large_patch16_dinov3.lvd1689m",
            base_lr=1e-4,
            weight_decay=0.05,
            pretrained=True,
            llrd_factor=0.85,
            llrd_family="dinov3",
            wd_exclusion_policy="dinov3",
            probe_mode="full",
        )
        assert len(groups_llrd) > 2

        # Mismatched backbone key must fail loudly
        bad_ckpt = tmp_path / "bad_ckpt.pth"
        torch.save({"teacher": {"backbone.unknown_layer.weight": torch.zeros(4, 4)}}, bad_ckpt)
        m_bad, _ = create_model_with_info("vit_tiny_patch16_224", num_classes=8, pretrained=False)
        with pytest.raises(RuntimeError, match="Backbone key mismatch"):
            load_local_pretrained_weights(m_bad, bad_ckpt, strict_backbone=True)

    def test_train_cli_smoke_on_verified_manifest_cpu(self, tmp_path: Path) -> None:
        src = _create_synthetic_livecell_source(tmp_path / "raw")
        data_root = tmp_path / "verified"
        build_verified_dataset(
            annotations_dir=src["annotations_dir"],
            train_val_images_dir=src["train_val_images_dir"],
            test_images_dir=src["test_images_dir"],
            output_dir=data_root,
            check_canonical_counts=False,
        )

        out_dir = tmp_path / "run_out"
        train_main([
            "--recipe", "custom_cnn_historical",
            "--phase", "both",
            "--data-root", str(data_root),
            "--output-dir", str(out_dir),
            "--img-size", "32",
            "--batch-size", "16",
            "--effective-batch-size", "16",
            "--epochs", "1",
            "--seeds", "42",
            "--data-fractions", "1.0",
            "--num-workers", "0",
            "--amp", "0",
            "--do-timing", "0",
        ])

        eval_jsons = list((out_dir / "reruns").rglob("eval_results.json"))
        assert len(eval_jsons) == 1
        run_dir = eval_jsons[0].parent
        assert (run_dir / "best_model.pth").is_file()
        assert (run_dir / "train_meta.json").is_file()
        assert (run_dir / "eval_results.json").is_file()
        assert (run_dir / "_RUN_COMPLETE.json").is_file()
        assert not (run_dir / "_RUN_LOCK.json").exists()
        assert list((out_dir / "reruns").glob("custom_cnn_results_*.csv"))

        train_meta = json.loads((run_dir / "train_meta.json").read_text())
        eval_res = json.loads((run_dir / "eval_results.json").read_text())
        assert train_meta["recipe_id"] == "custom_cnn_historical"
        assert train_meta["preprocessing_mode"] == "legacy_stretch"
        assert train_meta["scheduler"] == "reduce_on_plateau"
        assert train_meta["dataset_fingerprint"] == eval_res["eval_dataset_fingerprint"]

        # Verify eval also works with fixed_scale_pad (train p99) and aspect_ratio_pad
        for mode in ("fixed_scale_pad", "aspect_ratio_pad"):
            train_main([
                "--phase", "eval",
                "--model", "custom_cnn",
                "--run-dir", str(run_dir),
                "--data-root", str(data_root),
                "--output-dir", str(out_dir),
                "--methods", "scratch",
                "--seeds", "42",
                "--data-fractions", "1.0",
                "--img-size", "32",
                "--batch-size", "16",
                "--num-workers", "0",
                "--amp", "0",
                "--do-timing", "0",
                "--preprocessing-mode", mode,
            ])
            eval_after = json.loads((run_dir / "eval_results.json").read_text())
            assert eval_after["eval_preprocessing_mode"] == mode
