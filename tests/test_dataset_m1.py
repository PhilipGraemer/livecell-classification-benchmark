"""Synthetic integration and audit tests for Milestone M1 dataset pipeline."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image
from pycocotools import mask as maskUtils
from sklearn.model_selection import train_test_split

from livecell_classification.config import CELL_TYPES
from livecell_classification.data import (
    FixedScalePad,
    HDF5CellDataset,
    load_manifest_samples,
    make_eval_transform,
    make_train_transform,
    resolve_fixed_scale_pad_metadata,
)
from livecell_classification.dataset import (
    DatasetIntegrityError,
    audit_verified_dataset,
    build_verified_dataset,
    load_dataset_metadata,
    load_split_manifest,
    load_subset_manifest,
)


def _rect_poly(x: int, y: int, w: int, h: int) -> List[List[float]]:
    return [[float(x), float(y), float(x + w), float(y), float(x + w), float(y + h), float(x), float(y + h)]]


def _rect_rle(H: int, W: int, x: int, y: int, w: int, h: int, include_size: bool = True) -> Dict[str, Any]:
    m = np.zeros((H, W), dtype=np.uint8, order="F")
    m[y : y + h, x : x + w] = 1
    rle = maskUtils.encode(m)
    rle["counts"] = rle["counts"].decode("ascii")
    if not include_size:
        rle.pop("size", None)
    return rle


def _create_synthetic_livecell_source(
    root: Path,
    *,
    include_train_val_overlap: bool = True,
) -> Dict[str, Any]:
    """Create synthetic LIVECell-style COCO JSONs and TIFF source images (all 8 classes)."""
    ann_dir = root / "annotations"
    tv_dir = root / "images_train_val"
    test_dir = root / "images_test"
    ann_dir.mkdir(parents=True, exist_ok=True)
    tv_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    H, W = 128, 128
    train_images: List[Dict[str, Any]] = []
    val_images: List[Dict[str, Any]] = []
    test_images: List[Dict[str, Any]] = []

    train_anns: List[Dict[str, Any]] = []
    val_anns: List[Dict[str, Any]] = []
    test_anns: List[Dict[str, Any]] = []

    next_img_id = 1
    next_ann_id = 100

    # Ensure lexicographic test on A172 train image 0: ann_id 2 and 10 -> "..._ann_10.tif" < "..._ann_2.tif"
    for ct_idx, ct in enumerate(CELL_TYPES):
        # 2 train-only images per class, 5 annotations each = 10 train crops/class (80 total)
        for j in range(2):
            img_id = next_img_id
            next_img_id += 1
            fname = f"{ct}_Phase_A{j + 1}_00_00.tif"
            rel_fname = f"{ct}/{fname}" if ct_idx % 2 == 0 else fname
            # Mix grayscale ('L') and RGB TIFFs to verify .convert('RGB') parity.
            rng = np.random.default_rng(seed=ct_idx * 100 + j + 1)
            if j == 0:
                arr = rng.integers(20, 240, size=(H, W), dtype=np.uint8)
                im = Image.fromarray(arr, mode="L")
            else:
                arr = rng.integers(20, 240, size=(H, W, 3), dtype=np.uint8)
                im = Image.fromarray(arr, mode="RGB")
            img_out = tv_dir / rel_fname
            img_out.parent.mkdir(parents=True, exist_ok=True)
            im.save(img_out, format="TIFF")

            train_images.append({"id": img_id, "file_name": rel_fname, "height": H, "width": W})

            # Give A172 first train image explicit annotation IDs 2 and 10 to test lexicographic order.
            if ct == "A172" and j == 0:
                ann_ids_for_img = [2, 10, 11, 12, 13]
            else:
                ann_ids_for_img = []
                for _ in range(5):
                    ann_ids_for_img.append(next_ann_id)
                    next_ann_id += 1

            for k, aid in enumerate(ann_ids_for_img):
                x = 5 + k * 20
                y = 10 + (k % 2) * 25
                bw = 14 + (ct_idx % 3) * 4
                bh = 10 + (k % 3) * 6
                # Make one crop in Huh7 extra large to test fixed_scale_pad oversized handling.
                if ct == "Huh7" and j == 1 and k == 4:
                    x, y, bw, bh = 10, 10, 96, 80
                seg = (
                    _rect_rle(H, W, x, y, bw, bh, include_size=(k % 2 == 0))
                    if (ct_idx + k) % 3 == 0
                    else _rect_poly(x, y, bw, bh)
                )
                train_anns.append({
                    "id": aid,
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": [float(x), float(y), float(bw), float(bh)],
                    "segmentation": seg,
                    "area": float(bw * bh),
                    "iscrowd": 0,
                })

        # 1 val-only image per class, 2 annotations each
        val_img_id = next_img_id
        next_img_id += 1
        v_fname = f"{ct}_Phase_V1_00_00.tif"
        v_arr = np.random.default_rng(1000 + ct_idx).integers(30, 220, size=(H, W, 3), dtype=np.uint8)
        Image.fromarray(v_arr, mode="RGB").save(tv_dir / v_fname, format="TIFF")
        val_images.append({"id": val_img_id, "file_name": v_fname, "height": H, "width": W})
        for k in range(2):
            aid = next_ann_id
            next_ann_id += 1
            x, y, bw, bh = 10 + k * 30, 15, 18, 16
            val_anns.append({
                "id": aid,
                "image_id": val_img_id,
                "category_id": 1,
                "bbox": [float(x), float(y), float(bw), float(bh)],
                "segmentation": _rect_poly(x, y, bw, bh),
                "area": float(bw * bh),
                "iscrowd": 0,
            })

        # 1 test image per class, 2 annotations each
        test_img_id = next_img_id
        next_img_id += 1
        t_fname = f"{ct}_Phase_T1_00_00.tif"
        t_arr = np.random.default_rng(2000 + ct_idx).integers(30, 220, size=(H, W, 3), dtype=np.uint8)
        Image.fromarray(t_arr, mode="RGB").save(test_dir / t_fname, format="TIFF")
        test_images.append({"id": test_img_id, "file_name": t_fname, "height": H, "width": W})
        for k in range(2):
            aid = next_ann_id
            next_ann_id += 1
            x, y, bw, bh = 12 + k * 32, 20, 20, 14
            test_anns.append({
                "id": aid,
                "image_id": test_img_id,
                "category_id": 1,
                "bbox": [float(x), float(y), float(bw), float(bh)],
                "segmentation": _rect_poly(x, y, bw, bh),
                "area": float(bw * bh),
                "iscrowd": 0,
            })

    reassigned_expected = 0
    overlap_fname = "BT474_Phase_SHARED_00_00.tif"
    if include_train_val_overlap:
        # Shared image present in BOTH train and val COCO JSONs with annotations in both.
        # Validation precedence must assign ALL annotations on this image to 'val'.
        shared_arr = np.random.default_rng(9999).integers(40, 210, size=(H, W, 3), dtype=np.uint8)
        Image.fromarray(shared_arr, mode="RGB").save(tv_dir / overlap_fname, format="TIFF")

        shared_train_img_id = next_img_id
        shared_val_img_id = next_img_id + 1
        next_img_id += 2
        train_images.append({"id": shared_train_img_id, "file_name": overlap_fname, "height": H, "width": W})
        val_images.append({"id": shared_val_img_id, "file_name": f"BT474/{overlap_fname}", "height": H, "width": W})

        # Save a copy under BT474/ too or ensure ImageIndex resolves exact path; test exact path:
        (tv_dir / "BT474").mkdir(exist_ok=True)
        # Note: Keep a single canonical file at tv_dir/overlap_fname unless testing subfolder,
        # so use basename-identical coco_file_name to avoid two files with same basename.
        val_images[-1]["file_name"] = overlap_fname

        for k in range(3):
            aid = next_ann_id
            next_ann_id += 1
            train_anns.append({
                "id": aid,
                "image_id": shared_train_img_id,
                "category_id": 1,
                "bbox": [float(8 + k * 25), 40.0, 16.0, 16.0],
                "segmentation": _rect_poly(8 + k * 25, 40, 16, 16),
                "area": 256.0,
                "iscrowd": 0,
            })
            reassigned_expected += 1

        val_aid = next_ann_id
        next_ann_id += 1
        val_anns.append({
            "id": val_aid,
            "image_id": shared_val_img_id,
            "category_id": 1,
            "bbox": [90.0, 40.0, 16.0, 16.0],
            "segmentation": _rect_poly(90, 40, 16, 16),
            "area": 256.0,
            "iscrowd": 0,
        })

    for name, imgs, anns in [
        ("livecell_coco_train.json", train_images, train_anns),
        ("livecell_coco_val.json", val_images, val_anns),
        ("livecell_coco_test.json", test_images, test_anns),
    ]:
        with (ann_dir / name).open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "images": imgs,
                    "annotations": anns,
                    "categories": [{"id": 1, "name": "cell"}],
                },
                f,
            )

    return {
        "annotations_dir": ann_dir,
        "train_val_images_dir": tv_dir,
        "test_images_dir": test_dir,
        "reassigned_expected": reassigned_expected,
        "overlap_fname": overlap_fname,
    }


def _reference_legacy_crop(img_path: Path, seg: Any, bbox: List[float]) -> np.ndarray:
    """Direct reproduction of ordernew.py pixel extraction logic."""
    image_np = np.array(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    H, W = image_np.shape[:2]
    if isinstance(seg, dict):
        rle = dict(seg)
        if "size" not in rle:
            rle["size"] = [H, W]
        mask = maskUtils.decode(rle)
    else:
        rle = maskUtils.frPyObjects(seg, H, W)
        mask = maskUtils.decode(rle)
    mask = (np.any(mask, axis=2) if mask.ndim == 3 else mask).astype(np.uint8)
    x, y, w, h = map(int, bbox)
    crop_mask = mask[y : y + h, x : x + w]
    crop_rgb = image_np[y : y + h, x : x + w].copy()
    crop_rgb[crop_mask == 0] = 0
    return crop_rgb


class TestBuildAndAudit:
    def test_end_to_end_build_val_precedence_and_audit(self, tmp_path: Path) -> None:
        src = _create_synthetic_livecell_source(tmp_path / "raw")
        out_dir = tmp_path / "verified"

        meta = build_verified_dataset(
            annotations_dir=src["annotations_dir"],
            train_val_images_dir=src["train_val_images_dir"],
            test_images_dir=src["test_images_dir"],
            output_dir=out_dir,
            check_canonical_counts=False,
            subset_fractions=[0.1],
            subset_seed=123,
        )

        assert meta["audit_passed"] is True
        assert meta["overlap_resolution"]["shared_train_val_source_images"] == [src["overlap_fname"]]
        assert meta["overlap_resolution"]["reassigned_train_annotations_to_val"] == 3

        # 24 HDF5 files + 3 Parquet manifests + dataset_manifest.json
        for part in ("train", "val", "test"):
            assert (out_dir / "manifests" / f"{part}.parquet").is_file()
            for ct in CELL_TYPES:
                assert (out_dir / "hdf5" / part / f"{ct}.h5").is_file()
        assert (out_dir / "dataset_manifest.json").is_file()

        # Verify shared image annotations went exclusively to val and train has zero overlap
        train_tbl = load_split_manifest(out_dir, "train")
        val_tbl = load_split_manifest(out_dir, "val")
        test_tbl = load_split_manifest(out_dir, "test")

        train_imgs = set(train_tbl["source_image"].to_pylist())
        val_imgs = set(val_tbl["source_image"].to_pylist())
        test_imgs = set(test_tbl["source_image"].to_pylist())
        assert not (train_imgs & val_imgs)
        assert not (train_imgs & test_imgs)
        assert not (val_imgs & test_imgs)
        assert src["overlap_fname"] in val_imgs

        # Check provenance flags on reassigned rows in val
        val_reassigned = [
            (src_img, coco_sp, flag)
            for src_img, coco_sp, flag in zip(
                val_tbl["source_image"].to_pylist(),
                val_tbl["source_coco_split"].to_pylist(),
                val_tbl["reassigned_by_val_precedence"].to_pylist(),
            )
            if src_img == src["overlap_fname"]
        ]
        assert len(val_reassigned) == 4  # 3 from train.json + 1 from val.json
        assert sum(1 for _, sp, fl in val_reassigned if sp == "train" and fl is True) == 3
        assert sum(1 for _, sp, fl in val_reassigned if sp == "val" and fl is False) == 1

        # Verify lexicographic ordering: A172_Phase_A1_00_00_ann_10.tif precedes ..._ann_2.tif
        a172_train_fnames = [
            fn for fn, ct in zip(train_tbl["crop_filename"].to_pylist(), train_tbl["cell_type"].to_pylist())
            if ct == "A172" and "Phase_A1" in fn
        ]
        assert a172_train_fnames == sorted(a172_train_fnames)
        assert a172_train_fnames.index("A172/A172_Phase_A1_00_00_ann_10.tif") < a172_train_fnames.index(
            "A172/A172_Phase_A1_00_00_ann_2.tif"
        )

        # Verify pixel parity against reference ordernew.py logic
        with (src["annotations_dir"] / "livecell_coco_train.json").open() as f:
            coco_train = json.load(f)
        img_id_to_fn = {im["id"]: im["file_name"] for im in coco_train["images"]}
        ann_by_id = {a["id"]: a for a in coco_train["annotations"]}

        with h5py.File(out_dir / "hdf5" / "train" / "A172.h5", "r") as hf:
            for i in range(hf["images"].shape[0]):
                aid = int(hf["annotation_ids"][i])
                ann = ann_by_id[aid]
                src_path = src["train_val_images_dir"] / img_id_to_fn[ann["image_id"]]
                ref_rgb = _reference_legacy_crop(src_path, ann["segmentation"], ann["bbox"])
                got_rgb = hf["images"][i].reshape(hf["shapes"][i])
                assert np.array_equal(got_rgb, ref_rgb)

        # Verify subset matches exact sklearn stratified split with seed=123
        sub_meta = meta["subsets"][0]
        sub_tbl = load_subset_manifest(out_dir / sub_meta["parquet_relpath"])
        train_cids = train_tbl["class_id"].to_pylist()
        expected_idx, _ = train_test_split(
            range(len(train_cids)),
            train_size=int(len(train_cids) * 0.1),
            random_state=123,
            stratify=train_cids,
        )
        assert sub_tbl["train_row_index"].to_pylist() == list(expected_idx)

        # Verify ManifestHDF5Dataset loads crops cleanly
        split_data = load_manifest_samples(out_dir, "train", data_fraction=0.1, subset_seed=123)
        assert split_data.sample_ids == sub_tbl["sample_id"].to_pylist()
        ds = HDF5CellDataset(split_data.samples, transform=make_eval_transform(64))
        x, y = ds[0]
        assert tuple(x.shape) == (3, 64, 64)
        assert 0 <= y < 8
        ds.close()

    def test_determinism_and_path_independence(self, tmp_path: Path) -> None:
        src = _create_synthetic_livecell_source(tmp_path / "raw")
        dir_a = tmp_path / "build_alpha"
        dir_b = tmp_path / "nested" / "build_beta"

        meta_a = build_verified_dataset(
            annotations_dir=src["annotations_dir"],
            train_val_images_dir=src["train_val_images_dir"],
            test_images_dir=src["test_images_dir"],
            output_dir=dir_a,
            check_canonical_counts=False,
            subset_fractions=[0.1],
            subset_seed=123,
        )
        meta_b = build_verified_dataset(
            annotations_dir=src["annotations_dir"],
            train_val_images_dir=src["train_val_images_dir"],
            test_images_dir=src["test_images_dir"],
            output_dir=dir_b,
            check_canonical_counts=False,
            subset_fractions=[0.1],
            subset_seed=123,
        )

        assert meta_a["split_fingerprints"] == meta_b["split_fingerprints"]
        assert meta_a["dataset_fingerprint"] == meta_b["dataset_fingerprint"]
        assert meta_a["subsets"][0]["subset_fingerprint"] == meta_b["subsets"][0]["subset_fingerprint"]

        # Refuses overwrite unless overwrite=True
        with pytest.raises(FileExistsError):
            build_verified_dataset(
                annotations_dir=src["annotations_dir"],
                train_val_images_dir=src["train_val_images_dir"],
                test_images_dir=src["test_images_dir"],
                output_dir=dir_a,
                check_canonical_counts=False,
            )


class TestFailureModesAndTampering:
    def test_canonical_count_mismatch_fails(self, tmp_path: Path) -> None:
        src = _create_synthetic_livecell_source(tmp_path / "raw")
        with pytest.raises(DatasetIntegrityError, match="Canonical LIVECell count verification failed"):
            build_verified_dataset(
                annotations_dir=src["annotations_dir"],
                train_val_images_dir=src["train_val_images_dir"],
                test_images_dir=src["test_images_dir"],
                output_dir=tmp_path / "out",
                check_canonical_counts=True,
            )

    def test_test_train_overlap_fails(self, tmp_path: Path) -> None:
        src = _create_synthetic_livecell_source(tmp_path / "raw")
        test_json = src["annotations_dir"] / "livecell_coco_test.json"
        train_json = src["annotations_dir"] / "livecell_coco_train.json"
        with test_json.open() as f:
            test_coco = json.load(f)
        with train_json.open() as f:
            train_coco = json.load(f)
        # Copy a train source image name into test images
        test_coco["images"][0]["file_name"] = train_coco["images"][0]["file_name"]
        with test_json.open("w") as f:
            json.dump(test_coco, f)

        with pytest.raises(DatasetIntegrityError, match="involving the test partition"):
            build_verified_dataset(
                annotations_dir=src["annotations_dir"],
                train_val_images_dir=src["train_val_images_dir"],
                test_images_dir=src["test_images_dir"],
                output_dir=tmp_path / "out",
                check_canonical_counts=False,
            )

    def test_duplicate_annotation_id_fails(self, tmp_path: Path) -> None:
        src = _create_synthetic_livecell_source(tmp_path / "raw")
        val_json = src["annotations_dir"] / "livecell_coco_val.json"
        train_json = src["annotations_dir"] / "livecell_coco_train.json"
        with val_json.open() as f:
            val_coco = json.load(f)
        with train_json.open() as f:
            train_coco = json.load(f)
        val_coco["annotations"][0]["id"] = train_coco["annotations"][0]["id"]
        with val_json.open("w") as f:
            json.dump(val_coco, f)

        with pytest.raises(DatasetIntegrityError, match="Duplicate annotation_id"):
            build_verified_dataset(
                annotations_dir=src["annotations_dir"],
                train_val_images_dir=src["train_val_images_dir"],
                test_images_dir=src["test_images_dir"],
                output_dir=tmp_path / "out",
                check_canonical_counts=False,
            )

    def test_missing_source_image_fails(self, tmp_path: Path) -> None:
        src = _create_synthetic_livecell_source(tmp_path / "raw")
        missing_target = next(src["test_images_dir"].glob("*.tif"))
        missing_target.unlink()

        with pytest.raises(DatasetIntegrityError, match="Missing source image"):
            build_verified_dataset(
                annotations_dir=src["annotations_dir"],
                train_val_images_dir=src["train_val_images_dir"],
                test_images_dir=src["test_images_dir"],
                output_dir=tmp_path / "out",
                check_canonical_counts=False,
            )

    def test_invalid_bbox_and_empty_mask_fail(self, tmp_path: Path) -> None:
        src = _create_synthetic_livecell_source(tmp_path / "raw")
        train_json = src["annotations_dir"] / "livecell_coco_train.json"
        with train_json.open() as f:
            train_coco = json.load(f)

        # Case 1: zero-width bbox
        bad_coco = json.loads(json.dumps(train_coco))
        bad_coco["annotations"][0]["bbox"][2] = 0.0
        with train_json.open("w") as f:
            json.dump(bad_coco, f)

        with pytest.raises(DatasetIntegrityError, match="Invalid integer bbox"):
            build_verified_dataset(
                annotations_dir=src["annotations_dir"],
                train_val_images_dir=src["train_val_images_dir"],
                test_images_dir=src["test_images_dir"],
                output_dir=tmp_path / "out_bbox",
                check_canonical_counts=False,
            )

        # Case 2: segmentation outside bbox -> empty mask inside crop
        empty_coco = json.loads(json.dumps(train_coco))
        empty_coco["annotations"][0]["bbox"] = [90.0, 90.0, 12.0, 12.0]
        empty_coco["annotations"][0]["segmentation"] = _rect_poly(10, 10, 10, 10)
        with train_json.open("w") as f:
            json.dump(empty_coco, f)

        with pytest.raises(DatasetIntegrityError, match="Empty segmentation mask"):
            build_verified_dataset(
                annotations_dir=src["annotations_dir"],
                train_val_images_dir=src["train_val_images_dir"],
                test_images_dir=src["test_images_dir"],
                output_dir=tmp_path / "out_mask",
                check_canonical_counts=False,
            )

    def test_audit_detects_manifest_or_hdf5_tampering(self, tmp_path: Path) -> None:
        src = _create_synthetic_livecell_source(tmp_path / "raw")
        out_dir = tmp_path / "verified"
        build_verified_dataset(
            annotations_dir=src["annotations_dir"],
            train_val_images_dir=src["train_val_images_dir"],
            test_images_dir=src["test_images_dir"],
            output_dir=out_dir,
            check_canonical_counts=False,
        )

        # Tamper with val.parquet (introduce source image overlap with train, even if skipping hashes)
        tampered = tmp_path / "tampered"
        shutil.copytree(out_dir, tampered)
        val_pq = tampered / "manifests" / "val.parquet"
        tbl = pq.read_table(val_pq)
        train_first_src = pq.read_table(tampered / "manifests" / "train.parquet")["source_image"].to_pylist()[0]
        srcs = tbl["source_image"].to_pylist()
        srcs[0] = train_first_src
        cols = {name: tbl[name] for name in tbl.column_names}
        cols["source_image"] = pa.array(srcs, type=pa.string())
        pq.write_table(pa.Table.from_pydict(cols, schema=tbl.schema), val_pq)

        with pytest.raises(DatasetIntegrityError):
            audit_verified_dataset(
                tampered,
                check_canonical_counts=False,
                verify_file_hashes=False,
            )


class TestPreprocessingModes:
    def test_legacy_stretch_is_default_and_unchanged(self) -> None:
        img = Image.new("RGB", (20, 60), color=(200, 100, 50))
        tf_default = make_eval_transform(img_size=32)
        tf_explicit = make_eval_transform(img_size=32, preprocessing_mode="legacy_stretch")
        t1 = tf_default(img)
        t2 = tf_explicit(img)
        assert t1.shape == (3, 32, 32)
        assert np.allclose(t1.numpy(), t2.numpy())

        tf_train = make_train_transform(img_size=32)
        assert "Resize" in [t.__class__.__name__ for t in tf_train.transforms]

    def test_fixed_scale_pad_preserves_aspect_ratio_and_downscales_oversized(self, tmp_path: Path) -> None:
        src = _create_synthetic_livecell_source(tmp_path / "raw")
        out_dir = tmp_path / "verified"
        build_verified_dataset(
            annotations_dir=src["annotations_dir"],
            train_val_images_dir=src["train_val_images_dir"],
            test_images_dir=src["test_images_dir"],
            output_dir=out_dir,
            check_canonical_counts=False,
        )

        # Test train-split-only p99 resolution and oversized exception tracking
        fsp_meta = resolve_fixed_scale_pad_metadata(out_dir, target_size=64, ref_canvas_size=None)
        assert fsp_meta["ref_source"] == "train_split_p99_max_side"
        assert fsp_meta["ref_canvas_size"] > 0
        assert fsp_meta["by_partition"]["train"]["count"] >= 1

        # Test explicit reference size: small crop is scaled isotropically and black-padded
        pad_tf = FixedScalePad(target_size=100, ref_canvas_size=50.0, interpolation=Image.NEAREST)
        small = Image.new("RGB", (10, 20), color=(255, 255, 255))
        out_small = pad_tf(small)
        arr_small = np.array(out_small)
        assert arr_small.shape == (100, 100, 3)
        # Scale = 100 / 50 = 2.0 -> 20x40 centered on 100x100 canvas
        non_black_y, non_black_x = np.where(arr_small.sum(axis=2) > 0)
        assert (non_black_y.max() - non_black_y.min() + 1) == 40
        assert (non_black_x.max() - non_black_x.min() + 1) == 20
        # Border must be black padded
        assert np.all(arr_small[0, :] == 0)
        assert np.all(arr_small[:, 0] == 0)

        # Oversized crop (200x100 > ref 50) must be downscaled to fit (100x50), NOT cropped
        oversized = Image.new("RGB", (200, 100), color=(128, 64, 32))
        out_big = pad_tf(oversized)
        arr_big = np.array(out_big)
        assert arr_big.shape == (100, 100, 3)
        nz_y, nz_x = np.where(arr_big.sum(axis=2) > 0)
        assert (nz_x.max() - nz_x.min() + 1) == 100
        assert (nz_y.max() - nz_y.min() + 1) == 50

        # Transform builder rejects fixed_scale_pad without ref_canvas_size
        with pytest.raises(ValueError, match="ref_canvas_size"):
            make_eval_transform(img_size=64, preprocessing_mode="fixed_scale_pad")

        tf_fsp = make_train_transform(
            img_size=64, preprocessing_mode="fixed_scale_pad", ref_canvas_size=40.0
        )
        assert "FixedScalePad" in [t.__class__.__name__ for t in tf_fsp.transforms]


class TestCLIsAndParity:
    def test_build_audit_and_parity_clis(self, tmp_path: Path) -> None:
        src = _create_synthetic_livecell_source(tmp_path / "raw")
        out_dir = tmp_path / "verified"
        repo_root = Path(__file__).resolve().parent.parent

        build_cmd = [
            sys.executable,
            str(repo_root / "scripts" / "build_dataset.py"),
            "--annotations-dir", str(src["annotations_dir"]),
            "--train-val-images-dir", str(src["train_val_images_dir"]),
            "--test-images-dir", str(src["test_images_dir"]),
            "--output-dir", str(out_dir),
            "--no-check-canonical-counts",
            "--write-fixed-scale-pad-meta",
        ]
        res_build = subprocess.run(build_cmd, capture_output=True, text=True)
        assert res_build.returncode == 0, res_build.stderr
        assert (out_dir / "manifests" / "fixed_scale_pad_t224.json").is_file()

        audit_report = tmp_path / "audit_report.json"
        audit_cmd = [
            sys.executable,
            str(repo_root / "scripts" / "audit_dataset.py"),
            "--data-root", str(out_dir),
            "--no-check-canonical-counts",
            "--report-out", str(audit_report),
        ]
        res_audit = subprocess.run(audit_cmd, capture_output=True, text=True)
        assert res_audit.returncode == 0, res_audit.stderr
        assert json.loads(audit_report.read_text())["passed"] is True

        # Build synthetic historical Huh7.h5 (train+val lexicographic) & Huh7_test.h5
        hist_dir = tmp_path / "hist_cells"
        hist_dir.mkdir(parents=True, exist_ok=True)
        train_tbl = load_split_manifest(out_dir, "train")
        val_tbl = load_split_manifest(out_dir, "val")

        combined_huh7: List[Tuple[str, np.ndarray, Tuple[int, int, int]]] = []
        for tbl in (train_tbl, val_tbl):
            for ct, fn, rel, idx in zip(
                tbl["cell_type"].to_pylist(),
                tbl["crop_filename"].to_pylist(),
                tbl["hdf5_relpath"].to_pylist(),
                tbl["h5_index"].to_pylist(),
            ):
                if ct == "Huh7":
                    with h5py.File(out_dir / rel, "r") as hf:
                        combined_huh7.append((fn, hf["images"][idx], tuple(hf["shapes"][idx])))
        combined_huh7.sort(key=lambda x: x[0])

        with h5py.File(hist_dir / "Huh7.h5", "w") as hf_h:
            n = len(combined_huh7)
            d_img = hf_h.create_dataset("images", (n,), dtype=h5py.vlen_dtype(np.uint8))
            d_sh = hf_h.create_dataset("shapes", (n, 3), dtype=np.int32)
            for i, (_, pix, sh) in enumerate(combined_huh7):
                d_img[i] = pix
                d_sh[i, :] = sh

        shutil.copyfile(out_dir / "hdf5" / "test" / "Huh7.h5", hist_dir / "Huh7_test.h5")

        parity_report = tmp_path / "parity.json"
        parity_cmd = [
            sys.executable,
            str(repo_root / "scripts" / "verify_historical_parity.py"),
            "--verified-dir", str(out_dir),
            "--historical-cells-dir", str(hist_dir),
            "--classes", "Huh7",
            "--test-classes", "Huh7",
            "--check-multiset-classes", "Huh7",
            "--report-out", str(parity_report),
        ]
        res_parity = subprocess.run(parity_cmd, capture_output=True, text=True)
        assert res_parity.returncode == 0, res_parity.stderr
        rep = json.loads(parity_report.read_text())
        assert rep["passed"] is True

        # Mutate 1 pixel in historical Huh7.h5 -> parity script must fail loudly!
        with h5py.File(hist_dir / "Huh7.h5", "r+") as hf_h:
            arr = hf_h["images"][0].copy()
            arr[0] = (int(arr[0]) + 1) % 256
            hf_h["images"][0] = arr

        res_parity_fail = subprocess.run(parity_cmd, capture_output=True, text=True)
        assert res_parity_fail.returncode != 0
