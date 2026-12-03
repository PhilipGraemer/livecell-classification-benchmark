"""Independent read-only audit verification for a built LIVECell dataset.

Verifies source-image separation, annotation and sample-ID uniqueness,
lexicographic canonical ordering, file checksums, manifest-to-HDF5
correspondence, pixel array validity, and persisted reduced-data subsets.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import h5py
import numpy as np
import pyarrow.parquet as pq

from livecell_classification.config import (
    CANONICAL_EXPECTED_COUNTS,
    CELL_TYPES,
    DATASET_SCHEMA_VERSION,
    PARTITIONS,
)
from livecell_classification.dataset.builder import (
    ImageIndex,
    _BoundedImageCache,
    extract_masked_crop,
)
from livecell_classification.dataset.coco_splits import (
    AnnotationRecord,
    DatasetIntegrityError,
    load_and_partition_coco,
)
from livecell_classification.dataset.manifest import (
    assert_dataset_complete,
    compute_dataset_fingerprint,
    compute_split_fingerprint,
    compute_subset_fingerprint,
    load_dataset_metadata,
    load_split_manifest,
    select_stratified_subset_indices,
    sha256_file,
)


def _decode_str_array(values: np.ndarray) -> List[str]:
    out: List[str] = []
    for v in values:
        if isinstance(v, (bytes, np.bytes_)):
            out.append(v.decode("utf-8"))
        else:
            out.append(str(v))
    return out


def audit_verified_dataset(
    data_root: str | Path,
    *,
    check_canonical_counts: bool = True,
    verify_file_hashes: bool = True,
    verify_pixel_shapes: bool = True,
    max_pixel_checks_per_file: Optional[int] = None,
    annotations_dir: Optional[str | Path] = None,
    train_json: str = "livecell_coco_train.json",
    val_json: str = "livecell_coco_val.json",
    test_json: str = "livecell_coco_test.json",
    train_val_images_dir: Optional[str | Path] = None,
    test_images_dir: Optional[str | Path] = None,
    pixel_reconstruction_samples: int = 0,
    pixel_check_seed: int = 123,
) -> Dict[str, Any]:
    """Independently audit a verified dataset directory on disk (read-only).

    When ``annotations_dir`` is provided, re-parses the raw COCO JSON files and
    independently verifies sample identities, ordering, source images, and
    partition assignments against the original annotations.
    When ``pixel_reconstruction_samples > 0``, also reconstructs a deterministic
    random sample of crops from source TIFF images and verifies exact pixel
    and bounding-box parity against the stored HDF5 datasets.

    Raises :class:`DatasetIntegrityError` if any verification check fails.
    """
    root = Path(data_root)
    errors: List[str] = []

    assert_dataset_complete(root)

    meta = load_dataset_metadata(root)
    if meta.get("schema_version") != DATASET_SCHEMA_VERSION:
        errors.append(
            f"Unexpected schema_version={meta.get('schema_version')!r}, "
            f"expected {DATASET_SCHEMA_VERSION!r}"
        )
    if meta.get("cell_types") != CELL_TYPES:
        errors.append(
            f"Cell types mismatch: got {meta.get('cell_types')}, expected {CELL_TYPES}"
        )

    # 1. File existence & optional SHA-256 verification.
    expected_files: List[str] = [f"manifests/{p}.parquet" for p in PARTITIONS] + [
        f"hdf5/{p}/{ct}.h5" for p in PARTITIONS for ct in CELL_TYPES
    ]
    recorded_hashes = meta.get("file_sha256", {})
    for rel in expected_files:
        fp = root / rel
        if not fp.is_file():
            errors.append(f"Missing expected dataset file: {fp}")
            continue
        if verify_file_hashes:
            expected_sha = recorded_hashes.get(rel)
            if not expected_sha:
                errors.append(f"Missing recorded SHA-256 in dataset_manifest.json for {rel}")
            else:
                actual_sha = sha256_file(fp)
                if actual_sha != expected_sha:
                    errors.append(
                        f"SHA-256 mismatch for {rel}: actual={actual_sha}, expected={expected_sha}"
                    )

    if errors:
        raise DatasetIntegrityError("Dataset audit failed:\n  - " + "\n  - ".join(errors))

    # 2. Load Parquet manifests and verify splits, disjointness, uniqueness, ordering, fingerprints.
    tables = {part: load_split_manifest(root, part) for part in PARTITIONS}

    source_images_by_part: Dict[str, Set[str]] = {}
    global_sample_ids: Set[str] = set()
    global_crop_filenames: Set[str] = set()
    global_ann_ids: Set[int] = set()
    computed_split_fps: Dict[str, str] = {}
    actual_crop_counts: Dict[str, int] = {}
    actual_image_counts: Dict[str, int] = {}

    # Group expected Parquet row slices by hdf5_relpath for HDF5 correspondence check.
    expected_by_h5: Dict[str, Dict[str, List[Any]]] = {}

    for part in PARTITIONS:
        tbl = tables[part]
        n_rows = tbl.num_rows
        actual_crop_counts[part] = n_rows

        sample_ids = tbl["sample_id"].to_pylist()
        crop_fnames = tbl["crop_filename"].to_pylist()
        relpaths = tbl["hdf5_relpath"].to_pylist()
        h5_indices = tbl["h5_index"].to_pylist()
        partitions_col = tbl["partition"].to_pylist()
        coco_splits = tbl["source_coco_split"].to_pylist()
        class_ids = tbl["class_id"].to_pylist()
        cell_types_col = tbl["cell_type"].to_pylist()
        source_images = tbl["source_image"].to_pylist()
        image_ids = tbl["image_id"].to_pylist()
        ann_ids = tbl["annotation_id"].to_pylist()
        heights = tbl["crop_height"].to_pylist()
        widths = tbl["crop_width"].to_pylist()
        y0s = tbl["bbox_y0"].to_pylist()
        x0s = tbl["bbox_x0"].to_pylist()
        y1s = tbl["bbox_y1"].to_pylist()
        x1s = tbl["bbox_x1"].to_pylist()

        source_images_by_part[part] = set(source_images)
        actual_image_counts[part] = len(source_images_by_part[part])

        prev_class_id = -1
        prev_crop_fname_in_class = ""
        for i in range(n_rows):
            if partitions_col[i] != part:
                errors.append(
                    f"{part}.parquet row {i} has partition={partitions_col[i]!r}"
                )
                break
            cid = class_ids[i]
            cf = crop_fnames[i]
            if cid < prev_class_id:
                errors.append(
                    f"{part}.parquet row {i} violates class_id ordering ({cid} < {prev_class_id})"
                )
                break
            if cid > prev_class_id:
                prev_class_id = cid
                prev_crop_fname_in_class = cf
            else:
                if cf <= prev_crop_fname_in_class:
                    errors.append(
                        f"{part}.parquet row {i} violates lexicographic crop_filename order: "
                        f"{cf!r} <= {prev_crop_fname_in_class!r}"
                    )
                    break
                prev_crop_fname_in_class = cf

            if cell_types_col[i] != CELL_TYPES[cid]:
                errors.append(
                    f"{part}.parquet row {i}: cell_type={cell_types_col[i]!r} != CELL_TYPES[{cid}]"
                )
                break

            sid = sample_ids[i]
            aid = ann_ids[i]
            if sid in global_sample_ids:
                errors.append(f"Duplicate sample_id={sid!r} in {part}.parquet row {i}")
                break
            if cf in global_crop_filenames:
                errors.append(f"Duplicate crop_filename={cf!r} in {part}.parquet row {i}")
                break
            if aid in global_ann_ids:
                errors.append(f"Duplicate annotation_id={aid} in {part}.parquet row {i}")
                break
            global_sample_ids.add(sid)
            global_crop_filenames.add(cf)
            global_ann_ids.add(aid)

            rel = relpaths[i]
            bucket = expected_by_h5.setdefault(
                rel,
                {
                    "h5_index": [],
                    "sample_id": [],
                    "crop_filename": [],
                    "source_image": [],
                    "image_id": [],
                    "annotation_id": [],
                    "class_id": [],
                    "partition": [],
                    "source_coco_split": [],
                    "height": [],
                    "width": [],
                    "y0": [],
                    "x0": [],
                    "y1": [],
                    "x1": [],
                },
            )
            bucket["h5_index"].append(h5_indices[i])
            bucket["sample_id"].append(sid)
            bucket["crop_filename"].append(cf)
            bucket["source_image"].append(source_images[i])
            bucket["image_id"].append(image_ids[i])
            bucket["annotation_id"].append(aid)
            bucket["class_id"].append(cid)
            bucket["partition"].append(partitions_col[i])
            bucket["source_coco_split"].append(coco_splits[i])
            bucket["height"].append(heights[i])
            bucket["width"].append(widths[i])
            bucket["y0"].append(y0s[i])
            bucket["x0"].append(x0s[i])
            bucket["y1"].append(y1s[i])
            bucket["x1"].append(x1s[i])

        computed_split_fps[part] = compute_split_fingerprint(tbl)
        recorded_fp = meta.get("split_fingerprints", {}).get(part)
        if computed_split_fps[part] != recorded_fp:
            errors.append(
                f"Split fingerprint mismatch for {part}: "
                f"computed={computed_split_fps[part]}, recorded={recorded_fp}"
            )

    computed_ds_fp = compute_dataset_fingerprint(computed_split_fps)
    if computed_ds_fp != meta.get("dataset_fingerprint"):
        errors.append(
            f"Dataset fingerprint mismatch: computed={computed_ds_fp}, "
            f"recorded={meta.get('dataset_fingerprint')}"
        )

    # 3. Source-image disjointness across all pairs of partitions.
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sorted(source_images_by_part[a] & source_images_by_part[b])
        if overlap:
            errors.append(
                f"Source-image leakage between {a} and {b}: "
                f"{len(overlap)} shared images ({overlap[:5]})"
            )

    # 4. Count checks against metadata and canonical specification.
    recorded_counts = meta.get("counts", {})
    for part in PARTITIONS:
        rec_crops = recorded_counts.get("crops", {}).get(part)
        if rec_crops != actual_crop_counts[part]:
            errors.append(
                f"Manifest crop count mismatch for {part}: "
                f"parquet={actual_crop_counts[part]}, metadata={rec_crops}"
            )
        # Note: if an image had 0 annotations, metadata image count could >= assigned crop image count,
        # so check canonical against recorded metadata AND ensure no partition exceeds expected.
        if check_canonical_counts:
            exp_crops = CANONICAL_EXPECTED_COUNTS[part]["crops"]
            exp_imgs = CANONICAL_EXPECTED_COUNTS[part]["images"]
            if actual_crop_counts[part] != exp_crops:
                errors.append(
                    f"Canonical crop count mismatch for {part}: "
                    f"actual={actual_crop_counts[part]}, expected={exp_crops}"
                )
            if recorded_counts.get("source_images", {}).get(part) != exp_imgs:
                errors.append(
                    f"Canonical source image count mismatch for {part}: "
                    f"metadata={recorded_counts.get('source_images', {}).get(part)}, expected={exp_imgs}"
                )

    # 5. HDF5 <-> Parquet correspondence & pixel validity.
    for part in PARTITIONS:
        for ct in CELL_TYPES:
            rel = f"hdf5/{part}/{ct}.h5"
            h5_path = root / rel
            exp = expected_by_h5.get(rel)
            exp_n = len(exp["sample_id"]) if exp else 0

            with h5py.File(h5_path, "r") as hf:
                actual_n = int(hf["images"].shape[0])
                if actual_n != exp_n:
                    errors.append(
                        f"HDF5 sample count mismatch in {rel}: h5={actual_n}, manifest={exp_n}"
                    )
                    continue
                if actual_n == 0:
                    continue

                if exp["h5_index"] != list(range(actual_n)):
                    errors.append(f"Non-contiguous h5_index in manifest for {rel}")
                    continue

                h5_sids = _decode_str_array(hf["sample_ids"][:])
                h5_fnames = _decode_str_array(hf["filenames"][:])
                h5_srcs = _decode_str_array(hf["source_images"][:])
                h5_parts = _decode_str_array(hf["partitions"][:])
                h5_coco_splits = _decode_str_array(hf["source_coco_splits"][:])
                h5_img_ids = hf["image_ids"][:].tolist()
                h5_ann_ids = hf["annotation_ids"][:].tolist()
                h5_cls_ids = hf["class_ids"][:].tolist()
                h5_shapes = hf["shapes"][:]
                h5_bboxes = hf["bboxes"][:]

                if h5_sids != exp["sample_id"]:
                    errors.append(f"sample_ids mismatch between {rel} and manifest")
                if h5_fnames != exp["crop_filename"]:
                    errors.append(f"filenames mismatch between {rel} and manifest")
                if h5_srcs != exp["source_image"]:
                    errors.append(f"source_images mismatch between {rel} and manifest")
                if h5_parts != exp["partition"]:
                    errors.append(f"partitions mismatch between {rel} and manifest")
                if h5_coco_splits != exp["source_coco_split"]:
                    errors.append(f"source_coco_splits mismatch between {rel} and manifest")
                if h5_img_ids != exp["image_id"]:
                    errors.append(f"image_ids mismatch between {rel} and manifest")
                if h5_ann_ids != exp["annotation_id"]:
                    errors.append(f"annotation_ids mismatch between {rel} and manifest")
                if h5_cls_ids != exp["class_id"]:
                    errors.append(f"class_ids mismatch between {rel} and manifest")

                exp_shapes = np.column_stack([exp["height"], exp["width"], np.full(actual_n, 3)]).astype(np.int32)
                if not np.array_equal(h5_shapes, exp_shapes):
                    errors.append(f"shapes mismatch between {rel} and manifest")

                exp_bboxes = np.column_stack([exp["y0"], exp["x0"], exp["y1"], exp["x1"]]).astype(np.int32)
                if not np.array_equal(h5_bboxes, exp_bboxes):
                    errors.append(f"bboxes mismatch between {rel} and manifest")

                if verify_pixel_shapes:
                    n_check = actual_n if max_pixel_checks_per_file is None else min(actual_n, int(max_pixel_checks_per_file))
                    dset_img = hf["images"]
                    for i in range(n_check):
                        h, w, c = map(int, h5_shapes[i])
                        if h <= 0 or w <= 0 or c != 3:
                            errors.append(f"Invalid shape {(h, w, c)} in {rel}[{i}]")
                            break
                        flat = dset_img[i]
                        if flat.dtype != np.uint8 or flat.size != h * w * c:
                            errors.append(
                                f"Invalid pixel buffer in {rel}[{i}]: "
                                f"dtype={flat.dtype}, size={flat.size}, expected={h * w * c}"
                            )
                            break

    # 6. Persisted subset verification.
    train_sids = tables["train"]["sample_id"].to_pylist()
    train_cids = tables["train"]["class_id"].to_pylist()
    train_fp = computed_split_fps["train"]

    for sub_entry in meta.get("subsets", []):
        pq_rel = sub_entry["parquet_relpath"]
        meta_rel = sub_entry["meta_relpath"]
        pq_path = root / pq_rel
        sub_meta_path = root / meta_rel
        if not pq_path.is_file() or not sub_meta_path.is_file():
            errors.append(f"Missing persisted subset files: {pq_rel} / {meta_rel}")
            continue

        if verify_file_hashes:
            actual_sub_sha = sha256_file(pq_path)
            if actual_sub_sha != sub_entry.get("parquet_sha256"):
                errors.append(
                    f"Subset Parquet SHA-256 mismatch for {pq_rel}: "
                    f"actual={actual_sub_sha}, recorded={sub_entry.get('parquet_sha256')}"
                )

        with sub_meta_path.open("r", encoding="utf-8") as f:
            sub_meta = json.load(f)

        sub_tbl = pq.read_table(pq_path)
        sub_row_idxs = sub_tbl["train_row_index"].to_pylist()
        sub_sids = sub_tbl["sample_id"].to_pylist()
        frac = float(sub_entry["data_fraction"])
        seed = int(sub_entry["subset_seed"])

        expected_idxs = select_stratified_subset_indices(
            train_cids, data_fraction=frac, subset_seed=seed
        )
        if sub_row_idxs != expected_idxs:
            errors.append(
                f"Subset indices mismatch for {pq_rel} (frac={frac}, seed={seed})"
            )
        else:
            expected_sids = [train_sids[i] for i in expected_idxs]
            if sub_sids != expected_sids:
                errors.append(f"Subset sample_id mismatch against train.parquet for {pq_rel}")

        recomputed_sub_fp = compute_subset_fingerprint(
            sub_sids,
            data_fraction=frac,
            subset_seed=seed,
            parent_split_fingerprint=train_fp,
        )
        if recomputed_sub_fp != sub_entry.get("subset_fingerprint") or recomputed_sub_fp != sub_meta.get("subset_fingerprint"):
            errors.append(f"Subset fingerprint mismatch for {pq_rel}")

    # 7. Independent verification against raw COCO annotations (and sampled pixel reconstruction).
    if pixel_reconstruction_samples > 0 and (
        annotations_dir is None or train_val_images_dir is None or test_images_dir is None
    ):
        raise DatasetIntegrityError(
            "pixel_reconstruction_samples > 0 requires annotations_dir, "
            "train_val_images_dir, and test_images_dir."
        )

    coco_verified = False
    pixel_reconstruction_checked = 0

    if annotations_dir is not None:
        plan = load_and_partition_coco(
            annotations_dir,
            train_json=train_json,
            val_json=val_json,
            test_json=test_json,
            check_canonical_counts=check_canonical_counts,
        )
        if plan.coco_sha256 != meta.get("coco_sha256"):
            errors.append(
                "COCO annotation SHA-256 mismatch between raw files and dataset_manifest.json"
            )

        flat_records_by_part: Dict[str, List[AnnotationRecord]] = {}
        for part in PARTITIONS:
            recs: List[AnnotationRecord] = []
            for ct in CELL_TYPES:
                recs.extend(plan.records_by_partition_class[part][ct])
            flat_records_by_part[part] = recs

            tbl = tables[part]
            if tbl.num_rows != len(recs):
                errors.append(
                    f"COCO-to-manifest row count mismatch for {part}: "
                    f"coco={len(recs)}, manifest={tbl.num_rows}"
                )
                continue

            m_sids = tbl["sample_id"].to_pylist()
            m_fnames = tbl["crop_filename"].to_pylist()
            m_cids = tbl["class_id"].to_pylist()
            m_srcs = tbl["source_image"].to_pylist()
            m_img_ids = tbl["image_id"].to_pylist()
            m_ann_ids = tbl["annotation_id"].to_pylist()
            m_coco_splits = tbl["source_coco_split"].to_pylist()
            m_reassigned = tbl["reassigned_by_val_precedence"].to_pylist()

            for i, rec in enumerate(recs):
                if (
                    m_sids[i] != rec.sample_id
                    or m_fnames[i] != rec.crop_filename
                    or m_cids[i] != rec.class_id
                    or m_srcs[i] != rec.source_image
                    or m_img_ids[i] != rec.image_id
                    or m_ann_ids[i] != rec.annotation_id
                    or m_coco_splits[i] != rec.source_coco_split
                    or m_reassigned[i] != rec.reassigned_by_val_precedence
                ):
                    errors.append(
                        f"COCO mismatch in {part}.parquet row {i}: "
                        f"manifest=({m_sids[i]}, {m_coco_splits[i]}, {m_reassigned[i]}) "
                        f"vs coco=({rec.sample_id}, {rec.source_coco_split}, {rec.reassigned_by_val_precedence})"
                    )
                    break

        coco_verified = True

        if pixel_reconstruction_samples > 0 and not errors:
            tv_index = ImageIndex(train_val_images_dir)
            test_index = ImageIndex(test_images_dir)
            img_cache = _BoundedImageCache(max_items=8)

            candidates: List[Tuple[str, int, AnnotationRecord, str, int]] = []
            for part in PARTITIONS:
                tbl = tables[part]
                rels = tbl["hdf5_relpath"].to_pylist()
                h5_idxs = tbl["h5_index"].to_pylist()
                for row_i, rec in enumerate(flat_records_by_part[part]):
                    candidates.append((part, row_i, rec, rels[row_i], int(h5_idxs[row_i])))

            rng = random.Random(int(pixel_check_seed))
            k = min(int(pixel_reconstruction_samples), len(candidates))
            sampled = rng.sample(candidates, k)

            h5_handles: Dict[str, h5py.File] = {}
            try:
                for part, _, rec, rel, h5_idx in sampled:
                    idx_obj = test_index if part == "test" else tv_index
                    src_path = idx_obj.resolve(rec.coco_file_name, rec.source_image)
                    img_np = img_cache.get(f"{part}:{rec.source_image}", src_path)
                    ref_rgb, ref_bbox, _ = extract_masked_crop(
                        img_np, rec.segmentation, rec.bbox, sample_id=rec.sample_id
                    )

                    if rel not in h5_handles:
                        h5_handles[rel] = h5py.File(root / rel, "r")
                    hf = h5_handles[rel]
                    got_shape = tuple(int(x) for x in hf["shapes"][h5_idx])
                    got_bbox = tuple(int(x) for x in hf["bboxes"][h5_idx])
                    got_rgb = hf["images"][h5_idx].reshape(got_shape)

                    if got_shape != (ref_rgb.shape[0], ref_rgb.shape[1], 3):
                        errors.append(
                            f"Pixel reconstruction shape mismatch for {rec.sample_id}: "
                            f"h5={got_shape} vs coco={ref_rgb.shape}"
                        )
                        break
                    if got_bbox != ref_bbox:
                        errors.append(
                            f"Pixel reconstruction bbox mismatch for {rec.sample_id}: "
                            f"h5={got_bbox} vs coco={ref_bbox}"
                        )
                        break
                    if not np.array_equal(got_rgb, ref_rgb):
                        errors.append(
                            f"Pixel reconstruction array mismatch for {rec.sample_id} ({rel}[{h5_idx}])"
                        )
                        break
                    pixel_reconstruction_checked += 1
            finally:
                for f in h5_handles.values():
                    f.close()

    if errors:
        raise DatasetIntegrityError("Dataset audit failed:\n  - " + "\n  - ".join(errors))

    return {
        "passed": True,
        "data_root": str(root),
        "schema_version": meta["schema_version"],
        "dataset_fingerprint": computed_ds_fp,
        "split_fingerprints": computed_split_fps,
        "source_image_counts": actual_image_counts,
        "crop_counts": actual_crop_counts,
        "subsets_verified": len(meta.get("subsets", [])),
        "coco_verified": coco_verified,
        "pixel_reconstruction_checked": pixel_reconstruction_checked,
    }
