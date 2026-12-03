"""Direct, atomic TIFF + COCO -> HDF5 dataset builder with co-located provenance.

Constructs 24 per-partition-per-class HDF5 files (``hdf5/{train,val,test}/{CellType}.h5``)
directly from raw LIVECell TIFF images and COCO JSON annotations without intermediate
extracted TIFFs or ZIP archives.
"""

from __future__ import annotations

import os
from collections import OrderedDict, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import h5py
import numpy as np
from PIL import Image
from pycocotools import mask as maskUtils
from tqdm import tqdm

from livecell_classification.config import (
    CELL_TYPES,
    DATASET_SCHEMA_VERSION,
    DEFAULT_SUBSET_SEED,
    PARTITIONS,
)
from livecell_classification.dataset.coco_splits import (
    AnnotationRecord,
    DatasetIntegrityError,
    load_and_partition_coco,
)
from livecell_classification.dataset.manifest import (
    COMPLETION_MARKER_NAME,
    compute_and_save_subset,
    compute_dataset_fingerprint,
    compute_split_fingerprint,
    rows_to_manifest_table,
    sha256_file,
    write_json_atomic,
    write_parquet_atomic,
)


class _BoundedImageCache:
    """Small LRU cache of decoded RGB uint8 source images."""

    def __init__(self, max_items: int = 8) -> None:
        self.max_items = max(1, int(max_items))
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def get(self, key: str, path: Path) -> np.ndarray:
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        try:
            with Image.open(path) as im:
                arr = np.array(im.convert("RGB"), dtype=np.uint8)
        except Exception as exc:
            raise DatasetIntegrityError(f"Failed to read source image {path}: {exc}") from exc

        if arr.ndim != 3 or arr.shape[2] != 3 or arr.size == 0:
            raise DatasetIntegrityError(
                f"Invalid RGB image shape {arr.shape} for source image {path}"
            )

        self._cache[key] = arr
        if len(self._cache) > self.max_items:
            self._cache.popitem(last=False)
        return arr


class ImageIndex:
    """Lookup index for ``.tif``/``.tiff`` source images under a directory."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise DatasetIntegrityError(f"Source images directory does not exist: {self.root}")

        self.by_relpath: Dict[str, Path] = {}
        self.by_basename: Dict[str, List[Path]] = defaultdict(list)

        for dirpath, _, filenames in os.walk(self.root):
            for fname in sorted(filenames):
                if fname.lower().endswith((".tif", ".tiff")):
                    full = Path(dirpath) / fname
                    rel = full.relative_to(self.root).as_posix()
                    self.by_relpath[rel] = full
                    self.by_basename[fname].append(full)

    def resolve(self, coco_file_name: str, source_image: str) -> Path:
        """Resolve a COCO image reference strictly, failing on missing or ambiguous files."""
        rel_norm = coco_file_name.replace("\\", "/").lstrip("./")
        if rel_norm in self.by_relpath:
            return self.by_relpath[rel_norm]

        matches = self.by_basename.get(source_image, [])
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise DatasetIntegrityError(
                f"Ambiguous source image {source_image!r} (coco_file_name={coco_file_name!r}) "
                f"under {self.root}: {[str(m) for m in matches]}"
            )
        raise DatasetIntegrityError(
            f"Missing source image {source_image!r} (coco_file_name={coco_file_name!r}) "
            f"under {self.root}"
        )


def extract_masked_crop(
    img_np: np.ndarray,
    ann_segmentation: Any,
    ann_bbox: Sequence[float],
    *,
    sample_id: str = "<unknown>",
) -> Tuple[np.ndarray, Tuple[int, int, int, int], bool]:
    """Extract a masked RGB crop reproducing the exact historical preprocessing.

    Parameters
    ----------
    img_np : np.ndarray
        Full source image as ``(H, W, 3)`` ``uint8`` RGB array.
    ann_segmentation : list or dict
        COCO polygon list or RLE segmentation dict.
    ann_bbox : sequence of 4 floats
        COCO ``[x, y, w, h]`` bounding box.
    sample_id : str
        Identifier for clear error messages on invalid crops.

    Returns
    -------
    crop_rgb : np.ndarray
        Masked ``(crop_h, crop_w, 3)`` ``uint8`` array.
    bbox_yxyx : tuple[int, int, int, int]
        ``(y0, x0, y1, x1)`` integer crop coordinates in the source image.
    was_edge_clipped : bool
        True if ``x + w > W`` or ``y + h > H`` before slicing.
    """
    if img_np.ndim != 3 or img_np.shape[2] != 3 or img_np.dtype != np.uint8:
        raise DatasetIntegrityError(
            f"Expected uint8 (H, W, 3) image for {sample_id}, got {img_np.shape} {img_np.dtype}"
        )

    H, W = img_np.shape[:2]

    if isinstance(ann_segmentation, dict):
        rle = dict(ann_segmentation)
        if "size" not in rle:
            rle["size"] = [H, W]
        mask = maskUtils.decode(rle)
    else:
        rle = maskUtils.frPyObjects(ann_segmentation, H, W)
        mask = maskUtils.decode(rle)

    if mask.ndim == 3:
        mask = np.any(mask, axis=2).astype(np.uint8)
    else:
        mask = mask.astype(np.uint8)

    if mask.shape[:2] != (H, W):
        raise DatasetIntegrityError(
            f"Decoded mask shape {mask.shape[:2]} != image shape {(H, W)} for {sample_id}"
        )

    x, y, w, h = map(int, ann_bbox)
    if w <= 0 or h <= 0 or x < 0 or y < 0 or x >= W or y >= H:
        raise DatasetIntegrityError(
            f"Invalid integer bbox {(x, y, w, h)} for image shape {(H, W)} in {sample_id}"
        )

    was_edge_clipped = (x + w > W) or (y + h > H)
    crop_rgb = img_np[y : y + h, x : x + w].copy()
    crop_mask = mask[y : y + h, x : x + w]

    if crop_rgb.size == 0 or crop_rgb.shape[:2] != crop_mask.shape[:2] or crop_rgb.shape[2] != 3:
        raise DatasetIntegrityError(
            f"Empty or shape-mismatched crop {crop_rgb.shape} vs mask {crop_mask.shape} for {sample_id}"
        )
    if not np.any(crop_mask > 0):
        raise DatasetIntegrityError(
            f"Empty segmentation mask inside bbox {(x, y, w, h)} for {sample_id}"
        )

    crop_rgb[crop_mask == 0] = 0
    crop_h, crop_w = crop_rgb.shape[:2]
    return crop_rgb, (y, x, y + crop_h, x + crop_w), was_edge_clipped


def _write_partition_class_h5(
    out_path: Path,
    *,
    partition: str,
    cell_type: str,
    records: Sequence[AnnotationRecord],
    resolved_paths: Mapping[str, Path],
    image_cache: _BoundedImageCache,
    show_progress: bool = False,
) -> Tuple[List[Dict[str, Any]], int]:
    """Write one ``hdf5/<partition>/<CellType>.h5`` atomically and return manifest rows."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = out_path.with_name(out_path.name + ".partial")
    relpath = f"hdf5/{partition}/{cell_type}.h5"
    n = len(records)

    vlen_u8 = h5py.vlen_dtype(np.uint8)
    str_dt = h5py.string_dtype(encoding="utf-8")

    manifest_rows: List[Dict[str, Any]] = []
    edge_clipped_count = 0

    try:
        with h5py.File(partial_path, "w") as hf:
            dset_img = hf.create_dataset(
                "images",
                shape=(n,),
                dtype=vlen_u8,
                compression="gzip",
                compression_opts=4,
            )
            dset_shape = hf.create_dataset("shapes", shape=(n, 3), dtype=np.int32)
            dset_bbox = hf.create_dataset("bboxes", shape=(n, 4), dtype=np.int32)
            dset_fname = hf.create_dataset("filenames", shape=(n,), dtype=str_dt)
            dset_sid = hf.create_dataset("sample_ids", shape=(n,), dtype=str_dt)
            dset_src = hf.create_dataset("source_images", shape=(n,), dtype=str_dt)
            dset_img_id = hf.create_dataset("image_ids", shape=(n,), dtype=np.int64)
            dset_ann_id = hf.create_dataset("annotation_ids", shape=(n,), dtype=np.int64)
            dset_cls_id = hf.create_dataset("class_ids", shape=(n,), dtype=np.int32)
            dset_part = hf.create_dataset("partitions", shape=(n,), dtype=str_dt)
            dset_coco_split = hf.create_dataset("source_coco_splits", shape=(n,), dtype=str_dt)

            hf.attrs.update({
                "schema_version": DATASET_SCHEMA_VERSION,
                "creator": "livecell_classification.dataset.builder",
                "partition": partition,
                "cell_type": cell_type,
                "channels": 3,
                "dtype": "uint8",
                "ordering": "lexicographic_crop_filename",
                "num_samples": n,
            })

            iterator = (
                tqdm(records, desc=f"  {partition}/{cell_type}", leave=False)
                if show_progress and n > 0
                else records
            )
            for idx, rec in enumerate(iterator):
                src_path = resolved_paths[rec.source_image]
                img_np = image_cache.get(f"{partition}:{rec.source_image}", src_path)
                crop_rgb, bbox_yxyx, clipped = extract_masked_crop(
                    img_np, rec.segmentation, rec.bbox, sample_id=rec.sample_id
                )
                if clipped:
                    edge_clipped_count += 1

                crop_h, crop_w = crop_rgb.shape[:2]
                dset_img[idx] = crop_rgb.reshape(-1)
                dset_shape[idx, :] = (crop_h, crop_w, 3)
                dset_bbox[idx, :] = bbox_yxyx
                dset_fname[idx] = rec.crop_filename
                dset_sid[idx] = rec.sample_id
                dset_src[idx] = rec.source_image
                dset_img_id[idx] = rec.image_id
                dset_ann_id[idx] = rec.annotation_id
                dset_cls_id[idx] = rec.class_id
                dset_part[idx] = rec.partition
                dset_coco_split[idx] = rec.source_coco_split

                manifest_rows.append({
                    "sample_id": rec.sample_id,
                    "crop_filename": rec.crop_filename,
                    "hdf5_relpath": relpath,
                    "h5_index": idx,
                    "partition": rec.partition,
                    "source_coco_split": rec.source_coco_split,
                    "reassigned_by_val_precedence": rec.reassigned_by_val_precedence,
                    "cell_type": rec.cell_type,
                    "class_id": rec.class_id,
                    "source_image": rec.source_image,
                    "coco_file_name": rec.coco_file_name,
                    "image_id": rec.image_id,
                    "annotation_id": rec.annotation_id,
                    "crop_height": crop_h,
                    "crop_width": crop_w,
                    "bbox_y0": bbox_yxyx[0],
                    "bbox_x0": bbox_yxyx[1],
                    "bbox_y1": bbox_yxyx[2],
                    "bbox_x1": bbox_yxyx[3],
                })

        os.replace(partial_path, out_path)
    except Exception:
        if partial_path.exists():
            partial_path.unlink()
        raise

    return manifest_rows, edge_clipped_count


def _compute_train_crop_size_stats(train_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute crop-dimension statistics strictly from the training split."""
    if not train_rows:
        return {
            "num_samples": 0,
            "max_side_p99": None,
            "per_class_max_side_p99": {},
        }

    heights = np.array([r["crop_height"] for r in train_rows], dtype=np.float64)
    widths = np.array([r["crop_width"] for r in train_rows], dtype=np.float64)
    max_sides = np.maximum(heights, widths)

    def _summary(arr: np.ndarray) -> Dict[str, float]:
        return {
            "min": float(np.min(arr)),
            "median": float(np.median(arr)),
            "p90": float(np.percentile(arr, 90)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "p995": float(np.percentile(arr, 99.5)),
            "max": float(np.max(arr)),
        }

    per_class: Dict[str, float] = {}
    for ct in CELL_TYPES:
        vals = [max(r["crop_height"], r["crop_width"]) for r in train_rows if r["cell_type"] == ct]
        if vals:
            per_class[ct] = float(np.percentile(np.array(vals, dtype=np.float64), 99))

    max_side_stats = _summary(max_sides)
    return {
        "num_samples": len(train_rows),
        "crop_height": _summary(heights),
        "crop_width": _summary(widths),
        "max_side": max_side_stats,
        "max_side_p99": max_side_stats["p99"],
        "per_class_max_side_p99": per_class,
    }


def build_verified_dataset(
    *,
    annotations_dir: str | Path,
    train_val_images_dir: str | Path,
    test_images_dir: str | Path,
    output_dir: str | Path,
    train_json: str = "livecell_coco_train.json",
    val_json: str = "livecell_coco_val.json",
    test_json: str = "livecell_coco_test.json",
    check_canonical_counts: bool = True,
    subset_fractions: Sequence[float] = (0.1,),
    subset_seed: int = DEFAULT_SUBSET_SEED,
    overwrite: bool = False,
    show_progress: bool = False,
    run_audit: bool = True,
) -> Dict[str, Any]:
    """Build the verified 24-file HDF5 LIVECell dataset, Parquet manifests, and metadata.

    Refuses to overwrite an existing ``output_dir/dataset_manifest.json`` unless
    ``overwrite=True``.
    """
    out_root = Path(output_dir)
    manifest_json_path = out_root / "dataset_manifest.json"
    marker_path = out_root / COMPLETION_MARKER_NAME
    if (manifest_json_path.exists() or marker_path.exists()) and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing dataset at {out_root}; "
            "pass overwrite=True or choose a new output_dir."
        )
    if overwrite and marker_path.exists():
        marker_path.unlink()

    plan = load_and_partition_coco(
        annotations_dir,
        train_json=train_json,
        val_json=val_json,
        test_json=test_json,
        check_canonical_counts=check_canonical_counts,
    )

    train_val_index = ImageIndex(train_val_images_dir)
    test_index = ImageIndex(test_images_dir)

    # Pre-resolve every source image on disk before writing any HDF5 files.
    resolved_by_partition: Dict[str, Dict[str, Path]] = {part: {} for part in PARTITIONS}
    for part in PARTITIONS:
        idx_obj = test_index if part == "test" else train_val_index
        for ct in CELL_TYPES:
            for rec in plan.records_by_partition_class[part][ct]:
                if rec.source_image not in resolved_by_partition[part]:
                    resolved_by_partition[part][rec.source_image] = idx_obj.resolve(
                        rec.coco_file_name, rec.source_image
                    )

    out_root.mkdir(parents=True, exist_ok=True)
    image_cache = _BoundedImageCache(max_items=8)

    rows_by_partition: Dict[str, List[Dict[str, Any]]] = {part: [] for part in PARTITIONS}
    file_hashes: Dict[str, str] = {}
    edge_clipped_counts: Dict[str, int] = {part: 0 for part in PARTITIONS}

    for part in PARTITIONS:
        for ct in CELL_TYPES:
            h5_path = out_root / "hdf5" / part / f"{ct}.h5"
            recs = plan.records_by_partition_class[part][ct]
            rows, clipped = _write_partition_class_h5(
                h5_path,
                partition=part,
                cell_type=ct,
                records=recs,
                resolved_paths=resolved_by_partition[part],
                image_cache=image_cache,
                show_progress=show_progress,
            )
            rows_by_partition[part].extend(rows)
            edge_clipped_counts[part] += clipped
            file_hashes[f"hdf5/{part}/{ct}.h5"] = sha256_file(h5_path)

    split_fingerprints: Dict[str, str] = {}
    for part in PARTITIONS:
        table = rows_to_manifest_table(rows_by_partition[part])
        pq_rel = f"manifests/{part}.parquet"
        pq_path = out_root / pq_rel
        write_parquet_atomic(table, pq_path)
        split_fingerprints[part] = compute_split_fingerprint(table)
        file_hashes[pq_rel] = sha256_file(pq_path)

    dataset_fp = compute_dataset_fingerprint(split_fingerprints)
    train_crop_stats = _compute_train_crop_size_stats(rows_by_partition["train"])

    dataset_meta: Dict[str, Any] = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "layout": "per_partition_per_class_hdf5_24",
        "cell_types": list(CELL_TYPES),
        "partitions": list(PARTITIONS),
        "ordering": "lexicographic_crop_filename",
        "val_precedence": True,
        "preprocessing": {
            "crop_format": "native_resolution_masked_rgb_uint8",
            "rgb_conversion": "PIL.Image.convert('RGB')",
            "bbox_rounding": "int(x), int(y), int(w), int(h)",
            "mask_background": 0,
            "hdf5_compression": "gzip-4",
            "edge_clipped_crops": edge_clipped_counts,
        },
        "counts": {
            "source_images": plan.source_image_counts,
            "crops": plan.crop_counts,
            "per_class_crops": plan.per_class_counts,
            "total_source_images": sum(plan.source_image_counts.values()),
            "total_crops": sum(plan.crop_counts.values()),
        },
        "overlap_resolution": {
            "shared_train_val_source_images_count": len(plan.overlap_train_val_images),
            "shared_train_val_source_images": plan.overlap_train_val_images,
            "reassigned_train_annotations_to_val": plan.reassigned_annotation_count,
            "test_overlap_checked": True,
        },
        "split_fingerprints": split_fingerprints,
        "dataset_fingerprint": dataset_fp,
        "train_crop_size_stats": train_crop_stats,
        "coco_sha256": plan.coco_sha256,
        "file_sha256": file_hashes,
        "subsets": [],
    }
    write_json_atomic(dataset_meta, manifest_json_path)

    # Persist requested reduced-data subsets using exact historical stratified sampling.
    subset_entries: List[Dict[str, Any]] = []
    for frac in subset_fractions:
        if frac >= 1.0:
            continue
        sub_res = compute_and_save_subset(
            out_root,
            data_fraction=float(frac),
            subset_seed=int(subset_seed),
            save=True,
        )
        subset_entries.append({
            k: v
            for k, v in sub_res.items()
            if k != "table"
        })

    if subset_entries:
        dataset_meta["subsets"] = subset_entries
        write_json_atomic(dataset_meta, manifest_json_path)

    marker_payload = {
        "status": "complete",
        "schema_version": DATASET_SCHEMA_VERSION,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_fingerprint": dataset_fp,
        "split_fingerprints": split_fingerprints,
        "dataset_manifest_sha256": sha256_file(manifest_json_path),
    }
    write_json_atomic(marker_payload, marker_path)

    if run_audit:
        from livecell_classification.dataset.audit import audit_verified_dataset

        try:
            audit_report = audit_verified_dataset(
                out_root,
                check_canonical_counts=check_canonical_counts,
                verify_file_hashes=True,
                verify_pixel_shapes=True,
            )
        except Exception:
            if marker_path.exists():
                marker_path.unlink()
            raise
        dataset_meta["audit_passed"] = audit_report["passed"]

    return dataset_meta
