"""Canonical LIVECell COCO split parsing, validation precedence, and ordering.

Implements the verified dataset partitioning protocol:
1. Parse official ``livecell_coco_{train,val,test}.json`` files.
2. Fail immediately on any source-image overlap involving the test partition.
3. Enforce validation precedence for source images shared between train and val
   (assigning all annotations from shared source images exclusively to ``val``).
4. Verify global uniqueness of ``annotation_id`` and ``sample_id`` / ``crop_filename``.
5. Preserve the historical intended lexicographic ``crop_filename`` ordering
   (``<CellType>/<base>_ann_<id>.tif``) within each ``(partition, class_id)``.
6. Optionally verify exact canonical image and crop counts.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from livecell_classification.config import (
    CANONICAL_EXPECTED_COUNTS,
    CELL_TYPES,
    PARTITIONS,
)


class DatasetIntegrityError(ValueError):
    """Raised when dataset partitioning, provenance, or audit verification fails."""


@dataclass(frozen=True)
class AnnotationRecord:
    """Single canonical cell-crop annotation record."""

    sample_id: str
    crop_filename: str
    cell_type: str
    class_id: int
    partition: str
    source_coco_split: str
    reassigned_by_val_precedence: bool
    source_image: str
    coco_file_name: str
    image_id: int
    annotation_id: int
    bbox: Tuple[float, float, float, float]
    segmentation: Any


@dataclass
class PartitionPlan:
    """Deterministic partitioning plan ready for HDF5 construction."""

    records_by_partition_class: Dict[str, Dict[str, List[AnnotationRecord]]]
    source_image_counts: Dict[str, int]
    crop_counts: Dict[str, int]
    per_class_counts: Dict[str, Dict[str, int]]
    overlap_train_val_images: List[str]
    reassigned_annotation_count: int
    coco_sha256: Dict[str, str]


_CELL_TYPE_TO_ID: Dict[str, int] = {ct: idx for idx, ct in enumerate(CELL_TYPES)}


def cell_type_from_filename(file_name: str) -> str:
    """Resolve canonical LIVECell cell-type name from a COCO ``file_name``."""
    base = os.path.basename(file_name)
    for ct in CELL_TYPES:
        if base.startswith(ct + "_"):
            return ct
    raise DatasetIntegrityError(
        f"Unrecognized cell type in image file_name {file_name!r}; "
        f"expected basename starting with one of {CELL_TYPES}"
    )


def crop_filename_for(cell_type: str, source_image: str, annotation_id: int) -> str:
    """Return the canonical path-independent crop identifier / filename.

    Reproduces the historical cropper naming convention:
    ``<CellType>/<source_stem>_ann_<annotation_id>.tif``.
    """
    stem = os.path.splitext(os.path.basename(source_image))[0]
    return f"{cell_type}/{stem}_ann_{int(annotation_id)}.tif"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_coco_json(
    path: Path,
    split_name: str,
) -> Tuple[Dict[str, str], Dict[int, Tuple[str, str, str]], List[Dict[str, Any]], str]:
    """Load one COCO JSON file and validate its image/annotation schema."""
    if not path.is_file():
        raise DatasetIntegrityError(f"Missing COCO annotation file for '{split_name}': {path}")

    digest = _sha256_file(path)
    with path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    if "images" not in coco or "annotations" not in coco:
        raise DatasetIntegrityError(f"Malformed COCO JSON (missing images/annotations): {path}")

    id_to_image: Dict[int, Tuple[str, str, str]] = {}
    name_to_cell_type: Dict[str, str] = {}

    for img in coco["images"]:
        img_id = int(img["id"])
        coco_file_name = str(img["file_name"])
        source_image = os.path.basename(coco_file_name)
        ct = cell_type_from_filename(coco_file_name)

        if img_id in id_to_image:
            raise DatasetIntegrityError(
                f"Duplicate image_id={img_id} in {path.name} ({source_image})"
            )
        if source_image in name_to_cell_type and name_to_cell_type[source_image] != ct:
            raise DatasetIntegrityError(
                f"Conflicting cell type for source_image={source_image!r} in {path.name}"
            )
        id_to_image[img_id] = (source_image, coco_file_name, ct)
        name_to_cell_type[source_image] = ct

    return name_to_cell_type, id_to_image, coco["annotations"], digest


def load_and_partition_coco(
    annotations_dir: str | Path,
    *,
    train_json: str = "livecell_coco_train.json",
    val_json: str = "livecell_coco_val.json",
    test_json: str = "livecell_coco_test.json",
    check_canonical_counts: bool = True,
) -> PartitionPlan:
    """Load LIVECell COCO JSONs and construct a verified, image-disjoint partition plan.

    Parameters
    ----------
    annotations_dir : path-like
        Directory containing the official train, val, and test COCO JSON files.
    check_canonical_counts : bool
        When True (default), fail if source image or crop counts differ from
        ``CANONICAL_EXPECTED_COUNTS``. Set False only for synthetic test fixtures.
    """
    ann_dir = Path(annotations_dir)
    json_names = {"train": train_json, "val": val_json, "test": test_json}

    split_images: Dict[str, Dict[str, str]] = {}
    split_id_map: Dict[str, Dict[int, Tuple[str, str, str]]] = {}
    split_anns: Dict[str, List[Dict[str, Any]]] = {}
    coco_sha256: Dict[str, str] = {}

    for split in PARTITIONS:
        path = ann_dir / json_names[split]
        names_ct, id_map, anns, digest = _load_coco_json(path, split)
        split_images[split] = names_ct
        split_id_map[split] = id_map
        split_anns[split] = anns
        coco_sha256[json_names[split]] = digest

    train_imgs = set(split_images["train"].keys())
    val_imgs = set(split_images["val"].keys())
    test_imgs = set(split_images["test"].keys())

    # Hard fail on any source-image overlap involving the test partition.
    test_train_overlap = sorted(test_imgs & train_imgs)
    test_val_overlap = sorted(test_imgs & val_imgs)
    if test_train_overlap or test_val_overlap:
        raise DatasetIntegrityError(
            "Source-image overlap detected involving the test partition! "
            f"test∩train={len(test_train_overlap)} ({test_train_overlap[:5]}), "
            f"test∩val={len(test_val_overlap)} ({test_val_overlap[:5]})"
        )

    # Validation precedence for source images present in both train and val.
    overlap_train_val = sorted(train_imgs & val_imgs)
    val_precedence_set = val_imgs

    records_by_partition_class: Dict[str, Dict[str, List[AnnotationRecord]]] = {
        part: {ct: [] for ct in CELL_TYPES} for part in PARTITIONS
    }
    seen_annotation_ids: Dict[int, str] = {}
    seen_sample_ids: Dict[str, int] = {}
    reassigned_count = 0
    assigned_images_by_partition: Dict[str, set[str]] = defaultdict(set)

    for source_split in PARTITIONS:
        id_map = split_id_map[source_split]
        for ann in split_anns[source_split]:
            if "id" not in ann or "image_id" not in ann or "bbox" not in ann or "segmentation" not in ann:
                raise DatasetIntegrityError(
                    f"Annotation missing required COCO fields in {json_names[source_split]}: {ann}"
                )
            ann_id = int(ann["id"])
            img_id = int(ann["image_id"])
            if img_id not in id_map:
                raise DatasetIntegrityError(
                    f"Annotation id={ann_id} references unknown image_id={img_id} "
                    f"in {json_names[source_split]}"
                )

            source_image, coco_file_name, ct = id_map[img_id]
            class_id = _CELL_TYPE_TO_ID[ct]

            if source_split == "test":
                assigned_partition = "test"
                reassigned = False
            elif source_image in val_precedence_set:
                assigned_partition = "val"
                reassigned = source_split == "train"
                if reassigned:
                    reassigned_count += 1
            else:
                assigned_partition = "train"
                reassigned = False

            crop_fname = crop_filename_for(ct, source_image, ann_id)
            sample_id = crop_fname

            if ann_id in seen_annotation_ids:
                raise DatasetIntegrityError(
                    f"Duplicate annotation_id={ann_id}: previously seen in "
                    f"{seen_annotation_ids[ann_id]!r}, duplicated in {sample_id!r}"
                )
            if sample_id in seen_sample_ids:
                raise DatasetIntegrityError(
                    f"Duplicate sample_id={sample_id!r} (annotation_id={ann_id} "
                    f"conflicts with annotation_id={seen_sample_ids[sample_id]})"
                )
            seen_annotation_ids[ann_id] = sample_id
            seen_sample_ids[sample_id] = ann_id

            bbox_vals = ann["bbox"]
            if not isinstance(bbox_vals, Sequence) or len(bbox_vals) != 4:
                raise DatasetIntegrityError(
                    f"Invalid bbox {bbox_vals!r} for annotation_id={ann_id}"
                )
            bbox = (float(bbox_vals[0]), float(bbox_vals[1]), float(bbox_vals[2]), float(bbox_vals[3]))

            rec = AnnotationRecord(
                sample_id=sample_id,
                crop_filename=crop_fname,
                cell_type=ct,
                class_id=class_id,
                partition=assigned_partition,
                source_coco_split=source_split,
                reassigned_by_val_precedence=reassigned,
                source_image=source_image,
                coco_file_name=coco_file_name,
                image_id=img_id,
                annotation_id=ann_id,
                bbox=bbox,
                segmentation=ann["segmentation"],
            )
            records_by_partition_class[assigned_partition][ct].append(rec)
            assigned_images_by_partition[assigned_partition].add(source_image)

    # Sort canonically by lexicographic crop_filename within every (partition, class).
    crop_counts: Dict[str, int] = {}
    per_class_counts: Dict[str, Dict[str, int]] = {}
    for part in PARTITIONS:
        part_total = 0
        per_class_counts[part] = {}
        for ct in CELL_TYPES:
            recs = records_by_partition_class[part][ct]
            recs.sort(key=lambda r: r.crop_filename)
            per_class_counts[part][ct] = len(recs)
            part_total += len(recs)
        crop_counts[part] = part_total

    # Source-image counts based on partition image sets (train excludes val-precedence images).
    partition_image_sets = {
        "train": train_imgs - val_imgs,
        "val": val_imgs,
        "test": test_imgs,
    }
    source_image_counts = {part: len(partition_image_sets[part]) for part in PARTITIONS}

    # Verify assigned annotation source images are strictly disjoint across partitions.
    if (
        (assigned_images_by_partition["train"] & assigned_images_by_partition["val"])
        or (assigned_images_by_partition["train"] & assigned_images_by_partition["test"])
        or (assigned_images_by_partition["val"] & assigned_images_by_partition["test"])
    ):
        raise DatasetIntegrityError("Internal error: assigned partitions are not source-image disjoint.")

    if check_canonical_counts:
        mismatches = []
        for part in PARTITIONS:
            exp_imgs = CANONICAL_EXPECTED_COUNTS[part]["images"]
            exp_crops = CANONICAL_EXPECTED_COUNTS[part]["crops"]
            if source_image_counts[part] != exp_imgs:
                mismatches.append(
                    f"{part} source images: got {source_image_counts[part]}, expected {exp_imgs}"
                )
            if crop_counts[part] != exp_crops:
                mismatches.append(
                    f"{part} crops: got {crop_counts[part]}, expected {exp_crops}"
                )
        if mismatches:
            raise DatasetIntegrityError(
                "Canonical LIVECell count verification failed: " + "; ".join(mismatches)
            )

    return PartitionPlan(
        records_by_partition_class=records_by_partition_class,
        source_image_counts=source_image_counts,
        crop_counts=crop_counts,
        per_class_counts=per_class_counts,
        overlap_train_val_images=overlap_train_val,
        reassigned_annotation_count=reassigned_count,
        coco_sha256=coco_sha256,
    )
