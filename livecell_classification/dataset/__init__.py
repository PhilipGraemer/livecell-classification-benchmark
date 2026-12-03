"""Canonical LIVECell dataset construction, manifests, and audit utilities."""

from __future__ import annotations

from livecell_classification.config import DATASET_SCHEMA_VERSION
from livecell_classification.dataset.audit import audit_verified_dataset
from livecell_classification.dataset.builder import (
    ImageIndex,
    build_verified_dataset,
    extract_masked_crop,
)
from livecell_classification.dataset.coco_splits import (
    AnnotationRecord,
    DatasetIntegrityError,
    PartitionPlan,
    cell_type_from_filename,
    crop_filename_for,
    load_and_partition_coco,
)
from livecell_classification.dataset.manifest import (
    COMPLETION_MARKER_NAME,
    MANIFEST_SCHEMA,
    SUBSET_SCHEMA,
    assert_dataset_complete,
    compute_and_save_subset,
    compute_dataset_fingerprint,
    compute_split_fingerprint,
    compute_subset_fingerprint,
    load_dataset_metadata,
    load_split_manifest,
    load_subset_manifest,
    select_stratified_subset_indices,
    sha256_file,
)

__all__ = [
    "AnnotationRecord",
    "COMPLETION_MARKER_NAME",
    "DATASET_SCHEMA_VERSION",
    "DatasetIntegrityError",
    "ImageIndex",
    "MANIFEST_SCHEMA",
    "PartitionPlan",
    "SUBSET_SCHEMA",
    "assert_dataset_complete",
    "audit_verified_dataset",
    "build_verified_dataset",
    "cell_type_from_filename",
    "compute_and_save_subset",
    "compute_dataset_fingerprint",
    "compute_split_fingerprint",
    "compute_subset_fingerprint",
    "crop_filename_for",
    "extract_masked_crop",
    "load_and_partition_coco",
    "load_dataset_metadata",
    "load_split_manifest",
    "load_subset_manifest",
    "select_stratified_subset_indices",
    "sha256_file",
]
