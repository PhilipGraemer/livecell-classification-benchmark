"""Path-independent Parquet manifests, dataset fingerprints, and subset persistence.

Every manifest stores relative HDF5 paths (``hdf5/<partition>/<CellType>.h5``)
plus stable ``sample_id`` values and cryptographic SHA-256 fingerprints so
manifests and teacher-logit caches verify identically across machines.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

from livecell_classification.config import (
    DATASET_SCHEMA_VERSION,
    DEFAULT_SUBSET_SEED,
    PARTITIONS,
)
from livecell_classification.dataset.coco_splits import DatasetIntegrityError

COMPLETION_MARKER_NAME = "_BUILD_COMPLETE.json"

MANIFEST_SCHEMA = pa.schema([
    ("sample_id", pa.string()),
    ("crop_filename", pa.string()),
    ("hdf5_relpath", pa.string()),
    ("h5_index", pa.int64()),
    ("partition", pa.string()),
    ("source_coco_split", pa.string()),
    ("reassigned_by_val_precedence", pa.bool_()),
    ("cell_type", pa.string()),
    ("class_id", pa.int32()),
    ("source_image", pa.string()),
    ("coco_file_name", pa.string()),
    ("image_id", pa.int64()),
    ("annotation_id", pa.int64()),
    ("crop_height", pa.int32()),
    ("crop_width", pa.int32()),
    ("bbox_y0", pa.int32()),
    ("bbox_x0", pa.int32()),
    ("bbox_y1", pa.int32()),
    ("bbox_x1", pa.int32()),
])

SUBSET_SCHEMA = pa.schema([
    ("subset_position", pa.int64()),
    ("train_row_index", pa.int64()),
    ("sample_id", pa.string()),
    ("crop_filename", pa.string()),
    ("hdf5_relpath", pa.string()),
    ("h5_index", pa.int64()),
    ("class_id", pa.int32()),
    ("cell_type", pa.string()),
    ("source_image", pa.string()),
    ("annotation_id", pa.int64()),
])


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(payload: Mapping[str, Any], path: str | Path) -> None:
    """Write JSON atomically via ``<path>.partial`` + ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".partial")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=False)
        f.write("\n")
    os.replace(tmp, target)


def write_parquet_atomic(table: pa.Table, path: str | Path) -> None:
    """Write a PyArrow table to Parquet atomically via ``.partial``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".partial")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, target)


def rows_to_manifest_table(rows: Sequence[Mapping[str, Any]]) -> pa.Table:
    """Convert manifest row dicts into a strongly typed PyArrow table."""
    if not rows:
        arrays = [pa.array([], type=field.type) for field in MANIFEST_SCHEMA]
        return pa.Table.from_arrays(arrays, schema=MANIFEST_SCHEMA)

    columns = {
        field.name: [r[field.name] for r in rows]
        for field in MANIFEST_SCHEMA
    }
    return pa.Table.from_pydict(columns, schema=MANIFEST_SCHEMA)


def compute_split_fingerprint(table_or_rows: pa.Table | Sequence[Mapping[str, Any]]) -> str:
    """Compute a path-independent SHA-256 fingerprint for an ordered split manifest."""
    h = hashlib.sha256()
    if isinstance(table_or_rows, pa.Table):
        sample_ids = table_or_rows["sample_id"].to_pylist()
        class_ids = table_or_rows["class_id"].to_pylist()
        partitions = table_or_rows["partition"].to_pylist()
        source_images = table_or_rows["source_image"].to_pylist()
        ann_ids = table_or_rows["annotation_id"].to_pylist()
        relpaths = table_or_rows["hdf5_relpath"].to_pylist()
        h5_idxs = table_or_rows["h5_index"].to_pylist()
        iterator = zip(
            sample_ids, class_ids, partitions, source_images, ann_ids, relpaths, h5_idxs
        )
    else:
        iterator = (
            (
                r["sample_id"],
                r["class_id"],
                r["partition"],
                r["source_image"],
                r["annotation_id"],
                r["hdf5_relpath"],
                r["h5_index"],
            )
            for r in table_or_rows
        )

    for sid, cid, part, src, aid, rel, h5i in iterator:
        line = f"{sid}|{cid}|{part}|{src}|{aid}|{rel}|{h5i}\n"
        h.update(line.encode("utf-8"))
    return h.hexdigest()


def compute_dataset_fingerprint(
    split_fingerprints: Mapping[str, str],
    *,
    schema_version: str = DATASET_SCHEMA_VERSION,
    ordering: str = "lexicographic_crop_filename",
    val_precedence: bool = True,
) -> str:
    """Compute a path-independent SHA-256 fingerprint across all partitions."""
    payload = {
        "schema_version": schema_version,
        "ordering": ordering,
        "val_precedence": val_precedence,
        "splits": {part: split_fingerprints[part] for part in PARTITIONS},
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_subset_fingerprint(
    sample_ids: Iterable[str],
    *,
    data_fraction: float,
    subset_seed: int,
    parent_split_fingerprint: str,
) -> str:
    """Compute a deterministic SHA-256 fingerprint for an ordered subset."""
    h = hashlib.sha256()
    header = json.dumps(
        {
            "data_fraction": float(data_fraction),
            "subset_seed": int(subset_seed),
            "parent_split_fingerprint": parent_split_fingerprint,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    h.update(header.encode("utf-8"))
    h.update(b"\n")
    for sid in sample_ids:
        h.update(sid.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def load_dataset_metadata(data_root: str | Path) -> Dict[str, Any]:
    """Load ``dataset_manifest.json`` from a verified dataset root."""
    meta_path = Path(data_root) / "dataset_manifest.json"
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def assert_dataset_complete(data_root: str | Path) -> Dict[str, Any]:
    """Verify that a dataset build completed atomically and is safe to consume.

    Checks that ``_BUILD_COMPLETE.json`` and ``dataset_manifest.json`` exist,
    no leftover ``*.partial`` files remain under ``data_root``, and the marker's
    recorded ``dataset_manifest_sha256``, ``dataset_fingerprint``, and
    ``split_fingerprints`` match ``dataset_manifest.json``.
    """
    root = Path(data_root)
    marker_path = root / COMPLETION_MARKER_NAME
    manifest_path = root / "dataset_manifest.json"

    if not manifest_path.is_file():
        raise DatasetIntegrityError(
            f"Incomplete dataset at {root}: missing dataset_manifest.json"
        )
    if not marker_path.is_file():
        raise DatasetIntegrityError(
            f"Incomplete or interrupted dataset build at {root}: "
            f"missing completion marker {COMPLETION_MARKER_NAME}"
        )

    partial_files = [str(p.relative_to(root)) for p in root.rglob("*.partial")]
    if partial_files:
        raise DatasetIntegrityError(
            f"Incomplete dataset build at {root}: leftover partial files {partial_files[:5]}"
        )

    with marker_path.open("r", encoding="utf-8") as f:
        marker = json.load(f)
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    if marker.get("status") != "complete":
        raise DatasetIntegrityError(
            f"Invalid completion marker status={marker.get('status')!r} at {marker_path}"
        )
    if marker.get("schema_version") != manifest.get("schema_version"):
        raise DatasetIntegrityError(
            f"Completion marker schema_version mismatch at {root}: "
            f"marker={marker.get('schema_version')!r} vs manifest={manifest.get('schema_version')!r}"
        )
    if marker.get("dataset_fingerprint") != manifest.get("dataset_fingerprint"):
        raise DatasetIntegrityError(
            f"Completion marker dataset_fingerprint mismatch at {root}"
        )
    if marker.get("split_fingerprints") != manifest.get("split_fingerprints"):
        raise DatasetIntegrityError(
            f"Completion marker split_fingerprints mismatch at {root}"
        )
    actual_manifest_sha = sha256_file(manifest_path)
    if marker.get("dataset_manifest_sha256") != actual_manifest_sha:
        raise DatasetIntegrityError(
            f"Completion marker dataset_manifest_sha256 mismatch at {root}: "
            f"marker={marker.get('dataset_manifest_sha256')} vs actual={actual_manifest_sha}"
        )

    return marker


def load_split_manifest(data_root: str | Path, partition: str) -> pa.Table:
    """Load ``manifests/<partition>.parquet`` from a verified dataset root."""
    if partition not in PARTITIONS:
        raise ValueError(f"Unknown partition {partition!r}; expected one of {PARTITIONS}")
    manifest_path = Path(data_root) / "manifests" / f"{partition}.parquet"
    return pq.read_table(manifest_path)


def format_fraction_tag(data_fraction: float) -> str:
    """Format a data fraction (e.g., 0.1 -> '10', 0.125 -> '12p5') for filenames."""
    pct = float(data_fraction) * 100.0
    if abs(pct - round(pct)) < 1e-9:
        return str(int(round(pct)))
    return f"{pct:g}".replace(".", "p")


def select_stratified_subset_indices(
    labels: Sequence[int],
    data_fraction: float,
    subset_seed: int = DEFAULT_SUBSET_SEED,
) -> List[int]:
    """Exact historical stratified subset selection using ``sklearn.train_test_split``."""
    if data_fraction <= 0.0 or data_fraction > 1.0:
        raise ValueError(f"data_fraction must be in (0, 1], got {data_fraction}")
    if data_fraction >= 1.0:
        return list(range(len(labels)))
    n_subset = int(len(labels) * data_fraction)
    if n_subset <= 0:
        raise ValueError(
            f"data_fraction={data_fraction} yields 0 samples from {len(labels)} train rows"
        )
    idx, _ = train_test_split(
        range(len(labels)),
        train_size=n_subset,
        random_state=subset_seed,
        stratify=list(labels),
    )
    return list(idx)


def compute_and_save_subset(
    data_root: str | Path,
    *,
    data_fraction: float,
    subset_seed: int = DEFAULT_SUBSET_SEED,
    save: bool = True,
) -> Dict[str, Any]:
    """Compute a reduced-data subset from ``manifests/train.parquet`` and optionally persist it."""
    root = Path(data_root)
    meta = load_dataset_metadata(root)
    train_table = load_split_manifest(root, "train")
    parent_fp = meta["split_fingerprints"]["train"]

    class_ids = train_table["class_id"].to_pylist()
    subset_indices = select_stratified_subset_indices(
        class_ids, data_fraction=data_fraction, subset_seed=subset_seed
    )

    subset_table_raw = train_table.take(subset_indices)
    sample_ids = subset_table_raw["sample_id"].to_pylist()
    subset_fp = compute_subset_fingerprint(
        sample_ids,
        data_fraction=data_fraction,
        subset_seed=subset_seed,
        parent_split_fingerprint=parent_fp,
    )

    subset_table = pa.Table.from_pydict(
        {
            "subset_position": list(range(len(subset_indices))),
            "train_row_index": subset_indices,
            "sample_id": sample_ids,
            "crop_filename": subset_table_raw["crop_filename"].to_pylist(),
            "hdf5_relpath": subset_table_raw["hdf5_relpath"].to_pylist(),
            "h5_index": subset_table_raw["h5_index"].to_pylist(),
            "class_id": subset_table_raw["class_id"].to_pylist(),
            "cell_type": subset_table_raw["cell_type"].to_pylist(),
            "source_image": subset_table_raw["source_image"].to_pylist(),
            "annotation_id": subset_table_raw["annotation_id"].to_pylist(),
        },
        schema=SUBSET_SCHEMA,
    )

    tag = format_fraction_tag(data_fraction)
    parquet_rel = f"subsets/train_frac{tag}_seed{subset_seed}.parquet"
    meta_rel = f"subsets/train_frac{tag}_seed{subset_seed}.json"

    info: Dict[str, Any] = {
        "data_fraction": float(data_fraction),
        "subset_seed": int(subset_seed),
        "num_samples": len(subset_indices),
        "parent_split_fingerprint": parent_fp,
        "dataset_fingerprint": meta["dataset_fingerprint"],
        "subset_fingerprint": subset_fp,
        "parquet_relpath": parquet_rel,
        "meta_relpath": meta_rel,
    }

    if save:
        parquet_path = root / parquet_rel
        meta_path = root / meta_rel
        write_parquet_atomic(subset_table, parquet_path)
        info["parquet_sha256"] = sha256_file(parquet_path)
        write_json_atomic(info, meta_path)

    return {**info, "table": subset_table}


def load_subset_manifest(subset_parquet_path: str | Path) -> pa.Table:
    """Load a persisted subset Parquet manifest."""
    return pq.read_table(Path(subset_parquet_path))
