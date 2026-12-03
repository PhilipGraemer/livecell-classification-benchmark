#!/usr/bin/env python3
"""Build the verified 24-file LIVECell HDF5 dataset, Parquet manifests, and audit report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from livecell_classification.config import DEFAULT_SUBSET_SEED
from livecell_classification.data import resolve_fixed_scale_pad_metadata
from livecell_classification.dataset import (
    DatasetIntegrityError,
    build_verified_dataset,
)
from livecell_classification.dataset.manifest import write_json_atomic


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Build verified image-disjoint LIVECell HDF5 dataset and Parquet manifests."
    )
    ap.add_argument(
        "--annotations-dir",
        required=True,
        help="Directory containing livecell_coco_{train,val,test}.json.",
    )
    ap.add_argument(
        "--train-val-images-dir",
        required=True,
        help="Root directory containing LIVECell train/val source TIFF images.",
    )
    ap.add_argument(
        "--test-images-dir",
        required=True,
        help="Root directory containing LIVECell test source TIFF images.",
    )
    ap.add_argument(
        "--output-dir",
        required=True,
        help="Target output directory for the verified dataset.",
    )
    ap.add_argument(
        "--subset-fractions",
        nargs="*",
        type=float,
        default=[0.1],
        help="Reduced-data training fractions to persist (default: 0.1).",
    )
    ap.add_argument(
        "--subset-seed",
        type=int,
        default=DEFAULT_SUBSET_SEED,
        help="Stratified subset seed (default: 123).",
    )
    ap.add_argument(
        "--no-check-canonical-counts",
        action="store_true",
        help="Disable exact canonical LIVECell count assertions (for synthetic fixtures only).",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing dataset in --output-dir.",
    )
    ap.add_argument(
        "--no-audit",
        action="store_true",
        help="Skip post-build independent audit.",
    )
    ap.add_argument(
        "--progress",
        action="store_true",
        help="Show per-class tqdm progress bars.",
    )
    ap.add_argument(
        "--write-fixed-scale-pad-meta",
        action="store_true",
        help="Optionally record fixed_scale_pad (train p99) scale & oversized exceptions metadata.",
    )
    ap.add_argument(
        "--target-size",
        type=int,
        default=224,
        help="Target canvas size when --write-fixed-scale-pad-meta is enabled (default: 224).",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    try:
        meta = build_verified_dataset(
            annotations_dir=args.annotations_dir,
            train_val_images_dir=args.train_val_images_dir,
            test_images_dir=args.test_images_dir,
            output_dir=args.output_dir,
            check_canonical_counts=not args.no_check_canonical_counts,
            subset_fractions=args.subset_fractions,
            subset_seed=args.subset_seed,
            overwrite=args.overwrite,
            show_progress=args.progress,
            run_audit=not args.no_audit,
        )
    except (DatasetIntegrityError, FileExistsError) as exc:
        print(f"[ERROR] Dataset build failed:\n{exc}", file=sys.stderr)
        return 1

    if args.write_fixed_scale_pad_meta:
        fsp_meta = resolve_fixed_scale_pad_metadata(
            args.output_dir,
            target_size=args.target_size,
            ref_canvas_size=None,
        )
        write_json_atomic(
            fsp_meta,
            Path(args.output_dir) / "manifests" / f"fixed_scale_pad_t{args.target_size}.json",
        )

    summary = {
        "output_dir": str(args.output_dir),
        "dataset_fingerprint": meta["dataset_fingerprint"],
        "split_fingerprints": meta["split_fingerprints"],
        "counts": meta["counts"],
        "overlap_resolution": {
            "shared_train_val_source_images_count": meta["overlap_resolution"][
                "shared_train_val_source_images_count"
            ],
            "reassigned_train_annotations_to_val": meta["overlap_resolution"][
                "reassigned_train_annotations_to_val"
            ],
        },
        "train_crop_size_p99": meta["train_crop_size_stats"]["max_side_p99"],
        "subsets": meta.get("subsets", []),
        "audit_passed": meta.get("audit_passed"),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
