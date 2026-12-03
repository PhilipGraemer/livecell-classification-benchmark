#!/usr/bin/env python3
"""Independently audit a verified LIVECell dataset directory (strictly read-only)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from livecell_classification.dataset import DatasetIntegrityError, audit_verified_dataset


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Read-only integrity audit for a verified LIVECell dataset."
    )
    ap.add_argument(
        "--data-root",
        required=True,
        help="Path to the verified dataset root containing dataset_manifest.json.",
    )
    ap.add_argument(
        "--no-check-canonical-counts",
        action="store_true",
        help="Disable exact canonical LIVECell count assertions (for synthetic fixtures only).",
    )
    ap.add_argument(
        "--skip-file-hashes",
        action="store_true",
        help="Skip SHA-256 verification of HDF5 and Parquet files.",
    )
    ap.add_argument(
        "--skip-pixel-checks",
        action="store_true",
        help="Skip per-sample HDF5 vlen pixel buffer shape checks.",
    )
    ap.add_argument(
        "--max-pixel-checks-per-file",
        type=int,
        default=None,
        help="Optional cap on pixel buffer checks per HDF5 file.",
    )
    ap.add_argument(
        "--annotations-dir",
        default=None,
        help="Optional directory with livecell_coco_{train,val,test}.json for independent COCO verification.",
    )
    ap.add_argument(
        "--train-val-images-dir",
        default=None,
        help="Root directory of train/val TIFFs (required when --verify-pixel-reconstruction > 0).",
    )
    ap.add_argument(
        "--test-images-dir",
        default=None,
        help="Root directory of test TIFFs (required when --verify-pixel-reconstruction > 0).",
    )
    ap.add_argument(
        "--verify-pixel-reconstruction",
        type=int,
        default=0,
        help="Number of crops to independently reconstruct from source TIFFs and compare against HDF5 (default: 0).",
    )
    ap.add_argument(
        "--pixel-check-seed",
        type=int,
        default=123,
        help="Random seed for sampled pixel reconstruction checks (default: 123).",
    )
    ap.add_argument(
        "--report-out",
        default=None,
        help="Optional path to write the JSON audit report.",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    try:
        report = audit_verified_dataset(
            args.data_root,
            check_canonical_counts=not args.no_check_canonical_counts,
            verify_file_hashes=not args.skip_file_hashes,
            verify_pixel_shapes=not args.skip_pixel_checks,
            max_pixel_checks_per_file=args.max_pixel_checks_per_file,
            annotations_dir=args.annotations_dir,
            train_val_images_dir=args.train_val_images_dir,
            test_images_dir=args.test_images_dir,
            pixel_reconstruction_samples=args.verify_pixel_reconstruction,
            pixel_check_seed=args.pixel_check_seed,
        )
    except DatasetIntegrityError as exc:
        print(f"[AUDIT FAILED]\n{exc}", file=sys.stderr)
        return 1

    if args.report_out:
        out_path = Path(args.report_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
