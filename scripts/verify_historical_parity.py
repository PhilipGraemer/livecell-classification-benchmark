#!/usr/bin/env python3
"""Read-only parity check comparing a verified dataset against historical ARCHIE HDF5s.

Intended for execution on ARCHIE against existing historical ``<CellType>.h5``
and ``<CellType>_test.h5`` files without modifying any historical data.

1. Exact ordered crop-by-crop parity for train+val combined (sorted
   lexicographically by ``crop_filename``) on classes whose historical HDF5s
   followed lexicographic order (``Huh7``, ``SKOV3``).
2. Exact ordered crop-by-crop parity on the official test partition
   (``<CellType>_test.h5``) across all 8 classes.
3. Optional order-independent multiset parity check (pixel SHA-256 + shape
   counts) for classes whose historical ZIP archive order differed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np

from livecell_classification.config import CELL_TYPES
from livecell_classification.dataset.manifest import load_split_manifest


def _decode_str(val: Any) -> str:
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8")
    return str(val)


def _check_trainval_ordered_class(
    verified_root: Path,
    hist_dir: Path,
    cell_type: str,
    *,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Compare verified train+val (sorted lexicographically) vs historical <CT>.h5."""
    hist_h5 = hist_dir / f"{cell_type}.h5"
    if not hist_h5.is_file():
        return {"cell_type": cell_type, "passed": False, "error": f"Missing historical file: {hist_h5}"}

    # Gather verified train + val rows for this class and sort lexicographically by crop_filename.
    rows: List[Tuple[str, str, int]] = []
    for part in ("train", "val"):
        tbl = load_split_manifest(verified_root, part)
        cts = tbl["cell_type"].to_pylist()
        fnames = tbl["crop_filename"].to_pylist()
        rels = tbl["hdf5_relpath"].to_pylist()
        idxs = tbl["h5_index"].to_pylist()
        for ct, fn, rel, idx in zip(cts, fnames, rels, idxs):
            if ct == cell_type:
                rows.append((fn, rel, int(idx)))

    rows.sort(key=lambda r: r[0])

    with h5py.File(hist_h5, "r") as hf_hist:
        hist_n = int(hf_hist["images"].shape[0])
        if hist_n != len(rows):
            return {
                "cell_type": cell_type,
                "passed": False,
                "error": f"Count mismatch: historical={hist_n}, verified_trainval={len(rows)}",
            }

        n_check = hist_n if max_samples is None or max_samples <= 0 else min(hist_n, int(max_samples))
        step = 1 if n_check == hist_n else max(1, hist_n // n_check)
        check_indices = list(range(0, hist_n, step))[:n_check]

        h5_cache: Dict[str, h5py.File] = {}
        shape_mismatches = 0
        pixel_mismatches = 0
        first_mismatch: Optional[Dict[str, Any]] = None

        try:
            for pos in check_indices:
                fn, rel, v_idx = rows[pos]
                if rel not in h5_cache:
                    h5_cache[rel] = h5py.File(verified_root / rel, "r")
                hf_v = h5_cache[rel]

                v_shape = tuple(int(x) for x in hf_v["shapes"][v_idx])
                h_shape = tuple(int(x) for x in hf_hist["shapes"][pos])
                if v_shape != h_shape:
                    shape_mismatches += 1
                    if first_mismatch is None:
                        first_mismatch = {
                            "index": pos,
                            "crop_filename": fn,
                            "reason": f"shape mismatch: verified={v_shape} vs historical={h_shape}",
                        }
                    continue

                v_pix = hf_v["images"][v_idx]
                h_pix = hf_hist["images"][pos]
                if not np.array_equal(v_pix, h_pix):
                    pixel_mismatches += 1
                    if first_mismatch is None:
                        first_mismatch = {
                            "index": pos,
                            "crop_filename": fn,
                            "reason": "pixel array mismatch",
                        }
        finally:
            for f in h5_cache.values():
                f.close()

    passed = (shape_mismatches == 0) and (pixel_mismatches == 0)
    return {
        "cell_type": cell_type,
        "mode": "ordered_trainval",
        "total_crops": hist_n,
        "checked_crops": len(check_indices),
        "shape_mismatches": shape_mismatches,
        "pixel_mismatches": pixel_mismatches,
        "first_mismatch": first_mismatch,
        "passed": passed,
    }


def _check_test_ordered_class(
    verified_root: Path,
    hist_dir: Path,
    cell_type: str,
    *,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Compare verified hdf5/test/<CT>.h5 vs historical <CT>_test.h5."""
    ver_h5 = verified_root / "hdf5" / "test" / f"{cell_type}.h5"
    hist_h5 = hist_dir / f"{cell_type}_test.h5"
    if not ver_h5.is_file():
        return {"cell_type": cell_type, "passed": False, "error": f"Missing verified file: {ver_h5}"}
    if not hist_h5.is_file():
        return {"cell_type": cell_type, "passed": False, "error": f"Missing historical file: {hist_h5}"}

    with h5py.File(ver_h5, "r") as hf_v, h5py.File(hist_h5, "r") as hf_h:
        v_n = int(hf_v["images"].shape[0])
        h_n = int(hf_h["images"].shape[0])
        if v_n != h_n:
            return {
                "cell_type": cell_type,
                "mode": "ordered_test",
                "passed": False,
                "error": f"Count mismatch: verified={v_n}, historical={h_n}",
            }

        n_check = v_n if max_samples is None or max_samples <= 0 else min(v_n, int(max_samples))
        step = 1 if n_check == v_n else max(1, v_n // n_check)
        check_indices = list(range(0, v_n, step))[:n_check]

        has_hist_fnames = "filenames" in hf_h
        fname_mismatches = 0
        shape_mismatches = 0
        pixel_mismatches = 0
        first_mismatch: Optional[Dict[str, Any]] = None

        for pos in check_indices:
            v_fn = _decode_str(hf_v["filenames"][pos])
            if has_hist_fnames:
                h_fn = _decode_str(hf_h["filenames"][pos])
                if v_fn != h_fn:
                    fname_mismatches += 1
                    if first_mismatch is None:
                        first_mismatch = {
                            "index": pos,
                            "reason": f"filename mismatch: verified={v_fn!r} vs historical={h_fn!r}",
                        }
                    continue

            v_shape = tuple(int(x) for x in hf_v["shapes"][pos])
            h_shape = tuple(int(x) for x in hf_h["shapes"][pos])
            if v_shape != h_shape:
                shape_mismatches += 1
                if first_mismatch is None:
                    first_mismatch = {
                        "index": pos,
                        "crop_filename": v_fn,
                        "reason": f"shape mismatch: verified={v_shape} vs historical={h_shape}",
                    }
                continue

            if not np.array_equal(hf_v["images"][pos], hf_h["images"][pos]):
                pixel_mismatches += 1
                if first_mismatch is None:
                    first_mismatch = {
                        "index": pos,
                        "crop_filename": v_fn,
                        "reason": "pixel array mismatch",
                    }

    passed = (fname_mismatches == 0) and (shape_mismatches == 0) and (pixel_mismatches == 0)
    return {
        "cell_type": cell_type,
        "mode": "ordered_test",
        "total_crops": v_n,
        "checked_crops": len(check_indices),
        "filename_mismatches": fname_mismatches,
        "shape_mismatches": shape_mismatches,
        "pixel_mismatches": pixel_mismatches,
        "first_mismatch": first_mismatch,
        "passed": passed,
    }


def _check_trainval_multiset_class(
    verified_root: Path,
    hist_dir: Path,
    cell_type: str,
) -> Dict[str, Any]:
    """Compare order-independent (shape, pixel_sha256) multiset for train+val."""
    hist_h5 = hist_dir / f"{cell_type}.h5"
    if not hist_h5.is_file():
        return {"cell_type": cell_type, "passed": False, "error": f"Missing historical file: {hist_h5}"}

    ver_counter: Counter[Tuple[Tuple[int, int, int], str]] = Counter()
    for part in ("train", "val"):
        ver_h5 = verified_root / "hdf5" / part / f"{cell_type}.h5"
        with h5py.File(ver_h5, "r") as hf_v:
            n = int(hf_v["images"].shape[0])
            shapes = hf_v["shapes"][:]
            dset = hf_v["images"]
            for i in range(n):
                sh = tuple(int(x) for x in shapes[i])
                digest = hashlib.sha256(dset[i].tobytes()).hexdigest()
                ver_counter[(sh, digest)] += 1

    hist_counter: Counter[Tuple[Tuple[int, int, int], str]] = Counter()
    with h5py.File(hist_h5, "r") as hf_h:
        n = int(hf_h["images"].shape[0])
        shapes = hf_h["shapes"][:]
        dset = hf_h["images"]
        for i in range(n):
            sh = tuple(int(x) for x in shapes[i])
            digest = hashlib.sha256(dset[i].tobytes()).hexdigest()
            hist_counter[(sh, digest)] += 1

    ver_only = sum((ver_counter - hist_counter).values())
    hist_only = sum((hist_counter - ver_counter).values())
    passed = (ver_only == 0) and (hist_only == 0)
    return {
        "cell_type": cell_type,
        "mode": "multiset_trainval",
        "verified_total": sum(ver_counter.values()),
        "historical_total": sum(hist_counter.values()),
        "verified_only_count": ver_only,
        "historical_only_count": hist_only,
        "passed": passed,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Read-only historical parity verification against ARCHIE HDF5 files."
    )
    ap.add_argument("--verified-dir", required=True, help="Path to new verified dataset root.")
    ap.add_argument(
        "--historical-cells-dir",
        required=True,
        help="Path to historical LIVECell/Cells directory containing <CT>.h5 / <CT>_test.h5.",
    )
    ap.add_argument(
        "--classes",
        nargs="*",
        default=["Huh7", "SKOV3"],
        help="Train+val classes to check in exact lexicographic order (default: Huh7 SKOV3).",
    )
    ap.add_argument(
        "--no-check-test",
        action="store_true",
        help="Skip checking <CellType>_test.h5 files.",
    )
    ap.add_argument(
        "--test-classes",
        nargs="*",
        default=list(CELL_TYPES),
        help="Test classes to check in exact order (default: all 8).",
    )
    ap.add_argument(
        "--check-multiset-classes",
        nargs="*",
        default=[],
        help="Optional train+val classes to check via order-independent pixel-SHA256 multiset.",
    )
    ap.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on checked samples per file (default: check all).",
    )
    ap.add_argument("--report-out", default=None, help="Optional path to save JSON report.")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    verified_root = Path(args.verified_dir)
    hist_dir = Path(args.historical_cells_dir)

    results: Dict[str, Any] = {
        "verified_dir": str(verified_root),
        "historical_cells_dir": str(hist_dir),
        "ordered_trainval": [],
        "ordered_test": [],
        "multiset_trainval": [],
    }

    all_passed = True
    for ct in args.classes:
        res = _check_trainval_ordered_class(
            verified_root, hist_dir, ct, max_samples=args.max_samples
        )
        results["ordered_trainval"].append(res)
        all_passed = all_passed and bool(res["passed"])

    if not args.no_check_test:
        for ct in args.test_classes:
            res = _check_test_ordered_class(
                verified_root, hist_dir, ct, max_samples=args.max_samples
            )
            results["ordered_test"].append(res)
            all_passed = all_passed and bool(res["passed"])

    for ct in args.check_multiset_classes:
        res = _check_trainval_multiset_class(verified_root, hist_dir, ct)
        results["multiset_trainval"].append(res)
        all_passed = all_passed and bool(res["passed"])

    results["passed"] = all_passed

    if args.report_out:
        out_path = Path(args.report_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
            f.write("\n")

    print(json.dumps(results, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
