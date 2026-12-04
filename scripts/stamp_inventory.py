#!/usr/bin/env python3
"""Stamp a machine-readable experiment inventory with dataset/subset fingerprints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from livecell_classification.dataset.manifest import (
    assert_dataset_complete,
    format_fraction_tag,
    load_dataset_metadata,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Stamp real dataset_fingerprint and subset_fingerprints into an experiment inventory."
    )
    ap.add_argument("--data-root", required=True, help="Verified LIVECell dataset root.")
    ap.add_argument("--inventory", required=True, help="Input experiment inventory JSON.")
    ap.add_argument("--out-json", required=True, help="Output stamped inventory JSON path.")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    root = Path(args.data_root)
    assert_dataset_complete(root)
    ds_meta = load_dataset_metadata(root)
    ds_fp = ds_meta["dataset_fingerprint"]

    inv_path = Path(args.inventory)
    inv: Dict[str, Any] = json.loads(inv_path.read_text(encoding="utf-8"))
    inv["dataset_fingerprint"] = ds_fp
    inv["split_fingerprints"] = ds_meta.get("split_fingerprints")

    # Pre-load subset sidecars if available
    subset_cache: Dict[str, str] = {}
    for run in inv.get("runs", []):
        run["dataset_fingerprint"] = ds_fp
        raw_frac = run.get("data_fraction")
        if raw_frac is not None and float(raw_frac) < 1.0:
            frac = float(raw_frac)
            seed = int(run.get("subset_seed") or 123)
            tag = f"{format_fraction_tag(frac)}_seed{seed}"
            if tag not in subset_cache:
                sub_json = root / "subsets" / f"train_frac{tag}.json"
                if sub_json.is_file():
                    sub_data = json.loads(sub_json.read_text(encoding="utf-8"))
                    subset_cache[tag] = sub_data.get("subset_fingerprint", "")
            if subset_cache.get(tag):
                run["subset_fingerprint"] = subset_cache[tag]

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(inv, indent=2) + "\n", encoding="utf-8")
    print(f"Stamped {len(inv.get('runs', []))} runs with dataset_fingerprint={ds_fp} -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
