#!/usr/bin/env python3
"""Compare two models via source-image-clustered paired bootstrap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from livecell_classification.stats import clustered_paired_bootstrap, load_predictions_parquet


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Run source-image-clustered paired bootstrap between two prediction Parquet files."
    )
    ap.add_argument("--preds-a", required=True, help="Baseline model test_predictions.parquet.")
    ap.add_argument("--preds-b", required=True, help="Comparison model test_predictions.parquet.")
    ap.add_argument("--name-a", default="model_a")
    ap.add_argument("--name-b", default="model_b")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default=None, help="Optional path to save bootstrap JSON report.")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    pa = load_predictions_parquet(args.preds_a)
    pb = load_predictions_parquet(args.preds_b)
    result = clustered_paired_bootstrap(pa, pb, n_boot=args.n_boot, seed=args.seed)
    payload = {"name_a": args.name_a, "name_b": args.name_b, **result}

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
