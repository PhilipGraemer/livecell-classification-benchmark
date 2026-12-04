#!/usr/bin/env python3
"""Collect, validate, deduplicate, and aggregate completed classification or distillation runs."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from livecell_classification.collector import (
    DuplicateRunError,
    collect_results,
    write_collection_outputs,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Collect and aggregate verified classification/distillation results across seeds."
    )
    ap.add_argument(
        "--results-dirs",
        nargs="+",
        required=True,
        help="One or more experiment output root directories to scan recursively.",
    )
    ap.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for collected_summary.json, per_run_results.csv, and aggregated_results.csv.",
    )
    ap.add_argument(
        "--inventory",
        default=None,
        help="Optional experiment inventory JSON to detect missing expected runs.",
    )
    ap.add_argument(
        "--eval-filename",
        default="eval_results.json",
        help="Evaluation JSON filename inside each run dir (default: eval_results.json).",
    )
    ap.add_argument(
        "--fail-on-incomplete",
        action="store_true",
        help="Exit non-zero if any incomplete or missing expected runs are detected.",
    )
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    try:
        summary = collect_results(
            args.results_dirs,
            inventory_path=args.inventory,
            eval_filename=args.eval_filename,
        )
    except DuplicateRunError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2

    paths = write_collection_outputs(summary, args.out_dir)
    print(
        json.dumps(
            {
                "n_completed": summary["n_completed"],
                "n_incomplete": summary["n_incomplete"],
                "n_missing": summary["n_missing"],
                "n_aggregated_groups": len(summary["aggregated"]),
                "outputs": {k: str(v) for k, v in paths.items()},
            },
            indent=2,
        )
    )

    if args.fail_on_incomplete and (summary["n_incomplete"] > 0 or summary["n_missing"] > 0):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
