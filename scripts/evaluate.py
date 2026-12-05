#!/usr/bin/env python3
"""Standalone evaluation CLI for trained LIVECell classification checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import torch

from livecell_classification.data import NORM_PRESETS, PREPROCESSING_MODES
from livecell_classification.run_io import ConfigMismatchError, RunDirectoryConflictError

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.train import run_eval, select_amp_dtype


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Evaluate a trained LIVECell classification run directory on the verified test split."
    )
    ap.add_argument("--run-dir", required=True, help="Trained run directory containing train_meta.json and checkpoint.")
    ap.add_argument("--data-root", required=True, help="Verified LIVECell dataset root.")
    ap.add_argument("--model", default=None, help="Model name (verified against train_meta.json).")
    ap.add_argument("--checkpoint", default="best_model.pth", help="Checkpoint filename inside --run-dir.")
    ap.add_argument("--teacher-logits-test", default=None, help="Optional verified teacher test logits HDF5.")
    ap.add_argument("--save-predictions", action="store_true", help="Export per-sample test_predictions.parquet.")
    ap.add_argument("--preprocessing-mode", choices=PREPROCESSING_MODES, default=None)
    ap.add_argument("--ref-canvas-size", type=float, default=None)
    ap.add_argument("--norm-preset", choices=tuple(NORM_PRESETS.keys()), default=None)
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--patch-size-override", type=int, default=None)
    ap.add_argument("--global-pool", default=None)
    ap.add_argument("--expected-config-fingerprint", default=None)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--prefer-bf16", type=int, default=1)
    ap.add_argument("--do-timing", type=int, default=0)
    ap.add_argument("--timing-batch-sizes", nargs="+", type=int, default=[1, 128])
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir)
    meta_path = run_dir / "train_meta.json"
    if not meta_path.is_file():
        print(f"[error] Missing {meta_path}", file=sys.stderr)
        return 1

    train_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model_name = args.model or train_meta.get("model")
    if not model_name:
        print("[error] Could not infer model name from train_meta.json; pass --model", file=sys.stderr)
        return 1

    img_size = int(args.img_size if args.img_size is not None else train_meta.get("img_size", 224))
    use_amp = bool(args.amp) and torch.cuda.is_available()
    amp_dtype = select_amp_dtype(bool(args.prefer_bf16)) if use_amp else torch.float16

    try:
        res = run_eval(
            model_name=model_name,
            out_dir=str(run_dir),
            data_root=args.data_root,
            cache_dir=None,
            img_size=img_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            do_timing=bool(args.do_timing),
            timing_batch_sizes=args.timing_batch_sizes,
            timing_warmup=80,
            timing_num_blocks=30,
            timing_iters_per_block=20,
            e2e_warmup_batches=10,
            e2e_max_timed_batches=50,
            checkpoint_name=args.checkpoint,
            teacher_logits_test=args.teacher_logits_test,
            preprocessing_mode=args.preprocessing_mode,
            ref_canvas_size=args.ref_canvas_size,
            norm_preset=args.norm_preset,
            global_pool=args.global_pool,
            patch_size_override=args.patch_size_override,
            expected_config_fingerprint=args.expected_config_fingerprint,
            save_predictions=bool(args.save_predictions),
        )
    except (FileNotFoundError, RunDirectoryConflictError, ConfigMismatchError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    if res is None:
        return 1
    print(json.dumps({k: res.get(k) for k in ("model", "test_accuracy", "macro_f1", "ece", "predictions_parquet")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
