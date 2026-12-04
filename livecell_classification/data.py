"""Dataset classes, transforms, and manifest/sample-list utilities.

The HDF5 layout matches the per-class crop files produced by the
verified dataset builder and segmentation-crop-checker pipeline::

    images[i]   : vlen uint8  (flattened pixel data)
    shapes[i]   : (H, W, C)   (per-crop shape)

Three explicit preprocessing modes are supported:

- ``legacy_stretch`` (mandatory default for matched benchmark remediation):
  direct stretch resize to ``(img_size, img_size)`` matching historical runs.
- ``fixed_scale_pad`` (opt-in for morphology-preserving / PhaseDINO evaluation):
  common isotropic scaling against a configurable reference canvas size
  (e.g., training-split-only p99 of ``max(H, W)``), centered on a black canvas,
  downscaling oversized cells to fit rather than cropping.
- ``aspect_ratio_pad`` (opt-in):
  isotropically resizes each cell so its longer side fits ``img_size``, then
  centers it on a black canvas (preserves aspect ratio but not relative cell size).
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

from livecell_classification.config import DEFAULT_SUBSET_SEED, PARTITIONS
from livecell_classification.dataset.manifest import (
    assert_dataset_complete,
    compute_subset_fingerprint,
    format_fraction_tag,
    load_dataset_metadata,
    load_split_manifest,
    load_subset_manifest,
    select_stratified_subset_indices,
)

Sample = Tuple[str, int, int]  # (hdf5_path, label, index_in_file)

PREPROCESSING_MODES: Tuple[str, ...] = ("legacy_stretch", "fixed_scale_pad", "aspect_ratio_pad")

NORM_PRESETS: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {
    "half": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


# ──────────────────────────────────────────────────────────────────────
# Datasets
# ──────────────────────────────────────────────────────────────────────

class HDF5CellDataset(Dataset):
    """Reads single-cell crop images from per-class HDF5 files.

    Parameters
    ----------
    samples : list[Sample]
        Each entry is ``(hdf5_path, label, index_in_file)``.
    transform : callable or None
        Torchvision transform applied to each PIL image.
    """

    def __init__(self, samples: List[Sample], transform=None) -> None:
        self.samples = samples
        self.transform = transform
        self._h5: Dict[str, h5py.File] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label, i = self.samples[idx]
        if path not in self._h5:
            self._h5[path] = h5py.File(path, "r")
        hf = self._h5[path]
        arr = hf["images"][i].reshape(hf["shapes"][i])
        img = Image.fromarray(arr)
        if self.transform:
            img = self.transform(img)
        return img, label

    def close(self) -> None:
        """Explicitly close all open HDF5 handles."""
        for f in self._h5.values():
            try:
                f.close()
            except Exception:
                pass
        self._h5 = {}

    def __del__(self) -> None:
        self.close()


@dataclass(frozen=True)
class ManifestSplitData:
    """Loaded canonical split or subset samples resolved against ``data_root``."""

    samples: List[Sample]
    sample_ids: List[str]
    class_ids: List[int]
    source_images: List[str]
    split_fingerprint: str
    dataset_fingerprint: str
    subset_fingerprint: Optional[str] = None


def load_manifest_samples(
    data_root: str | Path,
    partition: str,
    *,
    data_fraction: float = 1.0,
    subset_seed: int = DEFAULT_SUBSET_SEED,
    subset_parquet_path: Optional[str | Path] = None,
) -> ManifestSplitData:
    """Load ordered ``Sample`` tuples from canonical Parquet manifests.

    Resolves path-independent ``hdf5_relpath`` values against ``data_root``.
    """
    if partition not in PARTITIONS:
        raise ValueError(f"Unknown partition {partition!r}; expected one of {PARTITIONS}")

    root = Path(data_root)
    assert_dataset_complete(root)
    meta = load_dataset_metadata(root)
    split_fp = meta["split_fingerprints"][partition]
    ds_fp = meta["dataset_fingerprint"]

    if subset_parquet_path is None and partition == "train" and data_fraction < 1.0:
        cand = root / "subsets" / f"train_frac{format_fraction_tag(data_fraction)}_seed{subset_seed}.parquet"
        if cand.is_file():
            subset_parquet_path = cand

    subset_fp = None
    if subset_parquet_path is not None:
        if partition != "train":
            raise ValueError("subset_parquet_path is only valid for partition='train'")
        table = load_subset_manifest(subset_parquet_path)
        sub_meta_json = Path(subset_parquet_path).with_suffix(".json")
        if sub_meta_json.is_file():
            import json
            with sub_meta_json.open("r", encoding="utf-8") as f:
                subset_fp = json.load(f).get("subset_fingerprint")
    else:
        table = load_split_manifest(root, partition)
        if partition == "train" and data_fraction < 1.0:
            class_ids_full = table["class_id"].to_pylist()
            idx = select_stratified_subset_indices(
                class_ids_full, data_fraction=data_fraction, subset_seed=subset_seed
            )
            table = table.take(idx)

    relpaths = table["hdf5_relpath"].to_pylist()
    h5_indices = table["h5_index"].to_pylist()
    class_ids = table["class_id"].to_pylist()
    sample_ids = table["sample_id"].to_pylist()
    source_images = table["source_image"].to_pylist()

    if partition == "train" and data_fraction < 1.0 and subset_fp is None:
        subset_fp = compute_subset_fingerprint(
            sample_ids,
            data_fraction=data_fraction,
            subset_seed=subset_seed,
            parent_split_fingerprint=split_fp,
        )

    samples: List[Sample] = [
        (str(root / rel), int(cid), int(h5i))
        for rel, cid, h5i in zip(relpaths, class_ids, h5_indices)
    ]

    return ManifestSplitData(
        samples=samples,
        sample_ids=sample_ids,
        class_ids=class_ids,
        source_images=source_images,
        split_fingerprint=split_fp,
        dataset_fingerprint=ds_fp,
        subset_fingerprint=subset_fp,
    )


# ──────────────────────────────────────────────────────────────────────
# Legacy sample-list I/O (kept for backward compatibility)
# ──────────────────────────────────────────────────────────────────────

def load_sample_lists(path: str | Path) -> Dict:
    """Load sample lists from a legacy pickle."""
    with open(str(path), "rb") as f:
        return pickle.load(f)


def make_subset(
    samples: List[Sample],
    fraction: float,
    seed: int = DEFAULT_SUBSET_SEED,
) -> List[Sample]:
    """Return a stratified subset of *samples*."""
    if fraction >= 1.0:
        return samples
    n = int(len(samples) * fraction)
    labels = [s[1] for s in samples]
    idx, _ = train_test_split(
        range(len(samples)), train_size=n, random_state=seed, stratify=labels
    )
    return [samples[i] for i in idx]


# ──────────────────────────────────────────────────────────────────────
# Morphology-preserving FixedScalePad transform
# ──────────────────────────────────────────────────────────────────────

class FixedScalePad:
    """Isotropic scale-and-pad transform preserving aspect ratio and relative cell size.

    Scales native-resolution crops by ``target_size / ref_canvas_size`` and centers
    them on a ``(target_size, target_size)`` black RGB canvas. Oversized cells
    whose ``max(H, W) > ref_canvas_size`` are downscaled isotropically to fit
    inside the target canvas rather than cropped.
    """

    def __init__(
        self,
        target_size: int = 224,
        ref_canvas_size: float = 224.0,
        interpolation: int = Image.BILINEAR,
    ) -> None:
        if target_size <= 0:
            raise ValueError(f"target_size must be positive, got {target_size}")
        if ref_canvas_size <= 0:
            raise ValueError(f"ref_canvas_size must be positive, got {ref_canvas_size}")
        self.target_size = int(target_size)
        self.ref_canvas_size = float(ref_canvas_size)
        self.interpolation = interpolation
        self.base_scale = self.target_size / self.ref_canvas_size

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w <= 0 or h <= 0:
            raise ValueError(f"Cannot transform empty image with size {(w, h)}")

        max_side = max(w, h)
        if max_side > self.ref_canvas_size:
            eff_scale = self.target_size / float(max_side)
        else:
            eff_scale = self.base_scale

        new_w = max(1, min(self.target_size, int(round(w * eff_scale))))
        new_h = max(1, min(self.target_size, int(round(h * eff_scale))))

        resized = img.resize((new_w, new_h), resample=self.interpolation)
        canvas = Image.new("RGB", (self.target_size, self.target_size), (0, 0, 0))
        offset_x = (self.target_size - new_w) // 2
        offset_y = (self.target_size - new_h) // 2
        canvas.paste(resized, (offset_x, offset_y))
        return canvas

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(target_size={self.target_size}, "
            f"ref_canvas_size={self.ref_canvas_size}, interpolation={self.interpolation})"
        )


def resolve_fixed_scale_pad_metadata(
    data_root: str | Path,
    *,
    target_size: int = 224,
    ref_canvas_size: Optional[float] = None,
    partitions: Sequence[str] = PARTITIONS,
) -> Dict[str, Any]:
    """Resolve reference scale and record all oversized crop exceptions across splits.

    When ``ref_canvas_size`` is None, uses the training-split-only p99 of
    ``max(crop_height, crop_width)`` recorded in ``dataset_manifest.json``.
    """
    root = Path(data_root)
    assert_dataset_complete(root)
    meta = load_dataset_metadata(root)

    if ref_canvas_size is None:
        ref_val = meta.get("train_crop_size_stats", {}).get("max_side_p99")
        if ref_val is None or float(ref_val) <= 0:
            raise ValueError(
                "train_crop_size_stats.max_side_p99 missing or invalid in dataset_manifest.json"
            )
        resolved_ref = float(ref_val)
        ref_source = "train_split_p99_max_side"
    else:
        resolved_ref = float(ref_canvas_size)
        if resolved_ref <= 0:
            raise ValueError(f"ref_canvas_size must be positive, got {resolved_ref}")
        ref_source = "explicit"

    oversized_by_partition: Dict[str, Dict[str, Any]] = {}
    total_oversized = 0
    for part in partitions:
        tbl = load_split_manifest(root, part)
        sids = tbl["sample_id"].to_pylist()
        hs = tbl["crop_height"].to_pylist()
        ws = tbl["crop_width"].to_pylist()

        exceptions = []
        for sid, h, w in zip(sids, hs, ws):
            max_side = max(int(h), int(w))
            if max_side > resolved_ref:
                exceptions.append({
                    "sample_id": sid,
                    "crop_height": int(h),
                    "crop_width": int(w),
                    "max_side": max_side,
                    "effective_scale": float(target_size) / float(max_side),
                })

        total_oversized += len(exceptions)
        oversized_by_partition[part] = {
            "count": len(exceptions),
            "total": tbl.num_rows,
            "fraction": (len(exceptions) / tbl.num_rows) if tbl.num_rows > 0 else 0.0,
            "sample_ids": [e["sample_id"] for e in exceptions],
            "exceptions": exceptions,
        }

    return {
        "preprocessing_mode": "fixed_scale_pad",
        "target_size": int(target_size),
        "ref_canvas_size": resolved_ref,
        "ref_source": ref_source,
        "common_isotropic_scale": float(target_size) / resolved_ref,
        "oversized_policy": "downscale_to_fit",
        "pad_fill_rgb": [0, 0, 0],
        "dataset_fingerprint": meta["dataset_fingerprint"],
        "total_oversized_exceptions": total_oversized,
        "by_partition": oversized_by_partition,
    }


# ──────────────────────────────────────────────────────────────────────
# Transforms
# ──────────────────────────────────────────────────────────────────────

class AspectRatioPad:
    """Isotropically resize each crop to fit ``target_size`` and center on a black canvas.

    Preserves per-cell aspect ratio without preserving relative cell size across crops.
    """

    def __init__(
        self,
        target_size: int = 224,
        interpolation: int = Image.BILINEAR,
    ) -> None:
        if target_size <= 0:
            raise ValueError(f"target_size must be positive, got {target_size}")
        self.target_size = int(target_size)
        self.interpolation = interpolation

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w <= 0 or h <= 0:
            raise ValueError(f"Cannot transform empty image with size {(w, h)}")

        scale = self.target_size / float(max(w, h))
        new_w = max(1, min(self.target_size, int(round(w * scale))))
        new_h = max(1, min(self.target_size, int(round(h * scale))))

        resized = img.resize((new_w, new_h), resample=self.interpolation)
        canvas = Image.new("RGB", (self.target_size, self.target_size), (0, 0, 0))
        offset_x = (self.target_size - new_w) // 2
        offset_y = (self.target_size - new_h) // 2
        canvas.paste(resized, (offset_x, offset_y))
        return canvas

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(target_size={self.target_size}, "
            f"interpolation={self.interpolation})"
        )


def resolve_normalization(
    norm_preset: Optional[str] = None,
    norm_mean: Optional[Sequence[float]] = None,
    norm_std: Optional[Sequence[float]] = None,
) -> Tuple[List[float], List[float]]:
    """Resolve channel mean/std from explicit sequences or a named preset."""
    if norm_mean is not None or norm_std is not None:
        if norm_mean is None or norm_std is None or len(norm_mean) != 3 or len(norm_std) != 3:
            raise ValueError("Both norm_mean and norm_std must be 3-element sequences when specified")
        return [float(x) for x in norm_mean], [float(x) for x in norm_std]

    key = norm_preset or "half"
    if key not in NORM_PRESETS:
        raise ValueError(f"Unknown norm_preset={key!r}; expected one of {tuple(NORM_PRESETS.keys())}")
    mean, std = NORM_PRESETS[key]
    return list(mean), list(std)


def _validate_preprocessing_mode(
    preprocessing_mode: str,
    ref_canvas_size: Optional[float],
) -> None:
    if preprocessing_mode not in PREPROCESSING_MODES:
        raise ValueError(
            f"Unknown preprocessing_mode={preprocessing_mode!r}; "
            f"expected one of {PREPROCESSING_MODES}"
        )
    if preprocessing_mode == "fixed_scale_pad" and (
        ref_canvas_size is None or ref_canvas_size <= 0
    ):
        raise ValueError(
            "preprocessing_mode='fixed_scale_pad' requires a positive ref_canvas_size"
        )


def _build_resize_op(
    img_size: int,
    interp: int,
    preprocessing_mode: str,
    ref_canvas_size: Optional[float],
):
    _validate_preprocessing_mode(preprocessing_mode, ref_canvas_size)
    if preprocessing_mode == "legacy_stretch":
        return transforms.Resize((img_size, img_size), interpolation=interp)
    if preprocessing_mode == "fixed_scale_pad":
        return FixedScalePad(
            target_size=img_size,
            ref_canvas_size=float(ref_canvas_size),
            interpolation=interp,
        )
    return AspectRatioPad(target_size=img_size, interpolation=interp)


def make_train_transform(
    img_size: int = 224,
    rot_deg: int = 10,
    teacher_max: bool = False,
    *,
    preprocessing_mode: str = "legacy_stretch",
    ref_canvas_size: Optional[float] = None,
    norm_preset: Optional[str] = None,
    norm_mean: Optional[Sequence[float]] = None,
    norm_std: Optional[Sequence[float]] = None,
) -> transforms.Compose:
    """Training transform with configurable augmentation, preprocessing, and normalization.

    ``preprocessing_mode='legacy_stretch'`` (default) reproduces the exact
    historical benchmark preprocessing.
    """
    interp = Image.BICUBIC if teacher_max else Image.BILINEAR
    resize_op = _build_resize_op(img_size, interp, preprocessing_mode, ref_canvas_size)
    mean, std = resolve_normalization(norm_preset, norm_mean, norm_std)

    ops = [resize_op, transforms.RandomHorizontalFlip()]
    if teacher_max:
        ops.append(transforms.RandomVerticalFlip())
        ops.append(transforms.ColorJitter(contrast=0.2))
    ops.extend([
        transforms.RandomRotation(rot_deg),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return transforms.Compose(ops)


def make_eval_transform(
    img_size: int = 224,
    teacher_max: bool = False,
    *,
    preprocessing_mode: str = "legacy_stretch",
    ref_canvas_size: Optional[float] = None,
    norm_preset: Optional[str] = None,
    norm_mean: Optional[Sequence[float]] = None,
    norm_std: Optional[Sequence[float]] = None,
) -> transforms.Compose:
    """Evaluation transform: resize (or pad) and normalise only."""
    interp = Image.BICUBIC if teacher_max else Image.BILINEAR
    resize_op = _build_resize_op(img_size, interp, preprocessing_mode, ref_canvas_size)
    mean, std = resolve_normalization(norm_preset, norm_mean, norm_std)

    return transforms.Compose([
        resize_op,
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
