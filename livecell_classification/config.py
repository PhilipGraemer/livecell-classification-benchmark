"""Shared constants and defaults for the classification benchmark."""

from __future__ import annotations

from typing import Dict, List, Tuple

CELL_TYPES: List[str] = [
    "A172", "BT474", "BV2", "Huh7", "MCF7", "SHSY5Y", "SKOV3", "SkBr3"
]
NUM_CLASSES: int = len(CELL_TYPES)

PARTITIONS: Tuple[str, ...] = ("train", "val", "test")

CANONICAL_EXPECTED_COUNTS: Dict[str, Dict[str, int]] = {
    "train": {"images": 3158, "crops": 1016866},
    "val": {"images": 569, "crops": 183320},
    "test": {"images": 1512, "crops": 462261},
}
CANONICAL_TOTAL_IMAGES: int = 5239
CANONICAL_TOTAL_CROPS: int = 1662447

DEFAULT_SUBSET_SEED: int = 123
DATASET_SCHEMA_VERSION: str = "2.0"

# Parameters excluded from weight decay in all optimiser configurations.
NO_DECAY_KEYWORDS: Tuple[str, ...] = ("bias", "norm", "cls_token", "pos_embed")
