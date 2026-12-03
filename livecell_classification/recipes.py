"""Loader and provenance checks for recovered historical and template recipes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def default_inventory_path() -> Path:
    """Return the path to ``configs/historical_recipes_inventory.json``."""
    return Path(__file__).resolve().parent.parent / "configs" / "historical_recipes_inventory.json"


def load_recipes_inventory(path: str | Path | None = None) -> Dict[str, Any]:
    """Load the machine-readable historical experimental recipes inventory."""
    inv_path = Path(path) if path is not None else default_inventory_path()
    with inv_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def list_recipes(path: str | Path | None = None) -> List[Dict[str, str]]:
    """Return a concise summary list of all recipes and their verification status."""
    inv = load_recipes_inventory(path)
    out: List[Dict[str, str]] = []
    for rid, entry in inv.get("recipes", {}).items():
        out.append({
            "recipe_id": rid,
            "protocol_class": entry.get("protocol_class", ""),
            "source_script": entry.get("source_script", ""),
            "verification_status": entry.get("verification_status", ""),
            "model_name": str(entry.get("config", {}).get("model_name")),
        })
    return out


def get_recipe(
    recipe_id: str,
    *,
    path: str | Path | None = None,
    allow_unresolved: bool = False,
) -> Dict[str, Any]:
    """Fetch a recipe entry by ID, refusing unresolved entries unless explicitly allowed."""
    inv = load_recipes_inventory(path)
    recipes = inv.get("recipes", {})
    if recipe_id not in recipes:
        available = ", ".join(sorted(recipes.keys()))
        raise KeyError(f"Unknown recipe_id={recipe_id!r}. Available recipes: {available}")

    entry = recipes[recipe_id]
    status = entry.get("verification_status")
    if status == "unresolved_script_not_staged" and not allow_unresolved:
        notes = "; ".join(entry.get("unresolved_notes", []))
        raise ValueError(
            f"Recipe {recipe_id!r} is unresolved ({entry.get('source_script')}). "
            f"Recover the original script from ARCHIE instead of guessing defaults. Notes: {notes}"
        )
    return entry
