"""Utilities to validate results/ JSON/CSV artifacts and format LaTeX table cells."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def fmt_mean_std(stat: Dict[str, float], decimals: int = 2) -> str:
    return f"${stat['mean']:.{decimals}f} \\pm {stat['std']:.{decimals}f}$"


def validate_no_nans(obj: Any, prefix: str = "") -> None:
    """Recursively verify that a JSON-serializable result object contains no NaN/Inf."""
    import math

    if isinstance(obj, dict):
        for k, v in obj.items():
            validate_no_nans(v, f"{prefix}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            validate_no_nans(v, f"{prefix}[{i}]")
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"Invalid float {obj} at {prefix}")


def save_json_checked(data: Any, path: Path) -> None:
    validate_no_nans(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
