"""Save every validation run as strict JSON under ``results/<stage>/``.

Re-running a script overwrites its file: the folder holds the current,
reproducible numbers, not a run history.
"""
import datetime
import json
import math
import shutil
from pathlib import Path

import numpy as np

from . import paths


def _clean(value):
    """Make ``value`` valid under strict JSON (no NaN or Infinity literals)."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isnan(number):
            return "NaN"
        if math.isinf(number):
            return "Infinity" if number > 0 else "-Infinity"
        return number
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, str):
        return value
    raise TypeError(f"{type(value)} cannot be saved to JSON")


def save_results(stage: str, name: str, data: dict, images=()):
    """Write ``results/<stage>/<name>.json`` and copy any images beside it."""
    folder = paths.RESULTS / stage
    folder.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": stage,
        "name": name,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        **data,
    }
    target = folder / f"{name}.json"
    target.write_text(json.dumps(_clean(payload), indent=2, allow_nan=False) + "\n")
    for image in map(Path, images):
        if image.resolve().parent != folder.resolve():
            shutil.copy(image, folder / image.name)
    print(f"wrote {target.relative_to(paths.REPO)}")
    return target
