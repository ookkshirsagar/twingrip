#!/usr/bin/env python3
"""Shared results-saving convention for every stage's validation scripts.

The project is headed toward a paper once all stages are done, so every
stage's numeric results need to land somewhere durable and re-aggregatable
(JSON, not just terminal stdout) rather than living only in a scrollback
buffer or a hand-copied table. One JSON file per script run under
`results/<stage>/<name>.json`, plus copies of any figures generated
alongside it -- re-running a stage's script overwrites its own file (this
is meant to hold the CURRENT, reproducible numbers for that stage, not a
run history; use git history if a past run's exact numbers are ever
needed).

Usage, from any stageN script:
    from results_io import save_results
    save_results("stage1", "kinematics_validation", {"fk": {...}, ...},
                 images=["trajectory_midpoint.png"])
"""
import datetime
import json
import shutil
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _json_default(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Object of type {type(o)} is not JSON serializable")


def _sanitize(obj):
    """Recursively replace non-finite floats (inf/-inf/nan) with a JSON-safe
    string tag. Plain json.dumps happily emits the bare literals Infinity/
    -Infinity/NaN by default (Python's own reader accepts them back, so this
    is easy to miss locally) -- but that output is NOT valid JSON per RFC
    8259, and will break stricter parsers a paper-analysis pipeline might
    reasonably use later (pandas' some engines, R, MATLAB, jq in strict
    mode). mu_critical legitimately comes out as +inf whenever a sweep
    point measures zero contact force (e.g. the cube already slipped free
    entirely) -- a real, meaningful result, not a bug -- so it must be
    represented, just not as a bare non-finite float literal."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if f != f:  # NaN
            return "NaN"
        if f == float("inf"):
            return "Infinity"
        if f == float("-inf"):
            return "-Infinity"
        return f
    return obj


def save_results(stage: str, name: str, data: dict, images=None):
    """Write results/<stage>/<name>.json (data + a UTC timestamp), and copy
    any listed image files alongside it. Returns (json_path, [image_paths])."""
    out_dir = REPO_ROOT / "results" / stage
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "stage": stage,
        "name": name,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        **data,
    }
    # sanitize first (handles inf/nan -> JSON-safe tags), THEN dump with
    # allow_nan=False as a hard backstop -- if anything non-finite still
    # slipped through, this raises loudly at write time instead of quietly
    # producing invalid JSON.
    sanitized = _sanitize(json.loads(json.dumps(payload, default=_json_default)))
    out_path = out_dir / f"{name}.json"
    out_path.write_text(json.dumps(sanitized, indent=2, allow_nan=False))

    saved_images = []
    for img in images or []:
        img_path = Path(img)
        dest = out_dir / img_path.name
        shutil.copy(img_path, dest)
        saved_images.append(dest)

    print(f"\n[results_io] wrote {out_path.relative_to(REPO_ROOT)}"
          + (f" + {len(saved_images)} image(s)" if saved_images else ""))
    return out_path, saved_images
