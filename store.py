"""Saving and loading results together with their parameters."""

import json
import os
from datetime import datetime

import numpy as np


def save_run(path, arrays, p, cfg, **extra):
    """Save arrays to .npz, with params and config stored as JSON in 'meta'."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    meta = {
        "params": p.to_dict(),
        "config": cfg.to_dict(),
        "written": datetime.now().isoformat(timespec="seconds"),
    }
    meta.update(extra)
    np.savez_compressed(path, meta=json.dumps(meta), **arrays)
    return path


def load_run(path):
    """Returns (arrays, meta)."""
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    arrays = {k: d[k] for k in d.files if k != "meta"}
    return arrays, meta


def save_hysteresis(path, up, down, p, cfg, **extra):
    """Save an up/down pair with keys prefixed 'up_' / 'down_'."""
    arrays = {}
    for tag, run in (("up", up), ("down", down)):
        for k, v in run.items():
            arrays[f"{tag}_{k}"] = v
    return save_run(path, arrays, p, cfg, **extra)


def describe(path):
    arrays, meta = load_run(path)
    p, c = meta["params"], meta["config"]
    return (f"{os.path.basename(path)}: case={c['label']} "
            f"N_x={p['N_x']} dt={p['dt']} Tf_a={p['Tf_a']} "
            f"Ds={p['Ds']} Dd={p['Dd']} k_cov={p['k_cov']} "
            f"| {', '.join(sorted(arrays))}")
