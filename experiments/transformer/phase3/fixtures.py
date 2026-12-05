"""Build side inputs without access to state, rule, label, or predictions."""

import sys
import json
import csv
import hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
sys.path.insert(0, str(LAB / "phase2"))
from data_phase2 import CFG, dev, new_run, pack, save, setup, rows, sha, val_long
from worlds import inputs_only, rule_id

DESIGN = json.loads((HERE / "design.json").read_text(encoding="utf-8-sig"))
__all__ = [
    "HERE",
    "LAB",
    "CFG",
    "DESIGN",
    "dev",
    "new_run",
    "pack",
    "save",
    "setup",
    "rows",
    "sha",
    "val_long",
    "inputs_only",
    "rule_id",
    "side_ids",
    "digest",
    "table",
]


def table(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def digest(arrays):
    h = hashlib.sha256()
    for v in arrays:
        h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()


def side_ids(ops, condition, stream, epoch=0):
    """One cohort, canonical row order. The random streams are shared across model seeds, not batches."""
    if condition == "C0":
        return np.full_like(ops, -1)
    if condition == "C1":
        return ops.copy()
    stream_no = DESIGN["streams"][stream]
    lengths = (ops >= 0).sum(1)
    out = np.full_like(ops, -1)
    rng = np.random.default_rng(
        np.random.SeedSequence([DESIGN["signal_seed"], stream_no, epoch, int(condition[1])])
    )
    for length in np.unique(lengths):
        n = int(length)
        idx = np.flatnonzero(lengths == n)
        orig = ops[idx, :n]
        if condition == "C2":
            sig = np.roll(orig, -1, axis=1)
        elif condition == "C3":
            if n < 2:
                raise ValueError("derangement requires length >= 2")
            order = np.empty_like(orig)
            pending = np.arange(len(idx))
            # IID continuous ranks produce uniform permutations; reject any fixed index.
            while len(pending):
                trial = np.argsort(rng.random((len(pending), n)), axis=1)
                good = (trial != np.arange(n)).all(1)
                order[pending[good]] = trial[good]
                pending = pending[~good]
            sig = np.take_along_axis(orig, order, axis=1)
        elif condition == "C4":
            sig = rng.integers(0, 3, size=orig.shape, dtype="int32")
        else:
            raise ValueError(condition)
        out[idx, :n] = sig
    return out
