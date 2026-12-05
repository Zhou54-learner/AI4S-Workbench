"""Data boundary for phase 2: development never materializes historical test episodes."""

from pathlib import Path
import os
import csv
import hashlib
import json
import random
import sys
from dataclasses import replace

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
sys.path.insert(0, str(LAB))
from common import new_run, rows, save, setup
from worlds import Example, example, from_context, oracle, pack, rule_id, validate, samples

__all__ = [
    "BASE",
    "CFG",
    "HERE",
    "LAB",
    "SPEC",
    "dev",
    "example",
    "from_context",
    "ints",
    "load",
    "new_run",
    "oracle",
    "pack",
    "prefix",
    "rows",
    "rule_id",
    "samples",
    "save",
    "setup",
    "sha",
    "val_long",
    "validate",
    "weight_t1",
]


def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


CFG = load(LAB / "config.json")
SPEC = load(HERE / "settings.json")
BASE = LAB / "results"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ints(s):
    return tuple(map(int, s.split()))


def dev(task="seq"):
    if task not in ("b", "seq"):
        raise ValueError(task)
    src = BASE / "splits" / task
    registry = load(src / "rules.json")
    sets = {"train": [], "val": []}
    tables = {k: {key: tuple(map(tuple, r)) for key, r in registry[k].items()} for k in sets}
    assert set(tables["train"]).isdisjoint(tables["val"])
    with (src / "episodes.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] not in sets:
                continue
            k = row["split"]
            r = tables[k][row["rule"]]
            validate(r)
            n = len(r[0])
            assert rule_id(r) == row["rule"]
            ctx = tuple((i % n, i // n, r[i // n][i % n]) for i in ints(row["record_order"]))
            s = int(row["start"])
            ops = ints(row["ops"])
            y = ints(row["target"])
            assert from_context(ctx, s, ops) == y == oracle(r, s, ops)
            sets[k].append(Example(r, ctx, s, ops, y))
    return {k: list(v.values()) for k, v in tables.items()}, sets


def prefix(es, condition):
    if condition == "mixed":
        return es
    cap = {"l1": 1, "l2": 2}[condition]
    return [replace(e, ops=e.ops[:cap], target=e.target[:cap]) for e in es]


def weight_t1(seed=17):
    z = next(
        v
        for v in load(BASE / "sources.json")["training"]
        if (v["task"], v["kind"], v["seed"]) == ("b", "single", seed)
    )
    p = Path(os.environ.get(f"MTL_T1_WEIGHTS_{seed}", LAB / "runs" / z["run"] / "model.weights.h5"))
    assert sha(p) == z["weight_sha256"]
    return p


def val_long(pool):
    return samples(
        pool, SPEC["long_examples_per_rule"], SPEC["long_lengths"], random.Random(SPEC["long_seed"])
    )
