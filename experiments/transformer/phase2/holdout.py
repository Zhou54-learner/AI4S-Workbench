"""Confirmatory-only: freeze model endpoints first, draw new full rules only afterwards."""

import argparse
import random
import secrets
from pathlib import Path
from data_phase2 import (
    BASE,
    CFG,
    LAB,
    SPEC,
    load,
    new_run,
    save,
    setup,
    sha,
    samples,
    rule_id,
    validate,
    weight_t1,
)
from evaluate_phase2 import restore, evaluate
from rebuild_t1 import tensor_hash


def exclusions():
    return {
        h
        for task in ("b", "seq")
        for group in load(BASE / "splits" / task / "rules.json").values()
        for h in group
    }


def freeze(candidates):
    """Arguments must name four DISTINCT mixed-trained trajectories, two matched seeds."""
    out = new_run("p2-freeze")
    rows = []
    for path in candidates:
        cfg = load(path / "config.json")
        c = load(path / "checks.json")[-1]
        p = path / "u3000.weights.h5"
        assert cfg["condition"] == "mixed" and c["update"] == 3000 and c["sha256"] == sha(p)
        rows.append(
            dict(
                kind=cfg["kind"],
                seed=cfg["seed"],
                update=3000,
                run=path.name,
                filename=p.name,
                sha256=sha(p),
            )
        )
    assert len(rows) == 4 and {(x["kind"], x["seed"]) for x in rows} == {
        (k, s) for k in ("transformer", "aligned") for s in (17, 29)
    }
    from data_phase2 import dev

    _, sets = dev()
    setup(CFG, 17)
    for seed in (17, 29):
        p = weight_t1(seed)
        model = restore("single", p, sets["val"]).model
        rows.append(
            dict(
                kind="single",
                seed=seed,
                update=0,
                run=p.parent.name,
                filename=p.name,
                sha256=sha(p),
                tensor_sha256=tensor_hash(model),
            )
        )
    save(
        out / "protocol.json",
        dict(
            baseline=SPEC["baseline"],
            models=rows,
            new_rules=64,
            short=[2, 6],
            long=[7, 12],
            per_rule=[10, 12],
            primary="AR exact sequence, separately short and long",
            secondary="TF/AR per-step CE and accuracy, final-state accuracy",
            rule_rng="Python Random; random 63-bit seed generated after freeze; reject historical rules and within-cohort duplicates",
            selection="all six frozen endpoints; no tuning, no seed/epoch selection",
        ),
    )
    print(out)


def draw(protocol, seed):
    rng = random.Random(seed)
    excluded = exclusions()
    pool = []
    ids = set()
    while len(pool) < protocol["new_rules"]:
        r = tuple(tuple(rng.sample(range(5), 5)) for _ in range(3))
        key = rule_id(r)
        if key in excluded or key in ids:
            continue
        validate(r)
        ids.add(key)
        pool.append(r)
    cohorts = {
        k: samples(pool, n, protocol[k], rng)
        for k, n in zip(("short", "long"), protocol["per_rule"])
    }
    return pool, cohorts


def confirm(path, seed=None, weights=None):
    """Optional exact redraw and alternate local weight paths support offline reproduction."""
    proto = load(path)
    setup(CFG, 17)
    wpaths = []
    # Resolve/verify all six candidates before drawing any test sample.
    for row in proto["models"]:
        key = row["kind"] + "-" + str(row["seed"])
        p = Path(weights[key]) if weights else LAB / "runs" / row["run"] / row["filename"]
        wpaths.append(p)
        if sha(p) != row["sha256"]:
            if row["kind"] != "single":
                raise ValueError("frozen endpoint checksum mismatch")
            from data_phase2 import dev

            _, ds = dev()
            assert tensor_hash(restore("single", p, ds["val"]).model) == row["tensor_sha256"]
    seed = secrets.randbits(63) if seed is None else seed
    out = new_run("p2-confirm")
    pool, cohorts = draw(proto, seed)
    save(
        out / "draw.json",
        dict(
            seed=seed,
            protocol_sha256=sha(path),
            historical_rule_ids_excluded=len(exclusions()),
            intersection=len({rule_id(r) for r in pool} & exclusions()),
            rules={rule_id(r): r for r in pool},
        ),
    )
    print(out, flush=True)
    for row, p in zip(proto["models"], wpaths):
        runner = restore(row["kind"], p, cohorts["short"])
        evaluate(runner, cohorts, {}, out / (row["kind"] + "-" + str(row["seed"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sp = parser.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("freeze")
    f.add_argument("runs", nargs=4, type=Path)
    ev = sp.add_parser("confirm")
    ev.add_argument("protocol", type=Path)
    ev.add_argument("--seed", type=int)
    ev.add_argument("--weights", type=Path)
    a = parser.parse_args()
    if a.cmd == "freeze":
        freeze(a.runs)
    else:
        confirm(a.protocol, a.seed, load(a.weights) if a.weights else None)
