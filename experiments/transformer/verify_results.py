"""Read-only audit of release data using the published rule tables and raw predictions."""

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from common import ROOT


def read_csv(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8", newline="") as files:
        yield from csv.DictReader(files)


def ints(text):
    return tuple(map(int, text.split()))


def audit(path):
    tables = {}
    total = 0
    for task in ("a", "b", "seq"):
        base = path / "splits" / task
        tables[task] = json.loads((base / "rules.json").read_text())
        pools = tables[task]
        seen = set()
        sample_sets = defaultdict(set)
        for split, worlds in pools.items():
            signatures = {tuple(map(tuple, t)) for t in worlds.values()}
            assert not seen & signatures and len(signatures) == len(worlds)
            seen |= signatures
        for row in read_csv(base / "episodes.csv"):
            split = row["split"]
            rule = pools[split][row["rule"]]
            check(row, rule, "target", "record_order")
            total += 1
            sample_sets[split].add((row["rule"], row["start"], row["ops"]))
        for k in ("val", "test"):
            assert not sample_sets["train"] & sample_sets[k]
        assert not sample_sets["test"] & sample_sets["val"]
    sums = defaultdict(lambda: [0, 0, 0, 0, 0])
    by_step = defaultdict(lambda: [0, 0])
    n_pred = 0
    for r in read_csv(path / "predictions.csv.gz"):
        rule = tables[r["task"]]["test"][r["rule"]]
        gold = check(r, rule)
        pred = ints(r["prediction"])
        final = r["mode"] == "final"
        target = gold[-1:] if final else gold
        assert len(target) == len(pred)
        hit = [a == b for a, b in zip(target, pred, strict=True)]
        for le in (str(len(gold)), "all"):
            k = (r["task"], r["kind"], r["seed"], r["cohort"], r["mode"], le)
            s = sums[k]
            s[0] += 1
            s[1] += len(hit)
            s[2] += sum(hit)
            s[3] += hit[-1]
            s[4] += all(hit)
            for t, h in enumerate(hit, 1):
                ss = by_step[k + (str(t),)]
                ss[0] += 1
                ss[1] += h
        n_pred += 1
    for r in read_csv(path / "metrics.csv"):
        n, t, h, f, a = sums[
            tuple(r[k] for k in ("task", "kind", "seed", "cohort", "mode", "length"))
        ]
        assert n == int(r["n"]) and math.isclose(f / n, float(r["final_acc"]))
        if r["mode"] != "final":
            assert (
                t == int(r["tokens"])
                and math.isclose(h / t, float(r["token_acc"]))
                and math.isclose(a / n, float(r["sequence_acc"]))
            )
    for r in read_csv(path / "steps.csv"):
        n, h = by_step[
            tuple(r[k] for k in ("task", "kind", "seed", "cohort", "mode", "length", "step"))
        ]
        assert n == int(r["n"]) and math.isclose(h / n, float(r["accuracy"]))
    pp = defaultdict(dict)
    totals = defaultdict(lambda: [0, 0, 0, 0])
    n_pairs = 0
    for r in read_csv(path / "paired-predictions.csv.gz"):
        check(r, tables[r["task"]]["test"][r["rule"]])
        pp[tuple(r[k] for k in ("task", "kind", "seed", "experiment", "pair"))][r["side"]] = r
    for k, ab in pp.items():
        a, b = ab["a"], ab["b"]
        g1, g2 = ints(a["gold"]), ints(b["gold"])
        p1, p2 = ints(a["prediction"]), ints(b["prediction"])
        assert g1[-1] != g2[-1] and a["start"] == b["start"] and a["order"] == b["order"]
        if k[3] == "context":
            assert a["ops"] == b["ops"] and a["rule"] != b["rule"]
        else:
            assert a["rule"] == b["rule"] and sorted(ints(a["ops"])) == sorted(ints(b["ops"]))
        d = totals[k[:-1]]
        d[0] += 1
        d[1] += p1[-1] == g1[-1] and p2[-1] == g2[-1]
        d[2] += p1[-1] != p2[-1]
        d[3] += g1 == p1 and g2 == p2
        n_pairs += 1
    for r in read_csv(path / "pairs.csv"):
        n, h, c, s = totals[tuple(r[k] for k in ("task", "kind", "seed", "experiment"))]
        assert (
            n == int(r["n"])
            and math.isclose(h / n, float(r["both_final_correct"]))
            and math.isclose(c / n, float(r["pred_changed"]))
        )
        if r["both_sequences_correct"]:
            assert math.isclose(s / n, float(r["both_sequences_correct"]))
    return dict(
        split_episode_rows=total,
        prediction_rows=n_pred,
        model_pair_evaluations=n_pairs,
        metrics_steps_pairs="recomputed from raw predictions",
        passed=True,
    )


def check(row, rule, field="gold", order="order"):
    n = len(rule[0])
    assert all(sorted(p) == list(range(n)) for p in rule)
    order = ints(row[order])
    assert sorted(order) == list(range(n * len(rule)))
    table = {(i % n, i // n): rule[i // n][i % n] for i in order}
    s = int(row["start"])
    states = []
    for op in ints(row["ops"]):
        s = table[s, op]
        states.append(s)
    assert tuple(states) == ints(row[field])
    return tuple(states)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path, nargs="?", default=ROOT / "results")
    print(json.dumps(audit(p.parse_args().archive), indent=2))
