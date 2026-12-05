"""Recompute summaries from the raw exact-match and per-token negative log-likelihood records."""

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
from fixtures import DESIGN, HERE, LAB, digest, rows, sha, table, new_run, save


def summarize(root):
    rules = json.loads((LAB / "results/splits/seq/rules.json").read_text())["val"]
    catalog = {}
    for r in table(root / "episodes.csv"):
        e = (r["cohort"], int(r["i"]))
        assert e not in catalog
        decode = lambda a: tuple(map(int, a.split()))
        ops = decode(r["ops"])
        gold = decode(r["gold"])
        rule = rules[r["rule"]]
        s = int(r["start"])
        order = decode(r["order"])
        assert sorted(order) == list(range(15))
        lookup = {(i % 5, i // 5): rule[i // 5][i % 5] for i in order}
        prev = []
        for o, y in zip(ops, gold, strict=True):
            prev.append(s)
            s = lookup[s, o]
            assert s == y
        side = {c: decode(r[c]) for c in DESIGN["conditions"] + ["P"]}
        assert (
            side["C1"] == ops
            and side["C2"] == ops[1:] + ops[:1]
            and sorted(side["C3"]) == sorted(ops)
            and all(i == -1 for i in side["C0"])
        )
        assert side["P"][1] != ops[1] and side["P"][:1] + side["P"][2:] == ops[:1] + ops[2:]
        assert all(v in range(3) for v in side["C4"])
        catalog[e] = (ops, gold, rule, prev, side)
    # The catalogue was regenerated during packaging. Compare its padded arrays with
    # the actual side-input hashes recorded at inference, not just their multisets.
    fingerprints = {}
    for co, count in (("val", 320), ("val-long", 384)):
        assert {i for c, i in catalog if c == co} == set(range(count))
        width = max(len(catalog[co, i][0]) for i in range(count))
        for cond in DESIGN["conditions"] + ["P"]:
            z = np.full((count, width), -1, np.int32)
            for i in range(count):
                ids = catalog[co, i][-1][cond]
                z[i, : len(ids)] = ids
            fingerprints[co, cond] = digest([z])
    scale = table(root / "signal-scale.csv")
    assert len(scale) == 92 and len(catalog) == 704
    for r in scale:
        assert r["side_hash"] == fingerprints[r["cohort"], r["side"]]
    overall = []
    steps = []
    strata = []
    choice = []
    n_rows = 0
    bridges = []
    for idx in json.loads((root / "raw-index.json").read_text()):
        meta = {k: idx[k] for k in ("arm", "trained", "seed", "update", "side")}
        f = root / "raw" / idx["file"]
        assert sha(f) == idx["raw_sha256"]
        seen = set()
        outputs = defaultdict(list)
        grouped = defaultdict(list)
        choices = defaultdict(lambda: [0, 0, 0, 0])
        tracks = defaultdict(list)
        p_lookup = {}
        with gzip.open(f, "rt", encoding="utf8") as data:
            for r in csv.DictReader(data):
                co, mo, i = r["cohort"], r["mode"], int(r["i"])
                key = (co, mo, i)
                assert key not in seen
                seen.add(key)
                ops, gold, rule, prev, side = catalog[co, i]
                sig = side[idx["side"]]
                pred = tuple(map(int, r["pred"].split()))
                ce = list(map(float, r["nll"].split()))
                assert (
                    len(pred) == len(ce) == len(ops)
                    and all(0 <= p < 5 for p in pred)
                    and all(math.isfinite(y) and y >= 0 for y in ce)
                )
                hit = [p == g for p, g in zip(pred, gold)]
                k = (co, mo)
                outputs[k].append((sum(hit), len(hit), hit[-1], all(hit), sum(ce)))
                p_lookup[key] = pred
                n_rows += 1
                for j, (a, b) in enumerate(zip(hit, ce), 1):
                    tracks[co, mo, j].append((a, b))
                aligned = sum(a == b for a, b in zip(ops, sig))
                name = (
                    "off"
                    if idx["side"] == "C0"
                    else "all"
                    if aligned == len(ops)
                    else "none"
                    if not aligned
                    else "partial"
                )
                grouped[(co, mo, len(ops), name)].append(all(hit))
                if mo == "tf" and idx["side"] != "C0":
                    for t, (o, z) in enumerate(zip(ops, sig)):
                        alt = rule[z][prev[t]]
                        actual = gold[t]
                        if alt == actual:
                            continue
                        vv = choices[co]
                        vv[0] += 1
                        vv[1] += pred[t] == actual
                        vv[2] += pred[t] == alt
                        vv[3] += pred[t] not in (actual, alt)
        assert seen == {(co, mo, i) for co, i in catalog for mo in ("ar", "tf")}
        # The two modes receive identical prefixes up to and including the first failure.
        for (co, i), (_, g, *_) in catalog.items():
            first = lambda p: next((j for j, (x, y) in enumerate(zip(g, p)) if x != y), len(g))
            assert first(p_lookup[co, "ar", i]) == first(p_lookup[co, "tf", i])
        for (co, mo), v in outputs.items():
            a, n, final, exact, ll = map(sum, zip(*v))
            overall.append(
                dict(
                    **meta,
                    cohort=co,
                    mode=mo,
                    episodes=len(v),
                    tokens=n,
                    correct=a,
                    final_correct=final,
                    exact_correct=exact,
                    token_acc=a / n,
                    final_acc=final / len(v),
                    exact=exact / len(v),
                    ce=ll / n,
                )
            )
        for (co, mo, t), v in tracks.items():
            steps.append(
                dict(
                    **meta,
                    cohort=co,
                    mode=mo,
                    step=t,
                    n=len(v),
                    accuracy=sum(a for a, b in v) / len(v),
                    ce=sum(b for a, b in v) / len(v),
                )
            )
        for (co, mo, l, match), v in grouped.items():
            strata.append(
                dict(
                    **meta,
                    cohort=co,
                    mode=mo,
                    length=l,
                    alignment=match,
                    n=len(v),
                    exact_correct=sum(v),
                    exact=sum(v) / len(v),
                )
            )
        for co, (n, h, a, b) in choices.items():
            choice.append(
                dict(**meta, cohort=co, conflicts=n, true_correct=h, side_correct=a, neither=b)
            )
            assert h + a + b == n
        if idx["arm"] == "A" and idx["side"] in ("C0", "C1"):
            name = "aligned-off" if idx["side"] == "C0" else "aligned"
            p = LAB / "phase2/results/raw" / f"validation-{name}-mixed-{idx['seed']}-3000.csv.gz"
            old = {}
            with gzip.open(p, "rt", encoding="utf8") as data:
                for r in csv.DictReader(data):
                    if r["cohort"] in ("val", "val-long"):
                        old[r["cohort"], r["mode"], int(r["i"])] = tuple(
                            map(int, r["pred"].split())
                        )
            assert old == p_lookup
            bridges.append(dict(seed=idx["seed"], side=idx["side"], matched_predictions=len(old)))
    history = {
        (r["condition"], int(r["seed"]), int(r["update"])): r for r in table(root / "history.csv")
    }
    matched = [
        r
        for r in overall
        if r["arm"] == "B"
        and r["trained"] == r["side"]
        and r["cohort"] == "val"
        and r["mode"] == "tf"
    ]
    assert len(matched) == 30 and len(history) == 2000
    for r in matched:
        logged = history[r["trained"], r["seed"], r["update"]]
        assert r["token_acc"] == float(logged["val_acc"])
        # Training uses float32 CE. Raw NLL is recomputed in float64 from float32 logits.
        assert abs(r["ce"] - float(logged["val_ce"])) < 1e-6
    return {
        "scores": overall,
        "steps": steps,
        "alignment-strata": strata,
        "conflict-choice": choice,
        "phase2-replay": bridges,
    }, dict(
        raw_prediction_rows=n_rows,
        validation_episodes=len(catalog),
        rule_count=len(rules),
        verified_phase2_replays=len(bridges),
        verified_evaluation_signal_hashes=len(scale),
        matched_checkpoint_validation_logs=len(matched),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", nargs="?", type=Path, default=HERE / "results")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    tables, info = summarize(a.archive)
    out = new_run("p3-analysis")
    for name, records in tables.items():
        rows(out / (name + ".csv"), records)
        if a.check:
            assert table(out / (name + ".csv")) == table(a.archive / (name + ".csv"))
    save(out / "audit.json", info)
    if a.check:
        assert info == json.loads((a.archive / "audit.json").read_text())
    print(out)
