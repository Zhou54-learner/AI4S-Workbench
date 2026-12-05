"""Curate explicit run folders only. The archived catalogue joins raw predictions by cohort/i."""

import argparse
import json
import shutil
from pathlib import Path
from fixtures import (
    DESIGN,
    LAB,
    dev,
    inputs_only,
    new_run,
    rows,
    save,
    sha,
    table,
    val_long,
    rule_id,
)


def catalogue(out):
    from evaluate import signal

    pools, ss = dev()
    records = []
    for co, es in [("val", ss["val"]), ("val-long", val_long(pools["val"]))]:
        o = inputs_only(es)[2]
        signals = {k: signal(o, k, co) for k in DESIGN["conditions"] + ["P"]}
        for i, e in enumerate(es):
            l = len(e.ops)
            text = lambda a: " ".join(map(str, a))
            records.append(
                dict(
                    cohort=co,
                    i=i,
                    rule=rule_id(e.rule),
                    order=text([o * 5 + s for s, o, _ in e.context]),
                    start=e.start,
                    ops=text(e.ops),
                    gold=text(e.target),
                    **{k: text(z[i, :l]) for k, z in signals.items()},
                )
            )
    rows(out / "episodes.csv", records)


def curate(suite, evals):
    out = new_run("p3-evidence")
    (out / "raw").mkdir()
    catalogue(out)
    hist = []
    checks = []
    configs = []
    runs = json.loads((suite / "training-runs.json").read_text())
    assert len(runs) == 10
    for name in runs:
        d = LAB / "runs" / name
        c = json.loads((d / "config.json").read_text())
        head = dict(condition=c["condition"], seed=c["seed"])
        configs.append(dict(source=name, **c))
        hh = table(d / "history.csv")
        assert len(hh) == 200 and hh[-1]["update"] == "3000"
        hist.extend({**head, **r} for r in hh)
        checks.extend({**head, **v} for v in json.loads((d / "checkpoints.json").read_text()))
    assert {(x["condition"], x["seed"]) for x in configs} == {
        (c, s) for c in DESIGN["conditions"] for s in DESIGN["seeds"]
    }
    for s in DESIGN["seeds"]:
        assert len({r["init_sha256"] for r in configs if r["seed"] == s}) == 1
        for u in DESIGN["marks"]:
            assert (
                len({r["order_sha256"] for r in checks if r["seed"] == s and r["update"] == u}) == 1
            )
    for c in DESIGN["conditions"]:
        for u in DESIGN["marks"]:
            assert (
                len(
                    {
                        r["side_stream_sha256"]
                        for r in checks
                        if r["condition"] == c and r["update"] == u
                    }
                )
                == 1
            )
    save(out / "training-configs.json", configs)
    rows(out / "history.csv", hist)
    rows(out / "checkpoints.csv", checks)
    speed = []
    for cfg in configs:
        cc, ss = cfg["condition"], cfg["seed"]
        traj = [r for r in hist if r["condition"] == cc and r["seed"] == ss]
        passed = [r for r in traj if float(r["val_acc"]) >= 0.95]
        speed.append(
            dict(
                condition=cc,
                seed=ss,
                first_update_tf95=passed[0]["update"] if passed else "",
                last_update=traj[-1]["update"],
                final_train_ce=traj[-1]["train_ce"],
                final_val_ce=traj[-1]["val_ce"],
                training_validation_seconds=traj[-1]["elapsed_s"],
            )
        )
    rows(out / "speed.csv", speed)
    ix = []
    sc = []
    keys = set()
    for d in evals:
        for z in json.loads((d / "index.json").read_text()):
            key = tuple(z[k] for k in ("arm", "trained", "seed", "update", "side"))
            assert key not in keys
            keys.add(key)
            name = "-".join(map(str, key)) + ".csv.gz"
            shutil.copyfile(d / z["file"], out / "raw" / name)
            ix.append({**z, "file": name, "raw_sha256": sha(out / "raw" / name)})
            if z["arm"] == "B":
                assert z["weights_sha256"] == next(
                    r["weights_sha256"]
                    for r in checks
                    if (r["condition"], r["seed"], r["update"]) == key[1:4]
                )
        for r in table(d / "scale.csv"):
            sc.append(dict(arm=z["arm"], trained=z["trained"], seed=z["seed"], **r))
    expected = (
        {("A", "C1", s, 3000, c) for s in DESIGN["seeds"] for c in DESIGN["conditions"] + ["P"]}
        | {
            ("B", c, s, u, c)
            for c in DESIGN["conditions"]
            for s in DESIGN["seeds"]
            for u in DESIGN["marks"]
        }
        | {("B", "C2", s, 3000, c) for c in ("C0", "C1") for s in DESIGN["seeds"]}
    )
    assert keys == expected, keys ^ expected
    save(out / "raw-index.json", ix)
    rows(out / "signal-scale.csv", sc)
    print(out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("suite", type=Path)
    p.add_argument("evals", type=Path, nargs="+")
    a = p.parse_args()
    curate(a.suite, a.evals)
