"""Package only explicitly named measured outputs. Never overwrite phase 1 or a prior release."""

import argparse
import csv
import shutil
from pathlib import Path
from data_phase2 import BASE, LAB, SPEC, load, rows, save, sha, new_run


def table(p):
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def curate(evals, freeze, confirm):
    out = new_run("p2-evidence")
    raw = out / "raw"
    raw.mkdir()
    source = []
    metrics = []
    paired = []
    history = []
    check = []
    params = []
    seen = set()
    tr_seen = set()

    def extract(directory, meta):
        label = "-".join(map(str, meta.values()))
        raw_name = label + ".csv.gz"
        shutil.copyfile(directory / "predictions.csv.gz", raw / raw_name)
        source.append(dict(**meta, raw=raw_name, sha256=sha(raw / raw_name)))
        metrics.extend({**meta, **r} for r in table(directory / "scores.csv"))
        if (directory / "pairs.csv").exists():
            paired.extend({**meta, **r} for r in table(directory / "pairs.csv"))

    for d in evals:
        for z in load(d / "manifest.json"):
            tr = LAB / "runs" / z["training_run"]
            k, c, s, u = [z[x] for x in ("kind", "condition", "seed", "update")]
            assert (k, c, s, u) not in seen
            seen.add((k, c, s, u))
            extract(d / f"u{u}", dict(split="validation", kind=k, condition=c, seed=s, update=u))
            if k not in ("aligned-off", "single") and tr not in tr_seen:
                tr_seen.add(tr)
                meta = dict(kind=k, condition=c, seed=s)
                params.append(
                    dict(
                        **meta,
                        source=tr.name,
                        **{j: v for j, v in load(tr / "config.json").items() if j not in meta},
                    )
                )
                history.extend({**meta, **r} for r in table(tr / "history.csv"))
                check.extend({**meta, **r} for r in load(tr / "checks.json"))
    expected = {
        (k, c, s, u)
        for k, c, s in [("transformer", "l1", 17), ("transformer", "l2", 17)]
        + [(k, "mixed", s) for k in ("aligned", "transformer") for s in (17, 29)]
        for u in SPEC["checkpoints"]
    }
    expected.update(
        (k, "mixed", s, u) for k, u in [("aligned-off", 3000), ("single", 0)] for s in (17, 29)
    )
    assert seen == expected
    for f, p in [("protocol.json", freeze / "protocol.json"), ("draw.json", confirm / "draw.json")]:
        shutil.copyfile(p, out / f)
    assert load(out / "draw.json")["protocol_sha256"] == sha(out / "protocol.json")
    for z in load(out / "protocol.json")["models"]:
        k, s, u = [z[j] for j in ("kind", "seed", "update")]
        extract(
            confirm / f"{k}-{s}",
            dict(split="confirmation", kind=k, condition="mixed", seed=s, update=u),
        )
    save(out / "training-configs.json", params)
    save(out / "raw-index.json", source)
    rows(out / "scores.csv", metrics)
    rows(out / "pairs.csv", paired)
    rows(out / "history.csv", history)
    rows(out / "checkpoints.csv", check)
    baseline = table(BASE / "history.csv")
    comp = []
    for s in (17, 29):
        a = [
            r
            for r in history
            if (r["kind"], r["condition"], r["seed"]) == ("transformer", "mixed", s)
            and int(r["update"]) <= 180
        ]
        b = [
            r
            for r in baseline
            if (r["task"], r["kind"], r["seed"]) == ("seq", "transformer", str(s))
        ]
        for i, j in [
            ("train_ce", "train_ce"),
            ("val_ce", "val_ce"),
            ("train_acc", "train_token_acc"),
            ("val_acc", "val_token_acc"),
        ]:
            comp.append(
                dict(
                    seed=s,
                    metric=i,
                    epochs=len(a),
                    max_abs_diff=max(
                        abs(float(x[i]) - float(y[j])) for x, y in zip(a, b, strict=True)
                    ),
                    historical_ep12=b[-1][j],
                    new_ep12=a[-1][i],
                )
            )
    rows(out / "baseline-bridge.csv", comp)
    print(out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--evals", type=Path, nargs="+", required=True)
    p.add_argument("--freeze", type=Path, required=True)
    p.add_argument("--confirm", type=Path, required=True)
    a = p.parse_args()
    curate(a.evals, a.freeze, a.confirm)
