"""Curate only lightweight, rebuildable evidence from an explicit suite manifest."""

import argparse
import csv
import gzip
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
import numpy as np
from common import new_run, rows, save


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def tab(p):
    with p.open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def archive(manifest):
    paths = [Path(s) for s in manifest.read_text(encoding="utf-8").splitlines()]
    t0, gate, *runs = paths
    cfg = read(t0 / "config.json")
    expected = {
        (t, k, s)
        for s in cfg["training_seeds"]
        for t, k in [
            ("a", "single"),
            ("b", "single"),
            ("b", "multi"),
            ("seq", "transformer"),
            ("seq", "mlp"),
            ("seq", "lstm"),
            ("seq", "final-pe"),
            ("seq", "final-set"),
        ]
    }
    out = new_run("evidence")
    (out / "t0").mkdir()
    (out / "diagnostic").mkdir()
    (out / "splits").mkdir()
    save(out / "config.json", cfg)
    shutil.copyfile(gate / "environment.json", out / "environment.json")
    for name in ("states.json", "errors.json", "backward.json", "parameter-check.csv"):
        shutil.copyfile(t0 / name, out / "t0" / name)
    for name in ("diagnostic.json", "tiny.csv"):
        shutil.copyfile(gate / name, out / "diagnostic" / name)
    allm = []
    pairs = []
    history = []
    times = []
    steps = []
    raw = defaultdict(list)
    sources = []
    seen = set()
    for p in runs:
        tr = read(p / "training.json")
        keys = {k: tr[k] for k in ("task", "kind", "seed")}
        ident = tuple(keys.values())
        assert ident not in seen
        seen.add(ident)
        assert read(p / "config.json") == cfg and read(p / "environment.json") == read(
            gate / "environment.json"
        )
        split = out / "splits" / tr["task"]
        split.mkdir(exist_ok=True)
        for f in ["episodes.csv", "rules.json", "audit.json"]:
            if (split / f).exists():
                assert digest(p / "split" / f) == digest(split / f)
            else:
                shutil.copyfile(p / "split" / f, split / f)
        sources.append(
            dict(
                **keys,
                run=p.name,
                options=tr["options"],
                weight_sha256=digest(p / "model.weights.h5"),
            )
        )
        times.append({k: v for k, v in tr.items() if k not in ("options", "selection")})
        history.extend(dict(**keys, **r) for r in tab(p / "history.csv"))
        for r in read(p / "metrics.json"):
            allm.append(
                {
                    **keys,
                    "cohort": r["cohort"],
                    "mode": r["mode"],
                    "length": r["length"],
                    "n": r["n"],
                    **{
                        k: r.get(k, "")
                        for k in ("tokens", "token_acc", "final_acc", "sequence_acc")
                    },
                }
            )
        pairs.extend(dict(**keys, experiment=k, **v) for k, v in read(p / "pairs.json").items())
        if (p / "steps.csv").exists():
            steps.extend(dict(**keys, **r) for r in tab(p / "steps.csv"))
        for f in ("predictions", "paired-predictions"):
            raw[f].extend(dict(**keys, **r) for r in tab(p / (f + ".csv")))
    assert seen == expected, f"missing or unexpected configurations: {expected ^ seen}"
    save(out / "sources.json", dict(t0=t0.name, diagnostic=gate.name, training=sources))
    for f, table in [
        ("metrics", allm),
        ("pairs", pairs),
        ("history", history),
        ("timing", times),
        ("steps", steps),
    ]:
        rows(out / (f + ".csv"), table)
    for f, table in raw.items():
        with gzip.open(out / (f + ".csv.gz"), "wt", encoding="utf-8", newline="") as dest:
            w = csv.DictWriter(dest, fieldnames=table[0])
            w.writeheader()
            w.writerows(table)
    aggregates = []

    def summarize(table, group, fields):
        grouped = defaultdict(list)
        for r in table:
            grouped[tuple(r[k] for k in group)].append(r)
        for key, rs in grouped.items():
            for field in fields:
                vals = [float(r[field]) for r in rs if r[field] not in (None, "")]
                if vals:
                    aggregates.append(
                        dict(
                            task=key[0],
                            kind=key[1],
                            cohort=key[2],
                            mode=key[3],
                            metric=field,
                            seeds=len(vals),
                            mean=np.mean(vals),
                            sample_sd=np.std(vals, ddof=1) if len(vals) > 1 else "",
                        )
                    )

    summarize(
        [r for r in allm if r["length"] == "all"],
        ("task", "kind", "cohort", "mode"),
        ("token_acc", "final_acc", "sequence_acc"),
    )
    summarize(
        [dict(r, cohort=r["experiment"], mode="paired") for r in pairs],
        ("task", "kind", "cohort", "mode"),
        ("both_final_correct", "pred_changed", "both_sequences_correct"),
    )
    rows(out / "seed-summary.csv", aggregates)
    states = read(out / "t0/states.json")["states"]
    base = states["Initial"]
    ds = []
    for name, state in states.items():
        for k in ("WQ", "WK", "WV", "Q", "K", "V", "S", "Z", "A", "Y", "y5", "p", "loss"):
            diff = np.asarray(state[k]) - base[k]
            ds.append(
                dict(
                    condition=name,
                    quantity=k,
                    delta_l2=np.linalg.norm(diff),
                    max_abs_change=np.abs(diff).max(),
                )
            )
    rows(out / "t0/update-deltas.csv", ds)
    print(out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    archive(p.parse_args().manifest)
