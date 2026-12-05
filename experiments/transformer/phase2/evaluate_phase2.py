"""Dev evaluation. Keep the operation scheduler, learned transition and oracle separate."""

import argparse
import csv
import gzip
import random
from pathlib import Path
import numpy as np
import tensorflow as tf
from data_phase2 import (
    CFG,
    SPEC,
    dev,
    example,
    load,
    new_run,
    pack,
    prefix,
    rule_id,
    save,
    setup,
    sha,
    val_long,
    weight_t1,
    rows,
)
from worlds import inputs_only
from models import build


def probes(pool, condition):
    result = {}
    n = len(pool[0][0])
    m = len(pool[0])
    bounds = {"mixed": (2, 6), "l2": (2, 2), "l1": (1, 1)}[condition]
    for j, factor in enumerate(("context", "start", "first_op", "order")):
        if factor == "order" and condition == "l1":
            continue
        rng = random.Random(SPEC["probe_seed"] + j)
        pairs = []
        seen = set()
        for _ in range(50000):
            r = rng.choice(pool)
            s = rng.randrange(n)
            ops = tuple(rng.randrange(m) for _ in range(rng.randint(*bounds)))
            rr = r
            ss = s
            oo = list(ops)
            if factor == "context":
                rr = rng.choice(pool)
            elif factor == "start":
                ss = (s + rng.randrange(1, n)) % n
            elif factor == "first_op":
                oo[0] = (oo[0] + rng.randrange(1, m)) % m
            else:
                a = rng.randrange(len(ops) - 1)
                oo[a : a + 2] = oo[a : a + 2][::-1]
            a = example(r, s, ops, rng)
            b = example(rr, ss, oo, rng, order=a.context)
            k = frozenset(((r, s, ops), (rr, ss, tuple(oo))))
            if a.target[-1] == b.target[-1] or k in seen:
                continue
            seen.add(k)
            pairs.extend((a, b))
            if len(pairs) == 2 * SPEC["pairs_per_factor"]:
                break
        assert len(pairs) == 2 * SPEC["pairs_per_factor"]
        result[factor] = pairs
    return result


class Runner:
    def __init__(self, model, loop=False):
        self.model = model
        self.loop = loop
        self.infer = tf.function(lambda x: model(x, training=False), reduce_retracing=True)

    def logits(self, x, mode):
        # x=(records,start,ops) for AR, never a gold prefix or a target tensor.
        r, s, o = map(tf.convert_to_tensor, x[:3])
        b, t = o.shape
        if mode == "tf" and not self.loop:
            return self.infer((r, s, o, tf.convert_to_tensor(x[3]))).numpy()
        p = np.zeros((b, t), "int32")
        p[:, 0] = 1
        state = s
        seq = []
        for j in range(t):
            if self.loop:
                if mode == "tf" and j:
                    state = tf.convert_to_tensor(np.maximum(x[3][:, j] - 2, 0))
                z = self.infer((r, state, o[:, j : j + 1], tf.ones((b, 1), "int32"))).numpy()[:, 0]
            else:
                z = self.infer((r, s, o, tf.convert_to_tensor(p))).numpy()[:, j]
            seq.append(z)
            state = z.argmax(-1).astype("int32")
            if j + 1 < t:
                p[:, j + 1] = np.where(o[:, j + 1] >= 0, state + 2, 0)
        return np.stack(seq, axis=1)


def collect(runner, es, mode):
    ans = []
    losses = []
    for i in range(0, len(es), 128):
        sub = es[i : i + 128]
        x = inputs_only(sub) if mode == "ar" else pack(sub)[0]
        z = runner.logits(x, mode)
        for e, mat in zip(sub, z):
            v = mat[: len(e.ops)].astype("float64")
            losses.append(np.logaddexp.reduce(v, axis=1) - v[np.arange(len(v)), e.target])
            ans.append(tuple(map(int, v.argmax(-1))))
    return ans, losses


def score(es, pred, loss):
    hits = [np.asarray(e.target) == p for e, p in zip(es, pred)]
    out = []
    for i in [None] + list(range(max(map(len, hits)))):
        h = np.concatenate(hits) if i is None else [a[i] for a in hits if len(a) > i]
        l = np.concatenate(loss) if i is None else [a[i] for a in loss if len(a) > i]
        out.append(
            dict(
                step="all" if i is None else i + 1,
                n=len(h),
                accuracy=float(np.mean(h)),
                ce=float(np.mean(l)),
                final_acc=float(np.mean([a[-1] for a in hits])) if i is None else "",
                exact=float(np.mean([all(a) for a in hits])) if i is None else "",
            )
        )
    return out


def write_csvz(path, records):
    with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


def evaluate(runner, cohorts, paired, out):
    out.mkdir(exist_ok=False)
    metrics = []
    pairmetrics = []
    raw = []

    def trace(name, mode, es, pp, ls):
        for i, (e, p, l) in enumerate(zip(es, pp, ls)):
            n = len(e.rule[0])
            raw.append(
                dict(
                    cohort=name,
                    mode=mode,
                    i=i,
                    rule=rule_id(e.rule),
                    start=e.start,
                    ops=" ".join(map(str, e.ops)),
                    order=" ".join(str(o * n + s) for s, o, v in e.context),
                    gold=" ".join(map(str, e.target)),
                    pred=" ".join(map(str, p)),
                    ce=" ".join(format(float(x), ".12g") for x in l),
                )
            )

    for name, es in cohorts.items():
        for mode in ("tf", "ar"):
            pp, ls = collect(runner, es, mode)
            metrics.extend(dict(cohort=name, mode=mode, **r) for r in score(es, pp, ls))
            trace(name, mode, es, pp, ls)
    for factor, es in paired.items():
        pp, ls = collect(runner, es, "ar")
        trace("pair-" + factor, "ar", es, pp, ls)
        a, b = pp[::2], pp[1::2]
        h = [e.target[-1] == p[-1] for e, p in zip(es, pp)]
        n = len(a)
        pairmetrics.append(
            dict(
                factor=factor,
                pairs=n,
                changed=sum(u[-1] != v[-1] for u, v in zip(a, b)),
                both_correct=sum(x and y for x, y in zip(h[::2], h[1::2])),
            )
        )
    rows(out / "scores.csv", metrics)
    write_csvz(out / "predictions.csv.gz", raw)
    if pairmetrics:
        rows(out / "pairs.csv", pairmetrics)


def make_net(kind):
    if kind == "aligned":
        from aligned import Aligned

        return Aligned(CFG["transformer"])
    return build(kind, 5, 3, CFG[kind], 12)


def restore(kind, weights, es):
    m = make_net(kind)
    m(pack(es[:1])[0], training=False)
    m.load_weights(weights)
    return Runner(m, kind == "single")


def run(path, seed, updates):
    setup(CFG, seed)
    pool, ss = dev()
    val = ss["val"]
    out = new_run("p2-eval-" + (path.name if path else f"single-{seed}"))
    print(out, flush=True)
    if path:
        spec = load(path / "config.json")
        kind = spec["kind"]
        condition = spec["condition"]
        marks = {c["update"]: c for c in load(path / "checks.json")}
        epochs = updates or SPEC["checkpoints"]
        seed = spec["seed"]
    else:
        kind = "single"
        condition = "mixed"
        epochs = [0]
    manifest = []
    for u in epochs:
        w = path / f"u{u}.weights.h5" if path else weight_t1(seed)
        h = sha(w)
        if path:
            assert h == marks[u]["sha256"]
        co = {"val": prefix(val, condition)}
        final = not path or u == max(SPEC["checkpoints"])
        pairs = probes(pool["val"], condition) if final else {}
        if final and condition == "mixed":
            co["val-long"] = val_long(pool["val"])
        runner = restore(kind, w, val)
        evaluate(runner, co, pairs, out / f"u{u}")
        manifest.append(
            dict(
                kind=kind,
                condition=condition,
                seed=seed,
                update=u,
                sha256=h,
                training_run=w.parent.name,
                params=runner.model.count_params(),
            )
        )
        save(out / "manifest.json", manifest)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trajectory", type=Path)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--updates", type=int, nargs="+")
    a = p.parse_args()
    run(a.trajectory, a.seed, a.updates)
