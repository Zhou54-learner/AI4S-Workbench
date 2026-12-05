"""Held-out evaluation. AR starts at BOS; the prediction loop never receives labels."""

import random
import numpy as np
import tensorflow as tf
from common import rows, save
from worlds import example, inputs_only, pack, rule_id, samples


def autoregress(infer, context, start, ops):
    b, t = ops.shape
    prefix = np.zeros((b, t), "int32")
    prefix[:, 0] = 1
    result = []
    for j in range(t):
        pred = infer((context, start, ops, tf.convert_to_tensor(prefix))).numpy()[:, j].argmax(-1)
        result.append(pred)
        if j + 1 < t:
            prefix[:, j + 1] = np.where(ops[:, j + 1] >= 0, pred + 2, 0)
    return np.stack(result, axis=1)


def predict(model, seq, mode, infer=None):
    if infer is None:
        infer = lambda x: model(x, training=False)
    out = []
    for i in range(0, len(seq), 128):
        sub = seq[i : i + 128]
        if mode in ("ar", "final"):
            r, s, o = map(tf.convert_to_tensor, inputs_only(sub))
            if mode == "ar":
                pred = autoregress(infer, r, s, o)
            else:
                pred = infer((r, s, o, tf.zeros_like(o))).numpy().argmax(-1)
        else:
            x, _ = pack(sub)
            pred = infer(tuple(map(tf.convert_to_tensor, x))).numpy().argmax(-1)
        out.extend(
            tuple(int(z) for z in row[: 1 if mode == "final" else len(e.ops)])
            for e, row in zip(sub, pred, strict=True)
        )
    return out


def metric(seq, pred):
    hits = [np.asarray(p) == e.target for e, p in zip(seq, pred, strict=True)]
    return dict(
        n=len(seq),
        tokens=sum(map(len, hits)),
        token_acc=float(np.concatenate(hits).mean()),
        final_acc=float(np.mean([h[-1] for h in hits])),
        sequence_acc=float(np.mean([h.all() for h in hits])),
    )


def pairs(kind, pool, count, rng, lengths):
    n = len(pool[0][0])
    m = len(pool[0])
    seen = set()
    out = []
    for _ in range(count * 200):
        a = rng.choice(pool)
        s = rng.randrange(n)
        ops = tuple(rng.randrange(m) for _ in range(rng.randint(*lengths)))
        b = a
        ops2 = list(ops)
        if kind == "context":
            b = rng.choice(pool)
        else:
            if len(ops) < 2:
                continue
            t = rng.randrange(len(ops) - 1)
            ops2[t : t + 2] = ops2[t : t + 2][::-1]
        e = example(a, s, ops, rng)
        f = example(b, s, ops2, rng, order=e.context)
        key = frozenset(((a, s, ops), (b, s, tuple(ops2))))
        if key in seen or e.target[-1] == f.target[-1]:
            continue
        seen.add(key)
        out.append((e, f))
        if len(out) == count:
            return out
    raise ValueError("not enough distinct eligible pairs for this world and budget")


def trace(e, p):
    return dict(
        rule=rule_id(e.rule),
        order=" ".join(str(o * len(e.rule[0]) + s) for s, o, v in e.context),
        start=e.start,
        ops=" ".join(map(str, e.ops)),
        gold=" ".join(map(str, e.target)),
        prediction=" ".join(map(str, p)),
    )


def evaluate(model, kind, cfg, path, pools, sets):
    final = kind.startswith("final-")
    seqtask = kind not in ("single", "multi")
    test = sets["test"]
    opt = cfg["evaluation"]
    rng = random.Random(cfg["split_seed"] + 91)
    summaries = []
    steps = []
    records = []
    paired = []
    pm = {}

    @tf.function(reduce_retracing=True)
    def infer(x):
        return model(x, training=False)

    def one(name, ss, mode):
        pp = predict(model, ss, mode, infer)
        records.extend(
            dict(cohort=name, mode=mode, **trace(e, p)) for e, p in zip(ss, pp, strict=True)
        )
        if mode == "final":
            summaries.append(
                dict(
                    cohort=name,
                    mode=mode,
                    length="all",
                    n=len(ss),
                    final_acc=float(np.mean([e.target[-1] == p[-1] for e, p in zip(ss, pp)])),
                )
            )
            return
        for l in [None] + sorted(set(len(e.ops) for e in ss)):
            idx = [i for i, e in enumerate(ss) if l is None or len(e.ops) == l]
            subset = [ss[i] for i in idx]
            preds = [pp[i] for i in idx]
            summaries.append(
                dict(cohort=name, mode=mode, length=l or "all", **metric(subset, preds))
            )
            for t in range(max(len(e.ops) for e in subset)):
                h = [e.target[t] == p[t] for e, p in zip(subset, preds) if len(p) > t]
                steps.append(
                    dict(
                        cohort=name,
                        mode=mode,
                        length=l or "all",
                        step=t + 1,
                        n=len(h),
                        accuracy=float(np.mean(h)),
                    )
                )

    cohorts = [("unknown", test)]
    if seqtask and not final:
        lo, hi = opt["long_lengths"]
        extended = samples(
            pools["test"], (hi - lo + 1) * opt["examples_per_rule_length"], (lo, hi), rng
        )
        cohorts.append(("long", extended))
    for name, ss in cohorts:
        for mode in ["final"] if final else ["tf", "ar"] if seqtask else ["tf"]:
            one(name, ss, mode)
    for exp in ["order"] if final else ["context", "order"] if seqtask else ["context"]:
        # Separate, fixed RNG: equivalent samples for every model, independent of evaluation order.
        l = cfg["seq"]["lengths"] if seqtask else [1, 1]
        count = (
            opt["pairs"]
            if seqtask
            else min(opt["pairs"], len(pools["test"]) * len(test[0].rule[0]))
        )
        ps = pairs(
            exp,
            pools["test"],
            count,
            random.Random(cfg["split_seed"] + (11 if exp == "context" else 12)),
            l,
        )
        flat = [e for ab in ps for e in ab]
        preds = predict(model, flat, "final" if final else "ar" if seqtask else "tf", infer)
        both = changed = whole = 0
        for i, (a, b) in enumerate(ps):
            u, v = preds[2 * i : 2 * i + 2]
            both += u[-1] == a.target[-1] and v[-1] == b.target[-1]
            changed += u[-1] != v[-1]
            whole += u == a.target and v == b.target
            for side, e, p in [("a", a, u), ("b", b, v)]:
                paired.append(dict(experiment=exp, pair=i, side=side, **trace(e, p)))
        pm[exp] = dict(
            n=count,
            both_final_correct=both / count,
            pred_changed=changed / count,
            both_sequences_correct=None if final else whole / count,
        )
    save(path / "metrics.json", summaries)
    save(path / "pairs.json", pm)
    rows(path / "predictions.csv", records)
    rows(path / "paired-predictions.csv", paired)
    if steps:
        rows(path / "steps.csv", steps)
    print("test", summaries[0], pm, flush=True)
