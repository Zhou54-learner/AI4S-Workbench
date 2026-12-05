"""A: verified Phase-2 weights, fixed inputs. B: checkpoints from controlled fresh training."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import tensorflow as tf
import numpy as np
from fixtures import (
    CFG,
    DESIGN,
    LAB,
    dev,
    digest,
    inputs_only,
    new_run,
    pack,
    rows,
    save,
    setup,
    sha,
    side_ids,
    val_long,
)
from controlled import Controlled


def frozen(seed, override=None):
    meta = json.loads((LAB / "phase2/results/training-configs.json").read_text())
    name = next(
        x["source"]
        for x in meta
        if x["kind"] == "aligned" and x["seed"] == seed and x["condition"] == "mixed"
    )
    p = Path(override) if override else LAB / "runs" / name / "u3000.weights.h5"
    from fixtures import table

    cert = next(
        x
        for x in table(LAB / "phase2/results/checkpoints.csv")
        if x["kind"] == "aligned"
        and x["condition"] == "mixed"
        and x["seed"] == str(seed)
        and x["update"] == "3000"
    )
    assert sha(p) == cert["sha256"]
    return p


def signal(ops, cond, cohort):
    if cond == "P":
        z = ops.copy()
        z[:, 1] = (z[:, 1] + 1) % 3
        return z  # Only the second symbol changes, always to a different valid op.
    return side_ids(ops, cond, cohort)


def ar(infer, r, s, o, z):
    """No target or target prefix in the API. Fixed side sequence reused at every step."""
    b, t = o.shape
    p = np.zeros((b, t), "int32")
    p[:, 0] = 1
    result = []
    for j in range(t):
        logits = infer((r, s, o, tf.convert_to_tensor(p), z)).numpy()[:, j]
        result.append(logits)
        if j + 1 < t:
            p[:, j + 1] = np.where(o[:, j + 1] >= 0, logits.argmax(-1) + 2, 0)
    return np.stack(result, 1)


def infer_rows(infer, es, z, mode):
    result = []
    for i in range(0, len(es), 128):
        sub = es[i : i + 128]
        zz = tf.convert_to_tensor(z[i : i + len(sub)])
        if mode == "tf":
            v = infer((*map(tf.convert_to_tensor, pack(sub)[0]), zz)).numpy()
        else:
            v = ar(infer, *map(tf.convert_to_tensor, inputs_only(sub)), zz)
        for j, (e, logits) in enumerate(zip(sub, v, strict=True)):
            l = len(e.ops)
            a = logits[:l].astype("float64")
            pred = a.argmax(-1)
            ce = np.logaddexp.reduce(a, axis=1) - a[np.arange(l), e.target]
            result.append(
                dict(
                    i=i + j,
                    mode=mode,
                    pred=" ".join(map(str, pred)),
                    nll=" ".join(format(v, ".10g") for v in ce),
                )
            )
    return result


def run(seed, train_dir=None, weights=None):
    setup(CFG, seed)
    pool, ss = dev()
    cohorts = {"val": ss["val"], "val-long": val_long(pool["val"])}
    if train_dir:
        m = json.loads((train_dir / "config.json").read_text())
        trained = m["condition"]
        assert m["seed"] == seed
        marks = DESIGN["marks"]
        arm = "B"
        ck = json.loads((train_dir / "checkpoints.json").read_text())
        assert [x["update"] for x in ck] == marks
    else:
        trained = "C1"
        marks = [3000]
        arm = "A"
    out = new_run(f"p3-eval-{arm}-{trained}-{seed}")
    print(out, flush=True)
    meta = []
    scale = []
    for u in marks:
        p = train_dir / f"u{u}.weights.h5" if train_dir else frozen(seed, weights)
        h = sha(p)
        if train_dir:
            assert h == next(x["weights_sha256"] for x in ck if x["update"] == u)
        conds = DESIGN["conditions"] + ["P"] if arm == "A" else [trained]
        # At the endpoint ask if a fixed-shift trained model depends on the side branch.
        if arm == "B" and trained == "C2" and u == 3000:
            conds = conds + ["C0", "C1"]
        for cond in conds:
            net = Controlled(cond != "C0")
            dummy = pack(ss["val"][:1])[0]
            net((*dummy, signal(dummy[2], cond, "val")))
            net.load_weights(p)
            before = digest(net.get_weights())
            infer = tf.function(lambda x: net(x, training=False), reduce_retracing=True)
            rec = []
            for co, es in cohorts.items():
                o = inputs_only(es)[2]
                z = signal(o, cond, co)
                valid = o >= 0
                codebook = net.emb.op.embeddings.numpy()[1:] * np.sqrt(64.0)
                norms = np.linalg.norm(codebook, axis=1)
                norm = float(np.mean(norms[z[valid]])) if cond != "C0" else 0.0
                ref = float(np.mean(norms[o[valid]]))
                scale.append(
                    dict(
                        update=u,
                        side=cond,
                        cohort=co,
                        actual_mean_l2=norm,
                        true_mean_l2=ref,
                        ratio=norm / ref,
                        accidental_match=np.mean(z[valid] == o[valid]) if cond != "C0" else "",
                        side_hash=digest([z]),
                    )
                )
                for mode in ("tf", "ar"):
                    rec.extend(dict(cohort=co, **r) for r in infer_rows(infer, es, z, mode))
            assert before == digest(net.get_weights())
            name = f"u{u}-{cond}.csv.gz"
            with gzip.open(out / name, "wt", encoding="utf8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rec[0])
                w.writeheader()
                w.writerows(rec)
            meta.append(
                dict(
                    arm=arm,
                    trained=trained,
                    seed=seed,
                    update=u,
                    side=cond,
                    file=name,
                    source=p.parent.name,
                    weights_sha256=h,
                    tensors_sha256=before,
                )
            )
            save(out / "index.json", meta)
            rows(out / "scale.csv", scale)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--train-dir", type=Path)
    p.add_argument("--frozen-weights", type=Path)
    a = p.parse_args()
    run(a.seed, a.train_dir, a.frozen_weights)
