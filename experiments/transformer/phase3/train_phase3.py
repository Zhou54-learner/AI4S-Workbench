"""One fresh matched trajectory per call; optimizer and random stream never restart."""

import argparse
import time
import hashlib
import numpy as np
from fixtures import CFG, DESIGN, dev, digest, new_run, pack, rows, save, setup, sha, side_ids
from controlled import Controlled
from train import epoch, train_steps


def train(cond, seed):
    env = setup(CFG, seed)
    out = new_run(f"p3-train-{cond}-{seed}")
    print(out, flush=True)
    _, ss = dev()
    x, y = pack(ss["train"])
    v, vy = pack(ss["val"])
    opts = dict(CFG["transformer"])
    opts.pop("epochs")
    size = opts["batch"]
    steps = (len(y) + size - 1) // size
    marks = DESIGN["marks"]
    assert all(i % steps == 0 for i in marks)
    vz = side_ids(v[2], cond, "val")
    net = Controlled(cond != "C0")
    net(tuple(a[:1] for a in (*x, side_ids(x[2], cond, "train", 1))), training=False)
    init = digest(net.get_weights())
    assert net.count_params() == 181317
    step, score = train_steps(net, opts["lr"])
    rng = np.random.default_rng(seed)
    begin = time.perf_counter()
    hist = []
    checks = []
    orders = hashlib.sha256()
    signals = hashlib.sha256()
    save(
        out / "config.json",
        dict(
            seed=seed,
            condition=cond,
            baseline=DESIGN["baseline"],
            optimizer="Adam",
            options=opts,
            environment=env,
            init_sha256=init,
            params=net.count_params(),
            validation_signal_sha256=digest([vz]),
            training_examples=len(y),
            valid_tokens_per_epoch=int((y >= 0).sum()),
            marks=marks,
        ),
    )
    for ep in range(1, 1 + max(marks) // steps):
        ids = rng.permutation(len(y))
        orders.update(ids.astype("<i4").tobytes())
        z = side_ids(x[2], cond, "train", ep)
        signals.update(z.astype("<i4").tobytes())
        l, a = epoch(step, (*x, z), y, ids, size)
        vl, va = epoch(score, (*v, vz), vy, np.arange(len(vy)), size)
        assert np.isfinite([l, a, vl, va]).all()
        u = ep * steps
        hist.append(
            dict(
                epoch=ep,
                update=u,
                train_ce=l,
                train_acc=a,
                val_ce=vl,
                val_acc=va,
                elapsed_s=time.perf_counter() - begin,
            )
        )
        rows(out / "history.csv", hist)
        if u in marks:
            p = out / f"u{u}.weights.h5"
            net.save_weights(p)
            checks.append(
                dict(
                    update=u,
                    weights_sha256=sha(p),
                    order_sha256=orders.hexdigest(),
                    side_stream_sha256=signals.hexdigest(),
                )
            )
            save(out / "checkpoints.json", checks)
            print(u, va, flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("condition", choices=DESIGN["conditions"])
    p.add_argument("seed", type=int)
    a = p.parse_args()
    train(a.condition, a.seed)
