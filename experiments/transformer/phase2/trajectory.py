"""Same phase-1 encoder-decoder; nested prefixes, same batch indices and one optimizer trajectory."""

import argparse
import time
import numpy as np
from data_phase2 import CFG, SPEC, dev, new_run, pack, prefix, rows, save, setup, sha
from models import build
from train import epoch, train_steps


def train(cond, seed, model_name="transformer"):
    env = setup(CFG, seed)
    opt = CFG["transformer"]
    out = new_run(f"p2-{model_name}-{cond}-{seed}")
    print(out, flush=True)
    _, sets = dev()
    train, val = (prefix(sets[k], cond) for k in ("train", "val"))
    x, y = pack(train)
    vx, vy = pack(val)
    if model_name == "transformer":
        net = build("transformer", 5, 3, opt, 12)
    else:
        from aligned import Aligned

        net = Aligned(opt)
    step, score = train_steps(net, opt["lr"])
    rng = np.random.default_rng(seed)
    size = opt["batch"]
    steps = (len(y) + size - 1) // size
    marks = SPEC["checkpoints"]
    assert all(m % steps == 0 for m in marks)
    save(
        out / "config.json",
        dict(
            baseline=SPEC["baseline"],
            condition=cond,
            kind=model_name,
            seed=seed,
            options=opt,
            environment=env,
            examples=[len(y), len(vy)],
            tokens_per_epoch=int((y >= 0).sum()),
            marks=marks,
        ),
    )
    hist = []
    checks = []
    begin = time.perf_counter()
    for ep in range(1, 1 + max(marks) // steps):
        l, a = epoch(step, x, y, rng.permutation(len(y)), size)
        vl, va = epoch(score, vx, vy, np.arange(len(vy)), size)
        if not np.isfinite([l, a, vl, va]).all():
            raise RuntimeError("nonfinite loss or accuracy")
        update = ep * steps
        hist.append(
            dict(
                epoch=ep,
                update=update,
                train_ce=l,
                train_acc=a,
                val_ce=vl,
                val_acc=va,
                elapsed_s=time.perf_counter() - begin,
            )
        )
        rows(out / "history.csv", hist)
        if update in marks:
            p = out / f"u{update}.weights.h5"
            net.save_weights(p)
            checks.append(
                dict(
                    update=update,
                    params=net.count_params(),
                    sha256=sha(p),
                    elapsed_s=hist[-1]["elapsed_s"],
                )
            )
            save(out / "checks.json", checks)
            print(hist[-1], flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("condition", choices=SPEC["conditions"])
    p.add_argument("--seed", type=int, default=SPEC["seed"])
    p.add_argument("--model", choices=["transformer", "aligned"], default="transformer")
    a = p.parse_args()
    train(a.condition, a.seed, a.model)
