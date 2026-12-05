"""Rebuild T1-b on a clean checkout from training/validation ONLY. No historic test calls."""

import argparse
import hashlib
import numpy as np
from data_phase2 import CFG, dev, new_run, pack, save, setup, sha
from models import build
from train import epoch, train_steps


def tensor_hash(model):
    h = hashlib.sha256()
    for v in model.get_weights():
        h.update(v.astype("<f4", copy=False).tobytes(order="C"))
    return h.hexdigest()


def rebuild(seed):
    setup(CFG, seed)
    _, ds = dev("b")
    x, y = pack(ds["train"])
    vx, vy = pack(ds["val"])
    c = CFG["single"]
    m = build("single", 5, 3, c, 12)
    step, score = train_steps(m, c["lr"])
    rng = np.random.default_rng(seed)
    for _ in range(c["epochs"]):
        epoch(step, x, y, rng.permutation(len(y)), c["batch"])
    ce, acc = epoch(score, vx, vy, np.arange(len(vy)), c["batch"])
    out = new_run(f"p2-rebuilt-single-{seed}")
    p = out / "model.weights.h5"
    m.save_weights(p)
    save(
        out / "reconstruction.json",
        dict(
            seed=seed, tensor_hash=tensor_hash(m), file_sha256=sha(p), val_ce=ce, val_accuracy=acc
        ),
    )
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=17)
    rebuild(p.parse_args().seed)
