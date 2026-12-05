"""Validation-only removal of the decoder operation input AFTER training the aligned model."""

import argparse
from pathlib import Path
from data_phase2 import dev, CFG, load, new_run, pack, save, setup, sha, val_long
from aligned import Aligned
from evaluate_phase2 import Runner, evaluate, probes


def ablate(path):
    c = load(path / "config.json")
    assert c["kind"] == "aligned" and c["condition"] == "mixed"
    setup(CFG, c["seed"])
    p = path / "u3000.weights.h5"
    assert sha(p) == load(path / "checks.json")[-1]["sha256"]
    pools, ds = dev()
    v = ds["val"]
    m = Aligned(CFG["transformer"], inject=False)
    m(pack(v[:1])[0])
    m.load_weights(p)
    out = new_run("p2-ablate")
    evaluate(
        Runner(m),
        {"val": v, "val-long": val_long(pools["val"])},
        probes(pools["val"], "mixed"),
        out / "u3000",
    )
    save(
        out / "manifest.json",
        [
            dict(
                kind="aligned-off",
                condition="mixed",
                seed=c["seed"],
                update=3000,
                sha256=sha(p),
                training_run=path.name,
                params=m.count_params(),
            )
        ],
    )
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trajectory", type=Path)
    ablate(p.parse_args().trajectory)
