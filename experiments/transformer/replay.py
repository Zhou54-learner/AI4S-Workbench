"""Re-evaluate a frozen local run without retraining or updating its prior outputs."""

import argparse
import json
from pathlib import Path
from common import new_run, save, setup
from worlds import bundle, pack
from models import build
from evaluation import evaluate


def replay(source):
    cfg = json.loads((source / "config.json").read_text())
    tr = json.loads((source / "training.json").read_text())
    setup(cfg, tr["seed"])
    spec = cfg[tr["task"]]
    pools, sets = bundle(spec, cfg["split_seed"])
    model = build(
        tr["kind"], spec["n"], spec["m"], tr["options"], cfg["evaluation"]["long_lengths"][1]
    )
    model(pack(sets["val"][:1])[0], training=False)
    model.load_weights(source / "model.weights.h5")
    out = new_run("reeval")
    evaluate(model, tr["kind"], cfg, out, pools, sets)
    files = ["pairs.json", "metrics.json", "predictions.csv", "paired-predictions.csv"]
    files += ["steps.csv"] if (source / "steps.csv").exists() else []
    eq = {name: (out / name).read_bytes() == (source / name).read_bytes() for name in files}
    save(out / "check.json", dict(source=source.name, identical=eq))
    print(out, eq)
    if not all(eq.values()):
        raise RuntimeError("restored evaluation differs; inspect both runs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    replay(parser.parse_args().run)
