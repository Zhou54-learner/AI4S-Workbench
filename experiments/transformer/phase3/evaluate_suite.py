"""Evaluate a finished suite. Each model is loaded in its own process."""

import argparse, json, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from fixtures import HERE, LAB, new_run, save

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("suite", type=Path)
    p.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=1)
    a = p.parse_args()
    out = new_run("p3-eval-suite")
    print(out, flush=True)

    def one(name):
        d = LAB / "runs" / name
        cfg = json.loads((d / "config.json").read_text())
        tag = cfg["condition"] + "-" + str(cfg["seed"])
        cmd = [
            sys.executable,
            "-u",
            "evaluate.py",
            "--seed",
            str(cfg["seed"]),
            "--train-dir",
            str(d),
        ]
        with (out / (tag + ".out")).open("w") as log, (out / (tag + ".err")).open("w") as err:
            subprocess.run(cmd, cwd=HERE, stdout=log, stderr=err, check=True)
        return Path((out / (tag + ".out")).read_text().splitlines()[0]).name

    with ThreadPoolExecutor(a.jobs) as workers:
        names = list(workers.map(one, json.loads((a.suite / "training-runs.json").read_text())))
    save(out / "evaluations.json", names)
