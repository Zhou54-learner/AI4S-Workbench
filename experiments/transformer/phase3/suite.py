"""Bounded launches; each seed and condition gets a separate TensorFlow process."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
from fixtures import HERE, DESIGN, new_run, save

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, choices=[1, 2, 3, 4], default=1)
    a = p.parse_args()
    out = new_run("p3-suite")
    print(out, flush=True)

    def one(job):
        c, s = job
        tag = f"{c}-{s}"
        cmd = [sys.executable, "-u", "train_phase3.py", c, str(s)]
        with (
            (out / (tag + ".out")).open("w", encoding="utf8") as stdout,
            (out / (tag + ".err")).open("w", encoding="utf8") as stderr,
        ):
            subprocess.run(cmd, cwd=HERE, stdout=stdout, stderr=stderr, check=True)
        print(tag, flush=True)
        return (out / (tag + ".out")).read_text(encoding="utf8").splitlines()[0]

    jobs = [(c, s) for s in DESIGN["seeds"] for c in DESIGN["conditions"]]
    with ThreadPoolExecutor(a.jobs) as pool:
        names = list(pool.map(one, jobs))
    from pathlib import Path

    save(out / "training-runs.json", [Path(n).name for n in names])
