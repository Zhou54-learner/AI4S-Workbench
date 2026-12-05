"""Reproduce the fixed suite sequentially; writes new run dirs, never selects best test results."""

import argparse
import subprocess
import sys
from common import ROOT, config, new_run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "config.json"))
    args = p.parse_args()
    cfg = config(args.config)
    suite = new_run("suite")
    printed = []

    def call(argv):
        cmd = [sys.executable, *argv]
        print(" ".join(argv), flush=True)
        proc = subprocess.run(cmd, cwd=ROOT, text=True, stdout=subprocess.PIPE, check=True)
        print(proc.stdout, flush=True)
        path = proc.stdout.splitlines()[0].split(" {")[0]
        printed.append(path)
        (suite / "runs.txt").write_text("\n".join(printed) + "\n", encoding="utf-8")
        return path

    subprocess.run([sys.executable, "-m", "unittest", "-v", "test_lab"], cwd=ROOT, check=True)
    call(["t0.py", "--config", args.config])
    first = cfg["training_seeds"][0]
    gate = call(["train.py", "seq", "diagnostic", "--config", args.config, "--seed", str(first)])
    for seed in cfg["training_seeds"]:
        for task, kind in [
            ("a", "single"),
            ("b", "single"),
            ("b", "multi"),
            ("seq", "transformer"),
            ("seq", "final-pe"),
            ("seq", "final-set"),
            ("seq", "mlp"),
            ("seq", "lstm"),
        ]:
            call(
                [
                    "train.py",
                    task,
                    kind,
                    "--seed",
                    str(seed),
                    "--config",
                    args.config,
                    "--gate",
                    gate,
                ]
            )


if __name__ == "__main__":
    main()
