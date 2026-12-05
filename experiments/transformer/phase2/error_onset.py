"""First failure at a fixed query length: do not mix easier/shorter episodes into early steps."""

import argparse
import csv
import gzip
from pathlib import Path
from data_phase2 import HERE, load, new_run, rows


def onset(root, length=6):
    output = []
    for meta in load(root / "raw-index.json"):
        if meta["split"] != "validation" or meta["condition"] != "mixed":
            continue
        counts = [[0, 0] for j in range(length)]
        with gzip.open(root / "raw" / meta["raw"], "rt", encoding="utf8") as f:
            for r in csv.DictReader(f):
                g = r["gold"].split()
                p = r["pred"].split()
                if (r["cohort"], r["mode"], len(g)) != ("val", "ar", length):
                    continue
                for j, (a, b) in enumerate(zip(g, p, strict=True)):
                    counts[j][0] += 1
                    if a != b:
                        counts[j][1] += 1
                        break
        for j, (at_risk, first_error) in enumerate(counts, 1):
            output.append(
                dict(
                    kind=meta["kind"],
                    seed=meta["seed"],
                    update=meta["update"],
                    length=length,
                    step=j,
                    correct_prefix_n=at_risk,
                    first_error_n=first_error,
                    surviving_n=at_risk - first_error,
                )
            )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, default=HERE / "results")
    p.add_argument("--length", type=int, default=6)
    a = p.parse_args()
    out = new_run("p2-onset")
    rows(out / "error-onset.csv", onset(a.archive, a.length))
    print(out)
