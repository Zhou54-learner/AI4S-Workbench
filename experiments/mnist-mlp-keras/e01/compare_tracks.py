"""Read the protected Track A CSVs; write signed B − A differences for seed 42."""

import csv
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parents[2] / "practice/mnist-mlp-keras/assets/2026-12-01-e01"
METRICS = ("loss", "accuracy", "val_loss", "val_accuracy")


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare_seed42(epochs, output):
    b_rows = {(r["strategy"], int(r["epoch"])): r for r in read_rows(epochs) if int(r["seed"]) == 42}
    diffs = []
    for src in read_rows(EVIDENCE / "run-index.csv"):
        key = src["strategy"]
        path = EVIDENCE / src["source_run"] / "training_history.csv"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == src["csv_sha256"]
        track_a = read_rows(path)
        assert [int(r["epoch"]) for r in track_a] == list(range(1, 11))
        for a in track_a:
            epoch = int(a["epoch"])
            b = b_rows[key, epoch]
            row = {"strategy": key, "source_run": src["source_run"], "seed": 42, "epoch": epoch}
            for metric in (*METRICS, "learning_rate"):
                x = float(a[metric]) if metric in a else None
                y = float(b[metric])
                row.update({f"a_{metric}": x, f"b_{metric}": y,
                            f"delta_{metric}": y - x if x is not None else None})
            diffs.append(row)
    assert len(diffs) == 70
    write_rows(output, diffs)
    for key in dict.fromkeys(r["strategy"] for r in diffs):
        rows = [r for r in diffs if r["strategy"] == key]
        print("A/B", key, "max |B-A| (loss, acc, val_loss, val_acc):",
              [max(abs(r[f"delta_{m}"]) for r in rows) for m in METRICS], flush=True)
