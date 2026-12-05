"""Common run settings; no environment installs, no overwrite of archived evidence."""

import csv
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def config(path=None):
    return json.loads(Path(path or ROOT / "config.json").read_text(encoding="utf-8-sig"))


def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def rows(path, records):
    if not records:
        raise ValueError("no records")
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=records[0])
        out.writeheader()
        out.writerows(records)


def new_run(label):
    d = ROOT / "runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + label)
    d.mkdir(parents=True, exist_ok=False)
    return d


def setup(cfg, seed):
    import tensorflow as tf
    import keras
    import numpy as np

    tf.config.threading.set_intra_op_parallelism_threads(cfg["threads"])
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    keras.utils.set_random_seed(seed)
    return dict(
        python=platform.python_version(),
        system=platform.system(),
        machine=platform.machine(),
        tensorflow=tf.__version__,
        keras=keras.__version__,
        numpy=np.__version__,
        devices=[x.device_type for x in tf.config.list_physical_devices()],
        intra_threads=cfg["threads"],
        inter_threads=1,
        determinism=True,
    )
