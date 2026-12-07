"""Local E01 split, evidence files and verified result lookup. No training on import."""
import csv
import hashlib
import json
import os
import platform
import socket
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = HERE.parent / "runs" / "e02_e03_track_a"
E01 = ROOT / "experiments/mnist-mlp-keras/e01/results/environment.json"
NTRAIN, NVALID = 54_000, 6_000
os.environ.setdefault("KERAS_HOME", str(ROOT / ".venv/.keras"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv/.matplotlib"))
os.environ["KERAS_BACKEND"] = "tensorflow"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    # Publish one complete JSON at a time. Failures leave the last valid status readable.
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_hash(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def ids_hash(ids):
    return hashlib.sha256(np.ascontiguousarray(ids, dtype="<i4").tobytes()).hexdigest()


def load_mnist():
    evidence = read_json(E01)
    archive = Path(os.environ["KERAS_HOME"]) / "datasets/mnist.npz"
    if digest(archive) != evidence['npz_sha256']:
        raise ValueError("MNIST archive differs from E01")
    order = np.random.default_rng(evidence['split_seed']).permutation(NTRAIN + NVALID).astype(np.int32)
    tr, va = order[:NTRAIN], order[NTRAIN:]
    if (ids_hash(tr), ids_hash(va)) != (evidence['train_indices_sha256_le_i32'], evidence['val_indices_sha256_le_i32']):
        raise ValueError("MNIST membership or order differs from E01")
    with np.load(archive, allow_pickle=False) as z:
        x, y = z['x_train'], z['y_train']
    def subset(ids):
        return x[ids].astype(np.float32) / 255.0, y[ids], ids
    return subset(tr), subset(va), dict(dataset="MNIST", dataset_sha256=evidence['npz_sha256'],
        split_seed=evidence['split_seed'], train_ids_sha256=ids_hash(tr), validation_ids_sha256=ids_hash(va),
        train_n=NTRAIN, validation_n=NVALID)


def git_commit():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()


def environment():
    import keras
    import matplotlib
    import tensorflow as tf
    flags = ('TF_DETERMINISTIC_OPS', 'TF_ENABLE_ONEDNN_OPTS', 'CUDA_VISIBLE_DEVICES',
             'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS', 'OMP_NUM_THREADS', 'PYTHONHASHSEED')
    engine = ('config.py', 'records.py', 'train.py', 'run.py')
    versions = dict(python=platform.python_version(), os=platform.platform(), machine=platform.machine(),
                    processor=platform.processor(), cpu_count=os.cpu_count(), numpy=np.__version__,
                    keras=keras.__version__, tensorflow=tf.__version__, matplotlib=matplotlib.__version__,
                    backend=keras.backend.backend(), float_policy=keras.mixed_precision.global_policy().name,
                    devices=[{'type': d.device_type, 'name': d.name,
                              'details': tf.config.experimental.get_device_details(d)}
                             for d in tf.config.list_physical_devices()], flags={k: os.getenv(k) for k in flags},
                    source_sha256={name: digest(HERE/name) for name in engine})
    # Unrelated commits do not invalidate byte-identical code; record the actual revision separately.
    return versions, dict(git_commit=git_commit(), settings_sha256=digest(HERE/'settings.py'))


def new_dir(parent, prefix):
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=parent))


@contextmanager
def table(path):
    with path.open('x', newline='', encoding='utf-8') as file:
        writer = None
        def append(row):
            nonlocal writer
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            file.flush()
        yield append


def rows(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def seal(folder):
    files = {p.name: digest(p) for p in sorted(folder.iterdir()) if p.is_file()}
    save_json(folder/'integrity.json', files)
    (folder/'COMPLETE').write_text(digest(folder/'integrity.json') + '\n', encoding='ascii')


def checked(folder, key):
    manifest = folder/'integrity.json'
    if (folder/'COMPLETE').read_text(encoding='ascii').strip() != digest(manifest):
        raise ValueError(f"Integrity manifest changed in {folder}")
    for name, expected in read_json(manifest).items():
        if digest(folder/name) != expected:
            raise ValueError(f"Archived result changed: {folder/name}")
    record = read_json(folder/'result.json')
    if record['protocol_sha256'] != key or record['state'] != 'complete':
        raise ValueError(f"Invalid result association in {folder}")
    return record


@contextmanager
def exclusive_case(root, key):
    # One producer per resolved protocol, including concurrent stage invocations.
    locks = root/'locks'
    locks.mkdir(parents=True, exist_ok=True)
    path = locks/f'{key}.lock'
    try:
        with path.open('x', encoding='utf-8') as f:
            f.write(f"{socket.gethostname()} pid={os.getpid()}\n")
    except FileExistsError as exc:
        raise RuntimeError(f"Case already in progress. Check the owning process in {path} before retrying.") from exc
    try:
        yield
    finally:
        path.unlink()
