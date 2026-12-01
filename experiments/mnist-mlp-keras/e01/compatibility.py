"""Optional seed-42 compatibility check. Only run copies in a NEW Track B runs directory."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from compare_tracks import EVIDENCE, HERE, METRICS, read_rows, write_rows


def main():
    practice = EVIDENCE.parents[1]
    cache = HERE / "runs"
    cache.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="compat42_", dir=cache))
    print("Compatibility directory:", out, flush=True)
    refs = read_rows(EVIDENCE / "run-index.csv")
    hashes = {name: h for h, name in (line.split("  ") for line in (EVIDENCE / "SHA256SUMS.txt").read_text().splitlines())}
    fixed = dict(zip(("F1", "F2", "F3", "F4", "F5"), ("0.00001", "0.0001", "0.001", "0.01", "0.1")))
    all_rows, checks = [], []
    for variant, ref in [*(('original_defaults', r) for r in refs),
                         ('plain_opdet', next(r for r in refs if r['strategy'] == 'F5'))]:
        key = ref['strategy']
        suffix = {'S01': '-schedule', 'S02': '-adaptive'}.get(key, '')
        name = f'E01-learning-rate{suffix}.py'
        source = (practice / name).read_bytes()
        assert hashlib.sha256(source).hexdigest() == hashes[name]
        if key in fixed:
            # Historical edits were not captured. This edits only an in-memory COPY.
            old = b'\nlearning_rate=0.0001\r\n'
            assert source.count(old) == 1
            source = source.replace(old, f'\nlearning_rate={fixed[key]}\r\n'.encode('ascii'))
        work = out / f'{variant}_{key}'
        work.mkdir()
        script = work / name
        script.write_bytes(source)
        env = dict(os.environ, KERAS_HOME=str(HERE.parents[2] / '.venv/.keras'), KERAS_BACKEND='tensorflow',
                   MPLCONFIGDIR=str(HERE.parents[2] / '.venv/.matplotlib'), MPLBACKEND='Agg', CUDA_VISIBLE_DEVICES='-1')
        env.pop('TF_DETERMINISTIC_OPS', None)
        if variant == 'plain_opdet':
            env['TF_DETERMINISTIC_OPS'] = '1'
        print(variant, key, flush=True)
        with (work / 'console.log').open('x', encoding='utf8') as log:
            subprocess.run([sys.executable, '-X', 'utf8', str(script)], stdout=log, stderr=subprocess.STDOUT,
                           check=True, cwd=work, env=env)
        history, = (work / 'runs').glob('train_relu_*/results/training_history.csv')
        original = EVIDENCE / ref['source_run'] / 'training_history.csv'
        observed, archived = read_rows(history), read_rows(original)
        assert [int(r['epoch']) for r in observed] == list(range(1, 11)) and len(archived) == 10
        check = dict(variant=variant, seed=42, strategy=key, copied_script_sha256=hashlib.sha256(source).hexdigest(),
                     reference_csv_sha256=ref['csv_sha256'], replay_csv_sha256=hashlib.sha256(history.read_bytes()).hexdigest(),
                     csv_byte_equal=history.read_bytes() == original.read_bytes())
        assert hashlib.sha256(original.read_bytes()).hexdigest() == ref['csv_sha256']
        for m in METRICS:
            check[f'max_abs_delta_{m}'] = max(abs(float(a[m]) - float(b[m])) for a, b in zip(archived, observed, strict=True))
        checks.append(check)
        all_rows.extend(dict(variant=variant, seed=42, strategy=key, epoch=r['epoch'], **{m: r[m] for m in METRICS},
                             learning_rate=r.get('learning_rate')) for r in observed)
    write_rows(out / 'compatibility_checks.csv', checks)
    write_rows(out / 'compatibility_epochs.csv', all_rows)
    print(json.dumps([(r['variant'], r['strategy'], r['csv_byte_equal']) for r in checks]), flush=True)


if __name__ == '__main__':
    main()
