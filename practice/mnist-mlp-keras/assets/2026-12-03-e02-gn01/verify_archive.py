"""Verify the archived GN01 evidence entirely from its saved numbers and indices."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MEASURE = HERE/'measure_0txzj593'
REPORT = HERE/'analysis_0txzj593_viz01/report'


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify(original=None):
    manifest = (HERE/'SHA256SUMS.txt').read_text(encoding='ascii').splitlines()
    for row in manifest:
        expected, name = row.split('  ', 1)
        if sha(HERE/name) != expected:
            raise ValueError(f'Archive hash mismatch: {name}')
    verification = read(REPORT/'verification.json')
    hashes = verification['source_sha256']
    # The one local log contains an absolute path. Its original digest is retained in verification.json.
    measured_files = {p.relative_to(MEASURE).as_posix(): sha(p) for p in MEASURE.rglob('*') if p.is_file()}
    if measured_files != {k:v for k,v in hashes.items() if k != 'run.log'}:
        raise ValueError('Archived measurement differs from the original figure verification')
    if original is not None:
        current = {p.relative_to(original).as_posix(): sha(p) for p in original.rglob('*') if p.is_file()}
        if current != hashes:
            raise ValueError('Original local directory differs from the saved verification')
    cfg = read(MEASURE/'config.json')
    draws = csv_rows(MEASURE/'draws.csv')
    reference = np.load(MEASURE/'reference_gradient.npy', allow_pickle=False)
    norm = np.linalg.norm(reference)
    refcheck = read(MEASURE/'reference_check.json')
    np.testing.assert_allclose(norm, refcheck['reference_norm'], rtol=1e-12, atol=0)
    assert refcheck['difference_l2'] <= refcheck['tolerance_l2'] and refcheck['passed']
    weights = csv_rows(MEASURE/'weights.csv')
    assert all(r['weights_sha256'] == cfg['checkpoint']['weights_sha256'] and r['matches_checkpoint'] == 'True' for r in weights)
    exceed = {int(r['batch_size']):r for r in csv_rows(REPORT/'tables/relative_gt1.csv')}
    for summary in csv_rows(MEASURE/'summary.csv'):
        b, repeats = int(summary['batch_size']), int(summary['repeats'])
        group = [r for r in draws if int(r['batch_size']) == b]
        assert [int(r['draw']) for r in group] == list(range(1, repeats+1))
        a, q = (np.array([float(r[key]) for r in group]) for key in ('abs_error','rel_error'))
        np.testing.assert_allclose(q, a/norm, rtol=1e-12, atol=0)
        for values, unit in ((a,'abs'), (q,'rel')):
            stats = [values.mean(), values.std(ddof=1), np.median(values), np.percentile(values,95), np.sqrt(np.mean(values**2))]
            saved = [float(summary[f'{unit}_{k}']) for k in ('mean','sample_sd','median','p95','rmse')]
            np.testing.assert_allclose(stats, saved, rtol=1e-12, atol=0)
        mean = np.load(MEASURE/f'mean_gradient_B{b}.npy', allow_pickle=False)
        np.testing.assert_allclose(np.linalg.norm(mean-reference), float(summary['mean_gradient_abs_error']), rtol=1e-12)
        assert np.count_nonzero(q>1) == int(exceed[b]['n_gt_1'])
        rng = np.random.default_rng(np.random.SeedSequence([cfg['measurement']['sampling_seed'], b]))
        sampled = np.load(MEASURE/f'indices_B{b}.npy', allow_pickle=False)
        assert sampled.shape == (repeats, b)
        for row in sampled:
            np.testing.assert_array_equal(row, rng.choice(cfg['n'], size=b, replace=False))
    print(f'{len(manifest)} archive hashes; {len(measured_files)} archived measurement files; '
          f'{len(draws)} draws and index rows; {len(exceed)} summary groups; {len(weights)} matching weight checks.')
    if original is not None:
        print(f'{len(hashes)} original measurement hashes match (including local log).')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, help='Optional original local measurement directory')
    verify(parser.parse_args().original)
