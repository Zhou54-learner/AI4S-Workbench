"""Start or resume one serial, isolated 25-case matrix after a synthetic self-check."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

from protocol import HERE, PROBE_FILE_SHA, REVIEW, identity, matrix, records, settings
from engine import build, train_case
import numpy as np


def environment():
    env, revision = records.environment()
    env['legacy_source_sha256'] = env.pop('source_sha256')
    env['legacy_source_sha256']['settings.py'] = revision['settings_sha256']
    env['source_sha256'] = {name: records.digest(HERE/name) for name in ('protocol.py','engine.py','run_matrix.py','selfcheck.py')}
    return env, revision['git_commit']


def orders(ids, cfg):
    rng = np.random.default_rng(cfg['seed'])
    return [records.ids_hash(ids[rng.permutation(len(ids))]) for _ in range(cfg['epochs'])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check', type=Path, required=True, help='Passing synthetic selfcheck.json')
    parser.add_argument('--resume', type=Path, help='Existing local matrix directory from this task')
    args = parser.parse_args()
    env, base_commit = environment()
    check = records.read_json(args.self_check)
    if check['state'] != 'passed' or check['environment_sha256'] != records.json_hash(env):
        raise ValueError('Synthetic check is absent or from different code/environment')
    training, valid, data = records.load_mnist()
    cfg = settings()
    old = records.read_json(REVIEW/'verification.json')
    if data != old['data'] or old['probe_sha256'] != PROBE_FILE_SHA:
        raise ValueError('Data or probe reference differs from the December 7 verification')
    hashes = orders(training[2], cfg)
    fingerprint = records.json_hash(dict(environment=env, data=data, config=cfg, cases=matrix(), orders=hashes, probe=PROBE_FILE_SHA))
    if args.resume:
        session = args.resume.resolve()
        manifest = records.read_json(session/'session.json')
        if manifest['fingerprint'] != fingerprint:
            raise ValueError('Resume requires identical source, environment, data and matrix')
    else:
        session = records.new_dir(HERE/'runs', 'matrix_')
        manifest = dict(fingerprint=fingerprint, started_utc=datetime.now(timezone.utc).isoformat(), base_commit=base_commit,
                        environment=env, settings=cfg, data=data, probe_file_sha256=PROBE_FILE_SHA, orders=hashes,
                        selfcheck=check, entries={}, failures=[])
    print('Matrix directory:', session, flush=True)
    with records.exclusive_case(session, 'matrix'):
        if (session/'COMPLETE').exists():
            if (session/'COMPLETE').read_text().strip() != records.digest(session/'integrity.json'):
                raise ValueError('Session seal mismatch')
            for filename, expected in records.read_json(session/'integrity.json').items():
                if records.digest(session/filename) != expected:
                    raise ValueError(f'Session file changed: {filename}')
            for entry in manifest['entries'].values():
                records.checked(session/'cases'/entry['directory'], entry['protocol_sha256'])
            print('Already complete:', session, flush=True)
            return
        manifest['state'] = 'running'
        records.save_json(session/'session.json', manifest)
        for depth in (2, 4, 8):
            template = session/f'initial_D{depth}.npz'
            if not template.exists():
                reference = next(c for c in matrix() if c['group'] == 'E04-01' and c['label'] == f'D{depth}-relu')
                model, _, _ = build(reference, cfg)
                np.savez_compressed(template, *model.get_weights())
            # Reconstruct the canonical template on resume as well.
            elif args.resume:
                reference = next(c for c in matrix() if c['label'] == f'D{depth}-relu')
                model, _, _ = build(reference, cfg)
                with np.load(template, allow_pickle=False) as archive:
                    for i, w in enumerate(model.get_weights()):
                        np.testing.assert_array_equal(w, archive[f'arr_{i}'])
        for case in matrix():
            name = identity(case)
            prefix = name.replace('/', '_') + '_'
            key = records.json_hash(dict(session=fingerprint, case=case))
            # Successful cases are sealed separately. A failed attempt always keeps its own directory.
            for marker in sorted((session/'cases').glob(prefix+'*/COMPLETE')):
                folder = marker.parent
                try:
                    records.checked(folder, key)
                except (ValueError, OSError, KeyError) as exc:
                    failure = dict(label=name, directory=folder.name, error='integrity', reason=str(exc))
                    if failure not in manifest['failures']:
                        manifest['failures'].append(failure)
                    continue
                break
            else:
                folder = records.new_dir(session/'cases', prefix)
                records.save_json(folder/'config.json', dict(case=case, settings=cfg, protocol_sha256=key,
                                  started_utc=datetime.now(timezone.utc).isoformat()))
                try:
                    initial = session/f"initial_D{len(case['hidden'])}.npz" if case['group'] == 'E04-01' else None
                    train_case(folder, case, cfg, training, valid, key, initial, hashes, PROBE_FILE_SHA)
                    records.seal(folder)
                except BaseException as exc:
                    failure = dict(label=name, directory=folder.name, error=type(exc).__name__, reason=str(exc))
                    records.save_json(folder/'failure.json', failure)
                    manifest['failures'].append(failure)
                    manifest['state'] = 'incomplete'
                    records.save_json(session/'session.json', manifest)
                    raise
            manifest['entries'][name] = dict(directory=folder.name, protocol_sha256=key,
                                              integrity_sha256=records.digest(folder/'integrity.json'))
            records.save_json(session/'session.json', manifest)
        manifest.update(state='complete', finished_utc=datetime.now(timezone.utc).isoformat())
        records.save_json(session/'session.json', manifest)
        # Session files include the three initialization templates; case files have individual seals.
        if not (session/'COMPLETE').exists():
            records.seal(session)
        print('Completed:', session, flush=True)


if __name__ == '__main__':
    main()
