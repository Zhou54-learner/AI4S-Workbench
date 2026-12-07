"""List, plan, run or plot selected Track A conditions. No default training."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from config import protocol, select
from records import (NTRAIN, RUNS, checked, environment, exclusive_case, json_hash, load_mnist,
                     new_dir, save_json, seal)


def plan(cases, n=NTRAIN):
    unique = {}
    for case in cases:
        p = protocol(case, n)
        key = json_hash(p)
        source = unique.setdefault(key, case.name)
        action = 'run' if source == case.name else f'= {source}'
        print(f"{case.name:22} {sum(t['updates'] for t in p['passes']):6} steps  "
              f"{sum(t['samples'] for t in p['passes']):9} samples  {len(p['validation_steps']):2} nodes  {action}")
    print(f"{len(cases)} labels, {len(unique)} distinct protocols (before checking saved results)")


def run_selection(cases, data, root=RUNS):
    from train import train
    training, validation, identity = data
    versions, provenance = environment()
    session = new_dir(root/'sessions', 'selection_')
    print(f'Session: {session}', flush=True)
    manifest = dict(**provenance, state='running', started_utc=datetime.now(timezone.utc).isoformat(), dataset=identity['dataset'],
                    requested=[c.name for c in cases], entries=[])
    save_json(session/'selection.json', manifest)
    try:
        for case in cases:
            p = protocol(case, len(training[1]))
            key = json_hash(dict(protocol=p, data=identity, environment=versions))
            with exclusive_case(root, key):
                pool = root/'cases'
                completed = sorted(pool.glob(f'{key}_*/COMPLETE'))
                skipped = []
                for marker in completed:
                    folder = marker.parent
                    try:
                        result = checked(folder, key)
                    except (OSError, ValueError, KeyError) as exc:
                        skipped.append(dict(case_directory=folder.name, error=str(exc)))
                        continue
                    action = 'reused'
                    break
                else:
                    folder = new_dir(pool, f'{key}_')
                    save_json(folder/'config.json', dict(source_case=asdict(case), protocol=p, data=identity, protocol_sha256=key))
                    save_json(folder/'environment.json', dict(**versions, **provenance,
                              started_utc=datetime.now(timezone.utc).isoformat()))
                    try:
                        result = train(folder, p, training, validation, identity['dataset'], case.name, key)
                        seal(folder)
                    except BaseException as exc:
                        save_json(folder/'failure.json', dict(state='incomplete', error=type(exc).__name__, message=str(exc)))
                        raise
                    action = 'trained'
                manifest['entries'].append(dict(label=case.name, requested_config=asdict(case), action=action,
                    source_case=result['source_case'], case_directory=folder.name, protocol_sha256=key,
                    skipped_invalid_sources=skipped))
                save_json(session/'selection.json', manifest)
                print(f'{case.name} {action} ({folder.name})', flush=True)
        manifest['state'] = 'complete'
        save_json(session/'selection.json', manifest)
        seal(session)
    except BaseException as exc:
        manifest.update(state='incomplete', error=type(exc).__name__, message=str(exc))
        save_json(session/'selection.json', manifest)
        raise
    return session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')
    sub.add_parser('list', help='list all case IDs; no data loading')
    for name in ('plan', 'run'):
        command = sub.add_parser(name, help='preview budgets' if name == 'plan' else 'train missing cases')
        command.add_argument('selection', nargs='+', help='case IDs, matrix IDs, E02, E03, or all')
    plot = sub.add_parser('plot', help='render measured series from one or more completed selections')
    plot.add_argument('sessions', type=Path, nargs='+')
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
    elif args.command == 'list':
        for case in select(['all']):
            print(case.name)
    elif args.command == 'plot':
        from plots import render
        print(render(args.sessions))
    else:
        try:
            cases = select(args.selection)
        except ValueError as exc:
            parser.error(str(exc))
        plan(cases)
        if args.command == 'run':
            run_selection(cases, load_mnist())


if __name__ == '__main__':
    main()
