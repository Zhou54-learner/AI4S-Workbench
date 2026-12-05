"""Permutation worlds. IDs appear only in evidence, never in model tensors."""

from dataclasses import dataclass
from itertools import combinations, product
from math import factorial
import hashlib
import json
import random
import numpy as np
from common import rows, save

SPLITS = ("train", "val", "test")


def validate(rule):
    if not rule or not rule[0]:
        raise ValueError("empty world")
    n = len(rule[0])
    expected = list(range(n))
    if any(sorted(p) != expected for p in rule):
        raise ValueError("every operation must be a permutation on the same states")


def oracle(rule, start, ops):
    s = start
    states = []
    for op in ops:
        s = rule[op][s]
        states.append(s)
    return tuple(states)


def from_context(context, start, ops):
    lookup = {(s, o): v for s, o, v in context}
    current = start
    answer = []
    for o in ops:
        current = lookup[current, o]
        answer.append(current)
    return tuple(answer)


def rule_id(rule):
    return hashlib.sha256(json.dumps(rule, separators=(",", ":")).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Example:
    rule: tuple
    context: tuple  # shuffled triples (source, operation, destination)
    start: int
    ops: tuple
    target: tuple


def example(rule, start, ops, rng, order=None):
    n = len(rule[0])
    records = [(s, o, dest) for o, p in enumerate(rule) for s, dest in enumerate(p)]
    if order is None:
        rng.shuffle(records)
    else:
        records = [records[o * n + s] for s, o, _ in order]
    return Example(rule, tuple(records), start, tuple(ops), oracle(rule, start, ops))


def split_rules(spec, rng):
    n, m, total = spec["n"], spec["m"], sum(spec["rules"])
    if not (n > 0 and m > 0 and total <= factorial(n) ** m and all(k > 0 for k in spec["rules"])):
        raise ValueError("invalid split counts or exhausted rule space")
    rules = []
    seen = set()
    while len(rules) < total:
        r = tuple(tuple(rng.sample(range(n), n)) for _ in range(m))
        if r not in seen:
            validate(r)
            rules.append(r)
            seen.add(r)
    a, b, _ = spec["rules"]
    return dict(zip(SPLITS, (rules[:a], rules[a : a + b], rules[a + b :])))


def samples(pool, count, lengths, rng):
    n, m = len(pool[0][0]), len(pool[0])
    lo, hi = lengths
    result = []
    if not (1 <= lo <= hi and count > 0):
        raise ValueError("bad query bounds")
    for r in pool:
        if lo == hi == 1:
            grid = list(product(range(n), range(m)))
            rng.shuffle(grid)
            if count > len(grid):
                raise ValueError("single-step grid exhausted")
            result.extend(example(r, s, (o,), rng) for s, o in grid[:count])
            continue
        # Cycle through lengths in shuffled order; sample starts and each operation uniformly.
        schedule = list(range(lo, hi + 1))
        rng.shuffle(schedule)
        for i in range(count):
            ops = tuple(rng.randrange(m) for _ in range(schedule[i % len(schedule)]))
            result.append(example(r, rng.randrange(n), ops, rng))
    rng.shuffle(result)
    return result


def bundle(spec, seed):
    rng = random.Random(seed)
    pools = split_rules(spec, rng)
    sets = {
        k: samples(pools[k], count, spec["lengths"], rng)
        for k, count in zip(SPLITS, spec["queries"], strict=True)
    }
    return pools, sets


def audit(pools, sets):
    result = {"splits": {}, "cross_split": {}}
    signatures = {}
    exact = {}
    for k, seq in sets.items():
        rules = set(pools[k])
        assert len(rules) == len(pools[k])
        signatures[k] = set()
        exact[k] = set()
        for r in rules:
            validate(r)
        n = len(seq[0].rule[0])
        m = len(seq[0].rule)
        for e in seq:
            assert (
                e.rule in rules
                and len(e.context) == n * m
                and len({(s, o) for s, o, _ in e.context}) == n * m
            )
            assert all(e.rule[o][s] == v for s, o, v in e.context)
            assert from_context(e.context, e.start, e.ops) == e.target
            signatures[k].add((e.rule, e.start, e.ops))
            exact[k].add((e.context, e.start, e.ops))
        result["splits"][k] = dict(
            rules=len(rules),
            examples=len(seq),
            unique_queries=len(signatures[k]),
            starts=np.bincount([e.start for e in seq], minlength=n).tolist(),
            operations=np.bincount([o for e in seq for o in e.ops], minlength=m).tolist(),
        )
    for i, j in combinations(sets, 2):
        counts = dict(
            shared_rules=len(set(pools[i]) & set(pools[j])),
            shared_semantic_samples=len(signatures[i] & signatures[j]),
            shared_ordered_samples=len(exact[i] & exact[j]),
        )
        assert not any(counts.values())
        result["cross_split"][i + "-" + j] = counts
    return result


def save_bundle(path, pools, sets):
    path.mkdir(exist_ok=False)
    save(path / "audit.json", audit(pools, sets))
    save(path / "rules.json", {k: {rule_id(r): r for r in v} for k, v in pools.items()})

    def digits(seq):
        return " ".join(map(str, seq))

    rows(
        path / "episodes.csv",
        [
            dict(
                split=k,
                index=i,
                rule=rule_id(e.rule),
                start=e.start,
                ops=digits(e.ops),
                target=digits(e.target),
                record_order=digits(o * len(e.rule[0]) + s for s, o, _ in e.context),
            )
            for k, ss in sets.items()
            for i, e in enumerate(ss)
        ],
    )


def inputs_only(seq, width=None):
    """Build encoder tensors without accessing labels, intermediate states or rule IDs."""
    width = width or max(len(e.ops) for e in seq)
    ops = np.full((len(seq), width), -1, "int32")
    for i, e in enumerate(seq):
        ops[i, : len(e.ops)] = e.ops
    return (
        np.asarray([e.context for e in seq], "int32"),
        np.asarray([e.start for e in seq], "int32"),
        ops,
    )


def pack(seq, width=None):
    # Only the teacher-forced path needs the gold prefix. 0=PAD, 1=BOS, s+2=state.
    r, s, ops = inputs_only(seq, width)
    target = np.full_like(ops, -1)
    dec = np.zeros_like(ops)
    dec[:, 0] = 1
    for i, e in enumerate(seq):
        l = len(e.ops)
        target[i, :l] = e.target
        dec[i, 1:l] = np.asarray(e.target[:-1]) + 2
    return (r, s, ops, dec), target


if __name__ == "__main__":
    import argparse
    from common import config, new_run

    parser = argparse.ArgumentParser(description="Generate and audit a fresh, traceable split.")
    parser.add_argument("task", choices=["a", "b", "seq"])
    parser.add_argument("--config")
    args = parser.parse_args()
    cfg = config(args.config)
    p = new_run("worlds-" + args.task)
    save(p / "config.json", cfg)
    save_bundle(p / "split", *bundle(cfg[args.task], cfg["split_seed"]))
    print(p)
