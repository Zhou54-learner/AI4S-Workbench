"""Independent read-only recomputation of scores, pair tests, labels and new-rule separation."""

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from data_phase2 import BASE, HERE, load, rule_id, sha, validate
from curate import table


def verify(root):
    def ints(s):
        return tuple(map(int, s.split()))

    rules = load(BASE / "splits/seq/rules.json")
    new = load(root / "draw.json")
    protocol = load(root / "protocol.json")
    assert sha(root / "protocol.json") == new["protocol_sha256"]
    fresh = new["rules"]
    assert len(fresh) == protocol["new_rules"] == 64
    assert set(fresh).isdisjoint(set().union(*(d.keys() for d in rules.values())))
    assert len(fresh) == len({tuple(map(tuple, v)) for v in fresh.values()})
    assert all(rule_id(r) == h for h, r in fresh.items())
    all_scores = table(root / "scores.csv")
    all_pairs = table(root / "pairs.csv")
    n_examples = n_pairs = n_scores = 0
    fingerprints = {}
    for spec in load(root / "raw-index.json"):
        p = root / "raw" / spec["raw"]
        assert sha(p) == spec["sha256"]
        means = defaultdict(list)
        matches = defaultdict(list)
        local = defaultdict(list)
        vals = rules["val"] if spec["split"] == "validation" else fresh
        with gzip.open(p, "rt", encoding="utf8", newline="") as f:
            for r in csv.DictReader(f):
                rule = vals[r["rule"]]
                validate(rule)
                o = ints(r["ops"])
                gold = ints(r["gold"])
                pred = ints(r["pred"])
                state = int(r["start"])
                order = ints(r["order"])
                assert sorted(order) == list(range(15))
                lookup = {(i % 5, i // 5): rule[i // 5][i % 5] for i in order}
                assert len(o) == len(gold) == len(pred)
                ce = tuple(map(float, r["ce"].split()))
                assert len(ce) == len(o) and all(math.isfinite(v) and v >= 0 for v in ce)
                for a, y in zip(o, gold):
                    state = lookup[state, a]
                    assert state == y
                hit = [a == b for a, b in zip(gold, pred)]
                n_examples += 1
                c = r["cohort"]
                mode = r["mode"]
                local[(c, mode)].append((r["rule"], order, int(r["start"]), o, gold))
                if c.startswith("pair-"):
                    matches[c].append((r, pred[-1], gold[-1]))
                    continue
                for j, (a, b) in enumerate(zip(hit, ce), 1):
                    means[c, mode, str(j)].append((a, b))
                    means[c, mode, "all"].append((a, b))
                matches[c, mode].append((hit[-1], all(hit)))
        # All modes and models assigned a cohort must see identical examples and order.
        for (c, mode), fixtures in local.items():
            group = (spec["split"], spec["condition"], c)
            assert fixtures == fingerprints.setdefault(group, fixtures)

        def relevant(r):
            return all(
                str(r[k]) == str(spec[k]) for k in ("split", "kind", "condition", "seed", "update")
            )

        for r in filter(relevant, all_scores):
            k = (r["cohort"], r["mode"], r["step"])
            v = means.pop(k)
            n = len(v)
            assert int(r["n"]) == n
            assert math.isclose(
                sum(a for a, b in v) / n, float(r["accuracy"]), abs_tol=1e-12
            ) and math.isclose(sum(b for a, b in v) / n, float(r["ce"]), abs_tol=1e-10)
            if k[-1] == "all":
                m = matches[k[:2]]
                assert math.isclose(
                    sum(a for a, b in m) / len(m), float(r["final_acc"])
                ) and math.isclose(sum(b for a, b in m) / len(m), float(r["exact"]))
            n_scores += 1
        assert not means
        for r in filter(relevant, all_pairs):
            a = matches["pair-" + r["factor"]]
            changed = both = 0
            for (x, p1, y1), (y, p2, y2) in zip(a[::2], a[1::2], strict=True):
                factor = r["factor"]
                assert (
                    y1 != y2
                    and (x["start"] != y["start"]) == (factor == "start")
                    and (x["rule"] != y["rule"]) == (factor == "context")
                    and x["order"] == y["order"]
                )
                xo, yo = ints(x["ops"]), ints(y["ops"])
                if factor == "order":
                    assert sorted(xo) == sorted(yo) and xo != yo
                elif factor == "first_op":
                    assert xo[0] != yo[0] and xo[1:] == yo[1:]
                else:
                    assert xo == yo
                changed += p1 != p2
                both += p1 == y1 and p2 == y2
            n = len(a) // 2
            assert (n, changed, both) == tuple(
                int(r[k]) for k in ("pairs", "changed", "both_correct")
            )
            n_pairs += n
    assert n_scores == len(all_scores)
    return dict(
        raw_files=len(load(root / "raw-index.json")),
        prediction_rows=n_examples,
        scored_rows=n_scores,
        validated_model_pairs=n_pairs,
        new_rules=len(fresh),
        old_rule_overlap=0,
        passed=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", nargs="?", type=Path, default=HERE / "results")
    print(json.dumps(verify(p.parse_args().path), indent=2))
