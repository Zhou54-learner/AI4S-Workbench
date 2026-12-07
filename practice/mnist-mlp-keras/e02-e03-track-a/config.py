"""Track A control panel. Epoch numbers in schedules start at one."""
from dataclasses import dataclass
from math import ceil, isfinite

from settings import (BASELINE, BATCH_PHASES, BATCH_SIZE, BATCH_SIZES, DEPTHS, DEPTH_WIDTH,
                      EPOCHS, FIXED_TOTAL, HIDDEN_ACTIVATION, LEARNING_RATE, LR_PHASES, OPTIMIZER,
                      OUTPUT_ACTIVATION, PROBE_SEED, PROBE_SIZE, SCALED_RATES, TARGET_STEPS,
                      TRAINING_SEED, VALIDATE_EVERY_STEPS, VALIDATION_BATCH_SIZE, WIDTHS)


@dataclass(frozen=True)
class Case:
    name: str
    hidden: tuple[int, ...] = BASELINE
    batches: tuple[tuple[int, int], ...] = ((1, BATCH_SIZE),)
    rates: tuple[tuple[int, float], ...] = ((1, LEARNING_RATE),)
    epochs: int = EPOCHS
    target: int | None = None
    stride: int = VALIDATE_EVERY_STEPS
    seed: int = TRAINING_SEED


def cases():
    matrix = []
    for b, rate in zip(BATCH_SIZES, SCALED_RATES, strict=True):
        batch = ((1, b),)
        matrix.extend([Case(f"E02-01/B{b}", batches=batch),
                       Case(f"E02-02/B{b}", batches=batch, target=TARGET_STEPS),
                       Case(f"E02-03A/fixed-B{b}", batches=batch),
                       Case(f"E02-03A/scaled-B{b}", batches=batch, rates=((1, rate),))])
    matrix.extend([Case("E02-03B/S01"), Case("E02-03B/S02", rates=LR_PHASES),
                   Case("E02-03B/S03", batches=BATCH_PHASES)])
    matrix.extend(Case(f"E03-01/W{w}", hidden=(w, w)) for w in WIDTHS)
    matrix.extend(Case(f"E03-02/D{d}", hidden=(DEPTH_WIDTH,) * d) for d in DEPTHS)
    matrix.extend(Case(f"E03-03/D{len(h)}", hidden=h) for h in FIXED_TOTAL)
    matrix.append(Case("E03-03/baseline"))
    return matrix


def select(selectors):
    catalog = cases()
    wanted = set()
    for label in selectors:
        matches = [c.name for c in catalog if label in ("all", c.name, c.name.split('/')[0], c.name[:3])]
        if not matches:
            raise ValueError(f"Unknown case, matrix or stage: {label}")
        wanted.update(matches)
    return sorted((c for c in catalog if c.name in wanted), key=lambda c: c.name.split('/')[0])


def current(phases, epoch):
    return next(v for first, v in reversed(phases) if first <= epoch)


def protocol(case, n):
    """Resolve budgets to actual traversals and observation nodes before comparing cases."""
    if n < 1 or min(case.epochs, case.stride, *case.hidden) < 1 or not case.hidden:
        raise ValueError("Empty dataset, budget or hidden layer")
    if VALIDATION_BATCH_SIZE < 1 or PROBE_SIZE < 1:
        raise ValueError("Validation batch size and probe size must be positive")
    if case.target is not None and case.target < 1:
        raise ValueError("Update target must be positive")
    for phases in (case.batches, case.rates):
        starts = [first for first, _ in phases]
        if not starts or starts[0] != 1 or starts != sorted(set(starts)):
            raise ValueError("Schedules must start at epoch 1 in strictly increasing order")
    if any(not isinstance(b, int) or b < 1 for _, b in case.batches):
        raise ValueError("Batch size must be a positive integer")
    if any(not isfinite(lr) or lr <= 0 for _, lr in case.rates):
        raise ValueError("Learning rates must be positive and finite")
    passes, nodes = [], []
    step = 0
    while (len(passes) < case.epochs if case.target is None else step < case.target):
        epoch = len(passes) + 1
        batch = current(case.batches, epoch)
        updates = ceil(n / batch)
        if case.target is not None:
            updates = min(updates, case.target - step)
        passes.append(dict(epoch=epoch, batch_size=batch, learning_rate=current(case.rates, epoch),
                           updates=updates, samples=min(n, updates * batch)))
        step += updates
        if case.target is None:
            nodes.append(step)
    if case.target is not None:
        nodes = list(range(case.stride, step, case.stride)) + [step]
    # The shared baseline carries the E03 observation protocol in either execution order.
    baseline_epochs = [ceil(n / BATCH_SIZE) * epoch for epoch in range(1, EPOCHS+1)]
    baseline = (case.hidden == BASELINE and nodes == baseline_epochs and
                all(t['batch_size'] == BATCH_SIZE and t['learning_rate'] == LEARNING_RATE and
                    t['samples'] == n for t in passes))
    probe = case.name.startswith('E03-') or baseline
    if probe and HIDDEN_ACTIVATION != 'relu':
        raise ValueError('The E03 zero-activation protocol requires ReLU hidden layers')
    return dict(seed=case.seed, hidden=list(case.hidden), optimizer=OPTIMIZER,
                hidden_activation=HIDDEN_ACTIVATION, output_activation=OUTPUT_ACTIVATION,
                passes=passes, validation_steps=nodes, validation_batch_size=VALIDATION_BATCH_SIZE,
                probe_size=min(PROBE_SIZE, n) if probe else 0, probe_seed=PROBE_SEED if probe else None)
