"""Numerical checks on 13 artificial 28x28 arrays. Never opens the MNIST cache."""

import csv
import logging

import gradient_noise as app  # sets the same environment; importing never starts training
import numpy as np

from gradients import batch_gradient, measure, relative, stats, variable_layout, weights_hash, write_json
from plots import render_plots, rmse_scaling


def numpy_gradient(weights, x, y):
    """Independent float64 backprop for the three Dense layers, no Keras loss or GradientTape."""
    w1, b1, w2, b2, w3, b3 = weights
    a0 = x.astype(np.float64).reshape(len(y), -1)
    z1 = a0 @ w1 + b1
    a1 = np.maximum(z1, 0)
    z2 = a1 @ w2 + b2
    a2 = np.maximum(z2, 0)
    logits = a2 @ w3 + b3
    ex = np.exp(logits - logits.max(axis=1, keepdims=True))
    d3 = ex / ex.sum(axis=1, keepdims=True)
    d3[np.arange(len(y)), y] -= 1
    d3 /= len(y)
    d2 = (d3 @ w3.T) * (z2 > 0)
    d1 = (d2 @ w2.T) * (z1 > 0)
    return np.concatenate([a.ravel() for a in (a0.T @ d1, d1.sum(axis=0), a1.T @ d2, d2.sum(axis=0),
                                               a2.T @ d3, d3.sum(axis=0))])


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_zero_case(run, prototype, cfg):
    # A separate fixture, not the checkpoint: class 0 probability rounds to 1 for every example.
    zero_model = app.keras.models.clone_model(prototype)
    weights = [np.zeros_like(w) for w in zero_model.get_weights()]
    weights[-1][0] = 1000
    zero_model.set_weights(weights)
    run.mkdir()
    cfg = cfg | dict(batch_sizes=[1, 3], repeats=1, reference_chunk_size=2, crosscheck_chunk_size=1, save_draw_gradients=False)
    write_json(run / "config.json", dict(stage="measure", dataset="synthetic", n=3, measurement=cfg))
    measure(zero_model, np.zeros((3, 28, 28), np.float32), np.zeros(3, np.int32), run, cfg, weights_hash(zero_model))
    assert not app.read_json(run / "reference_check.json")["relative_defined"]
    assert all(float(r["abs_error"]) == 0 and r["rel_error"] == "" for r in rows(run / "draws.csv"))
    for r in rows(run / "summary.csv"):
        assert r["abs_sample_sd"] == r["mean_gradient_rel_error"] == "" and all(not r["rel_"+k] for k in stats([0]))
    render_plots(run, run / "figures")
    assert app.read_json(run / "figures/rmse_fit.json")["zero_rmse_sizes"] == [1, 3]


def validate(run):
    app.check_split(app.e01_indices())  # integer IDs only; no MNIST images or labels
    assert divmod(app.N_TRAIN, 1024) == (52, 752)
    rng = np.random.default_rng(123)
    x = rng.random((13, 28, 28), dtype=np.float32)
    y = np.arange(13, dtype=np.int32) % 10
    valid = rng.random((3, 28, 28), dtype=np.float32), np.array([2, 4, 6])
    train = run / "toy_training"
    train.mkdir()
    training = app.training_settings() | dict(epochs=1, batch_size=4, training_seed=17)
    app.fit_checkpoint(train, (x, y), valid, training, "synthetic")
    model, checkpoint = app.load_frozen(train, "synthetic")
    assert checkpoint["optimizer_updates"] == 4 and getattr(model, "optimizer", None) is None
    cfg = app.measurement_settings() | dict(batch_sizes=[2, 5, 8], repeats=4, sampling_seed=713,
                                            reference_chunk_size=5, crosscheck_chunk_size=4, save_draw_gradients=True)
    write_json(run / "config.json", dict(stage="measure", dataset="synthetic", n=len(y), data_seed=123,
                                         checkpoint=checkpoint, measurement=cfg))
    measure(model, x, y, run, cfg, checkpoint["weights_sha256"])
    ref = np.load(run / "reference_gradient.npy")
    one = batch_gradient(model, x, y)
    weights = [w.astype(np.float64) for w in model.get_weights()]
    exact = numpy_gradient(weights, x, y)
    assert one.dtype == ref.dtype == np.float64 and one.shape == ref.shape == (109_386,)
    for block in variable_layout(model):  # all six kernel/bias slices separately, not just the norm
        s = slice(block["start"], block["stop"])
        np.testing.assert_allclose(one[s], exact[s], rtol=2e-5, atol=2e-7)
        np.testing.assert_allclose(ref[s], exact[s], rtol=2e-5, atol=2e-7)
    ref_check = app.read_json(run / "reference_check.json")
    assert ref_check["passed"] and [p["last"] for p in ref_check["partitions"]] == [3, 1]
    ref_norm = np.linalg.norm(ref)
    raw = rows(run / "draws.csv")
    assert len(raw) == len(cfg["batch_sizes"]) * cfg["repeats"]
    max_draw_delta = 0.
    for row in rows(run / "summary.csv"):
        b = int(row["batch_size"])
        ids = np.load(run / f"indices_B{b}.npy")
        stream = np.random.Generator(np.random.PCG64(np.random.SeedSequence([713, b])))
        np.testing.assert_array_equal(ids, [stream.choice(len(y), b, replace=False) for _ in range(4)])
        assert all(len(np.unique(ii)) == b for ii in ids) and np.all((0 <= ids) & (ids < len(y)))
        vectors = np.load(run / f"gradients_B{b}.npy")
        for positions, g in zip(ids, vectors, strict=True):
            analytic = numpy_gradient(weights, x[positions], y[positions])
            np.testing.assert_allclose(g, analytic, rtol=2e-5, atol=2e-7)
            max_draw_delta = max(max_draw_delta, float(np.linalg.norm(g - analytic)))
        errors = np.linalg.norm(vectors - ref, axis=1)
        group = [d for d in raw if int(d["batch_size"]) == b]
        assert [int(d["draw"]) for d in group] == [1, 2, 3, 4]
        for prefix, values in (("abs", errors), ("rel", errors / ref_norm)):
            np.testing.assert_allclose([float(d[f"{prefix}_error"]) for d in group], values, rtol=1e-12)
            for k, v in stats(values).items():
                np.testing.assert_allclose(float(row[f"{prefix}_{k}"]), v, rtol=1e-12)
        avg = vectors.mean(axis=0)
        np.testing.assert_allclose(np.load(run / f"mean_gradient_B{b}.npy"), avg, atol=1e-14)
        distance = np.linalg.norm(avg - ref)
        np.testing.assert_allclose([float(row["mean_gradient_abs_error"]), float(row["mean_gradient_rel_error"])],
                                   [distance, distance / ref_norm], rtol=1e-12)
    # Hand-check statistics independently of the production table, including the R=1 and near-zero cases.
    expected = dict(mean=7/3, sample_sd=np.sqrt(7/3), median=2, p95=3.8, rmse=np.sqrt(7))
    for k, v in stats([1, 2, 4]).items():
        np.testing.assert_allclose(v, expected[k], atol=1e-14)
    assert stats([1])["sample_sd"] is None
    assert all(relative(1., norm, 1e-12) is None for norm in (0., 1e-13, 1e-12))
    assert relative(1., 2., 1e-12) == 0.5
    bs = np.array([2, 4, 8])
    np.testing.assert_allclose(rmse_scaling(bs, 3/np.sqrt(bs), 13)["slope"], -0.5, atol=1e-14)
    assert rmse_scaling(bs, np.zeros(3), 13)["slope"] is None
    render_plots(run, run / "figures")
    assert len(list((run / "figures").glob("*.png"))) == 5
    check_zero_case(run / "zero_case", model, cfg)
    checks = rows(run / "weights.csv")
    assert all(r["weights_sha256"] == checkpoint["weights_sha256"] for r in checks)
    assert weights_hash(model) == checkpoint["weights_sha256"] and app.file_hash(train / "checkpoint.keras") == checkpoint["checkpoint_sha256"]
    result = dict(dataset="synthetic, not MNIST", train_n=len(y), validation_n=len(valid[1]), synthetic_draws=len(raw),
                  trainable_tensors=len(variable_layout(model)), coordinates=ref.size, one_vs_numpy_l2=float(np.linalg.norm(one - exact)),
                  reference_vs_numpy_l2=float(np.linalg.norm(ref - exact)), cross_chunk_l2=ref_check["difference_l2"],
                  max_draw_vs_numpy_l2=max_draw_delta, matching_weight_checks=len(checks), weights_sha256=weights_hash(model),
                  separate_zero_case="2 draws; zero reference and RMSE, blank relative metrics and R=1 sample SD")
    write_json(run / "synthetic_checks.json", result)
    logging.info("Synthetic checks PASS: %s", result)


if __name__ == "__main__":
    output = app.new_run("synthetic-check")
    try:
        validate(output)
        (output / "COMPLETE").touch(exist_ok=False)
    except Exception:
        logging.exception("Synthetic check failed; not a formal experiment")
        raise
