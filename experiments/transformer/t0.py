"""One fixed example, no bias or output projection. All NumPy arrays are float64."""

import argparse
import numpy as np
from common import config, new_run, rows, save, setup

X = np.array(
    [
        [1, 0, 0, 1, 0, 1, 0],
        [1, 0, 0, -1, 1, 0, 0],
        [0, 1, 0, 1, 1, 0, 0],
        [0, 1, 0, -1, 0, 0, 1],
        [1, 0, 0, 1, 0, 0, 0],
    ],
    dtype=np.float64,
)
TARGET = np.array([0.0, 1.0, 0.0])


def initial():
    q = np.zeros((7, 2))
    q[0, 0], q[1, 0], q[3, 1] = 1, -1, 1
    k = q.copy()
    k[3, 1] = 0.5
    v = np.zeros((7, 3))
    v[4:] = np.eye(3)
    return {"WQ": q, "WK": k, "WV": v}


def softmax(z):
    exp = np.exp(z - z.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def forward(w):
    q, k, v = (X @ w[key] for key in ("WQ", "WK", "WV"))
    s = q @ k.T
    z = s / np.sqrt(q.shape[1])
    masked = z.copy()
    masked[4, 4] = -np.inf
    a = softmax(masked)
    y = a @ v
    p = softmax(y[4])
    loss = np.logaddexp.reduce(y[4]) - y[4, 1]
    return dict(Q=q, K=k, V=v, S=s, Z=z, Z_masked=masked, A=a, Y=y, y5=y[4], p=p, loss=loss)


def backward(f):
    dy = np.zeros_like(f["Y"])
    dy[4] = f["p"] - TARGET
    dv = f["A"].T @ dy
    da = dy @ f["V"].T
    # Softmax Jacobian-vector product for EACH ROW, including the zero masked weight.
    a = f["A"]
    dz = a * (da - (da * a).sum(axis=1, keepdims=True))
    ds = dz / np.sqrt(f["Q"].shape[1])
    dq = ds @ f["K"]
    dk = ds.T @ f["Q"]
    return dict(
        dy5=dy[4],
        dY=dy,
        dV=dv,
        dA=da,
        dZ=dz,
        dS=ds,
        dQ=dq,
        dK=dk,
        dWQ=X.T @ dq,
        dWK=X.T @ dk,
        dWV=X.T @ dv,
    )


def finite(w, eps):
    out = {}
    for key, array in w.items():
        grad = np.empty_like(array)
        for ix in np.ndindex(array.shape):
            plus = {**w, key: array.copy()}
            minus = {**w, key: array.copy()}
            plus[key][ix] += eps
            minus[key][ix] -= eps
            grad[ix] = (forward(plus)["loss"] - forward(minus)["loss"]) / (2 * eps)
        out[key] = grad
    return out


def tape(w):
    import tensorflow as tf

    x = tf.constant(X)
    ws = [tf.Variable(v, dtype=tf.float64) for v in w.values()]
    with tf.GradientTape() as t:
        q, k, v = [tf.matmul(x, wi) for wi in ws]
        z = tf.matmul(q, k, transpose_b=True) / tf.sqrt(tf.cast(tf.shape(k)[1], tf.float64))
        z = tf.tensor_scatter_nd_update(z, [[4, 4]], tf.constant([-np.inf], tf.float64))
        logits = tf.matmul(tf.nn.softmax(z), v)[-1:]
        loss = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=[1], logits=logits)[0]
    return dict(zip(w, (g.numpy() for g in t.gradient(loss, ws)), strict=True))


def serial(a):
    a = np.asarray(a)
    if a.ndim == 0:
        return a.item() if np.isfinite(a) else "-inf"
    return [serial(i) for i in a]


def run(cfg):
    opt = cfg["t0"]
    out = new_run("t0")
    save(out / "environment.json", setup(cfg, 0))
    save(out / "config.json", cfg)
    w = initial()
    f = forward(w)
    g = backward(f)
    fd = finite(w, opt["epsilon"])
    ad = tape(w)
    records = []
    metrics = {}
    for key, a in w.items():
        for i, j in np.ndindex(a.shape):
            records.append(
                dict(
                    matrix=key,
                    row=i,
                    col=j,
                    analytic=g["d" + key][i, j],
                    finite=fd[key][i, j],
                    tape=ad[key][i, j],
                )
            )
    for name, other in [("finite", fd), ("tape", ad)]:
        a = np.concatenate([g["d" + k].ravel() for k in w])
        b = np.concatenate([other[k].ravel() for k in w])
        diff = a - b
        metrics[name] = dict(
            max_abs=float(abs(diff).max()),
            relative_l2=float(
                np.linalg.norm(diff) / max(np.linalg.norm(a), np.linalg.norm(b), 1e-15)
            ),
        )
    rows(out / "parameter-check.csv", records)
    save(out / "errors.json", metrics)
    save(out / "backward.json", {k: serial(v) for k, v in g.items()})
    states = {}
    for name, update in [("Initial", ()), ("QK", ("WQ", "WK")), ("V", ("WV",)), ("All", tuple(w))]:
        u = {k: (v - opt["lr"] * g["d" + k] if k in update else v.copy()) for k, v in w.items()}
        h = forward(u)
        states[name] = {
            k: serial(v)
            for k, v in dict(**u, **h, contributions=h["A"][4, :, None] * h["V"]).items()
        }
    save(out / "states.json", dict(X=X.tolist(), target=TARGET.tolist(), states=states))
    assert (
        len(records) == 49
        and metrics["finite"]["max_abs"] < opt["fd_limit"]
        and metrics["tape"]["max_abs"] < opt["tape_limit"]
    )
    assert g["dZ"][4, 4] == 0 and not g["dV"][4].any() and not g["dY"][:4].any()
    assert (
        states["V"]["A"] == states["Initial"]["A"]
        and states["V"]["V"][4] != states["Initial"]["V"][4]
    )
    print(out, metrics, {k: v["loss"] for k, v in states.items()}, flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config")
    run(config(p.parse_args().config))
