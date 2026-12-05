"""Small structural and numerical regression tests; no training on the test set."""

import random
import unittest
import numpy as np
import tensorflow as tf
from common import config
from evaluation import autoregress, pairs, predict
from models import build
from train import masked
from worlds import audit, bundle, from_context, oracle, pack, validate
import t0

C = config()
SPEC = C["seq"]


class MathTests(unittest.TestCase):
    def test_t0_forward(self):
        f = t0.forward(t0.initial())
        np.testing.assert_allclose(f["A"].sum(1), 1)
        mask = np.isneginf(f["Z_masked"])
        self.assertEqual(np.argwhere(mask).tolist(), [[4, 4]])
        np.testing.assert_allclose(
            f["A"][-1], [0.53877607, 0.26565361, 0.13098548, 0.06458484, 0], atol=5e-9
        )
        np.testing.assert_allclose(f["p"], [0.34840985, 0.40162407, 0.24996609], atol=5e-9)
        self.assertAlmostEqual(f["loss"], 0.912238789412742, 14)

    def test_t0_gradients(self):
        w = t0.initial()
        g = t0.backward(t0.forward(w))
        self.assertFalse(g["dS"][4, 4])
        self.assertFalse(g["dV"][-1].any())
        for independent, tol in [(t0.finite(w, 1e-6), 1e-7), (t0.tape(w), 1e-12)]:
            for k, b in independent.items():
                np.testing.assert_allclose(b, g["d" + k], atol=tol, rtol=0)


class WorldTests(unittest.TestCase):
    def test_oracle(self):
        r = ((1, 0, 2), (0, 2, 1))
        validate(r)
        self.assertEqual(oracle(r, 0, [0, 1]), (1, 2))
        self.assertEqual(oracle(r, 0, [1, 0]), (0, 1))
        with self.assertRaises(ValueError):
            validate(((1, 1, 2),))

    def test_split(self):
        for task in ("a", "b", "seq"):
            p, s = bundle(C[task], 7)
            report = audit(p, s)
            self.assertFalse(any(sum(d.values()) for d in report["cross_split"].values()))
            self.assertEqual((p, s), bundle(C[task], 7))
            self.assertNotEqual(bundle(C[task], 8)[0], p)
        bad = dict(s)
        bad["val"] = s["train"]
        self.assertRaises(AssertionError, audit, p, bad)

    def test_pairs(self):
        pool, _ = bundle(SPEC, 93)
        for kind in ("context", "order"):
            for a, b in pairs(kind, pool["test"], 30, random.Random(7), [2, 6]):
                self.assertNotEqual(a.target[-1], b.target[-1])
                self.assertEqual(a.start, b.start)
                self.assertEqual([v[:2] for v in a.context], [v[:2] for v in b.context])
                self.assertEqual(from_context(b.context, b.start, b.ops), b.target)
                if kind == "order":
                    self.assertEqual(a.context, b.context)
                    self.assertEqual(sorted(a.ops), sorted(b.ops))
                else:
                    self.assertEqual(a.ops, b.ops)
                    self.assertNotEqual(a.rule, b.rule)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tf.keras.utils.set_random_seed(7)
        _, ss = bundle(SPEC, 17)
        cls.es = sorted(ss["train"][:20], key=lambda e: -len(e.ops))
        cls.x, cls.y = pack(cls.es)
        cls.model = build("transformer", 5, 3, C["transformer"], 12)

    def logits(self, x):
        return self.model(tuple(x), training=False).numpy()

    def test_causal_mask(self):
        r, s, o, p = self.x
        q = p.copy()
        q[:, 2:] = 2 + (q[:, 2:] + 1) % 5
        np.testing.assert_allclose(
            self.logits((r, s, o, q))[:, :2], self.logits(self.x)[:, :2], atol=2e-5
        )

    def test_padding_and_context_order(self):
        r, s, o, p = self.x
        z = self.logits(self.x)
        pp = np.pad(p, ((0, 0), (0, 3)))
        op = np.pad(o, ((0, 0), (0, 3)), constant_values=-1)
        np.testing.assert_allclose(
            z, self.logits((r[:, ::-1], s, op, pp))[:, : p.shape[1]], atol=2e-5
        )
        loss, n, _ = masked(self.y, z)
        ref = masked(
            np.pad(self.y, ((0, 0), (0, 3)), constant_values=-1),
            np.pad(z, ((0, 0), (0, 3), (0, 0))),
        )
        self.assertAlmostEqual(float(loss), float(ref[0]), places=4)
        self.assertEqual(int(n), sum(len(e.ops) for e in self.es))

    def test_shift_and_free_run(self):
        r, s, o, p = self.x
        for i, e in enumerate(self.es):
            self.assertEqual(p[i, 0], 1)
            np.testing.assert_array_equal(p[i, 1 : len(e.ops)], np.array(e.target[:-1]) + 2)
        seen = []

        def fake(x):
            seen.append(np.asarray(x[-1]).copy())
            return tf.one_hot(tf.fill(np.shape(x[-1]), 4), 5)

        pred = autoregress(fake, r, s, o)
        self.assertTrue((pred == 4).all())
        self.assertTrue((seen[0][:, 1:] == 0).all())
        for j in range(1, len(seen)):
            self.assertTrue((seen[j][:, j] == np.where(o[:, j] >= 0, 6, 0)).all())

    def test_inference_has_no_labels(self):
        from types import SimpleNamespace

        raw = [SimpleNamespace(context=e.context, start=e.start, ops=e.ops) for e in self.es]
        self.assertEqual(predict(self.model, raw, "ar"), predict(self.model, self.es, "ar"))

    def test_final_set_control(self):
        r, s, o, p = self.x
        model = build("final-set", 5, 3, C["transformer"], 12)
        rev = o.copy()
        for i, e in enumerate(self.es):
            rev[i, : len(e.ops)] = e.ops[::-1]
        a = model((r, s, o, p), training=False)
        b = model((r, s, rev, np.zeros_like(p)), training=False)
        np.testing.assert_allclose(a, b, atol=2e-5)

    def test_single_step_order_invariance(self):
        r, s, o, p = self.x
        for k in ("multi", "single"):
            m = build(k, 5, 3, C[k], 12)
            a = m((r, s, o, p))
            b = m((r[:, ::-1], s, o, p))
            np.testing.assert_allclose(a, b, atol=1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
