import unittest
from types import SimpleNamespace
import numpy as np
import tensorflow as tf
from data_phase2 import CFG, dev, prefix, rule_id
from evaluate_phase2 import Runner, probes
from worlds import inputs_only, pack, from_context
from models import build
from aligned import Aligned


class Phase2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool, cls.ss = dev()
        cls.batch = cls.ss["val"][:12]

    def test_dev_reconstruction_and_nested_prefix(self):
        self.assertEqual([len(a) for a in self.ss.values()], [1920, 320])
        self.assertTrue(set(self.pool["train"]).isdisjoint(self.pool["val"]))
        for full, one, two in zip(self.batch, prefix(self.batch, "l1"), prefix(self.batch, "l2")):
            self.assertEqual(full.context, one.context)
            self.assertEqual(one.ops, two.ops[:1])
            self.assertEqual(two.target, full.target[:2])
            self.assertEqual(one.target, from_context(full.context, full.start, one.ops))

    def test_pair_controls(self):
        for f, es in probes(self.pool["val"], "mixed").items():
            for a, b in zip(es[::2], es[1::2]):
                self.assertNotEqual(a.target[-1], b.target[-1])
                self.assertEqual([r[:2] for r in a.context], [r[:2] for r in b.context])
                self.assertEqual(a.start != b.start, f == "start")
                self.assertEqual(a.rule != b.rule, f == "context")
                if f == "order":
                    self.assertEqual(sorted(a.ops), sorted(b.ops))
                    self.assertNotEqual(a.ops, b.ops)
                elif f == "first_op":
                    self.assertEqual(a.ops[1:], b.ops[1:])
                    self.assertNotEqual(a.ops[0], b.ops[0])
                else:
                    self.assertEqual(a.ops, b.ops)

    def test_alignment_is_only_added_connection(self):
        x = pack(self.batch)[0]
        base = build("transformer", 5, 3, CFG["transformer"], 12)
        target = base(x, training=False).numpy()
        a = Aligned(CFG["transformer"], inject=False)
        a(x)
        a.set_weights(base.get_weights())
        self.assertEqual(a.count_params(), base.count_params())
        np.testing.assert_array_equal(target, a(x, training=False).numpy())
        a.inject = True
        self.assertGreater(np.abs(target - a(x, training=False).numpy()).max(), 1e-5)
        p = x[-1].copy()
        p[:, 2:] = 3
        np.testing.assert_allclose(
            a(x, training=False).numpy()[:, :2],
            a((*x[:3], p), training=False).numpy()[:, :2],
            atol=1e-5,
        )

    def test_t1_loop_is_prediction_driven(self):
        # Always return state 3; the very next call must receive 3 even where the oracle disagrees.
        seen = []

        def fake(xs):
            seen.append((np.asarray(xs[1]), np.asarray(xs[2])))
            return tf.one_hot(tf.fill([len(xs[1]), 1], 3), 5)

        r = Runner.__new__(Runner)
        r.loop = True
        r.infer = fake
        es = [SimpleNamespace(context=e.context, start=e.start, ops=e.ops) for e in self.batch]
        x = inputs_only(es)
        z = r.logits(x, "ar")
        self.assertTrue((z.argmax(-1) == 3).all())
        np.testing.assert_array_equal(seen[0][0], x[1])
        self.assertTrue(all((s == 3).all() for s, _ in seen[1:]))
        for j, (_, op) in enumerate(seen):
            np.testing.assert_array_equal(op[:, 0], x[2][:, j])

    def test_old_rule_exclusion_by_fingerprint(self):
        from holdout import exclusions

        ex = exclusions()
        self.assertEqual(len(ex), 256)
        self.assertTrue({rule_id(r) for r in self.pool["val"]}.issubset(ex))


if __name__ == "__main__":
    unittest.main(verbosity=2)
