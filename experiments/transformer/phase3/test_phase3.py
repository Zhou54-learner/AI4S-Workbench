import unittest
import numpy as np
import tensorflow as tf
from fixtures import CFG, dev, digest, inputs_only, pack, side_ids
from controlled import Controlled
from evaluate import ar, signal
from models import Transformer
from aligned import Aligned


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, sets = dev()
        cls.es = sets["val"][:24]
        cls.x, _ = pack(cls.es)
        cls.o = cls.x[2]

    def test_matched_graphs_and_initialization(self):
        x = self.x
        z = side_ids(self.o, "C1", "val")
        for active, ref in [
            (False, lambda: Transformer(5, 3, CFG["transformer"])),
            (True, lambda: Aligned(CFG["transformer"])),
        ]:
            tf.keras.utils.set_random_seed(17)
            old = ref()
            v = old(x, training=False).numpy()
            tf.keras.utils.set_random_seed(17)
            new = Controlled(active)
            w = new((*x, z), training=False).numpy()
            self.assertEqual(new.count_params(), 181317)
            self.assertEqual(digest(old.get_weights()), digest(new.get_weights()))
            np.testing.assert_array_equal(v, w)

    def test_derangement_and_padding(self):
        # With UNIQUE slot labels, any fixed index becomes directly detectable.
        o = np.array([[0, 1, 2, -1], [0, 1, 2, 3], [0, 1, -1, -1]], np.int32)
        for c in ("C2", "C3"):
            z = side_ids(o, c, "train", 2)
            self.assertTrue((z[o >= 0] != o[o >= 0]).all())
            self.assertTrue((z[o < 0] == -1).all())
            for a, b in zip(z, o):
                np.testing.assert_array_equal(np.sort(a), np.sort(b))
        for r in side_ids(np.full((4, 6), 2), "C3", "val"):
            np.testing.assert_array_equal(r, np.full(6, 2))

    def test_unrelated_stream_and_replay(self):
        a = self.o
        b = np.where(a < 0, -1, (a + 1) % 3)
        np.testing.assert_array_equal(side_ids(a, "C4", "train", 2), side_ids(b, "C4", "train", 2))
        for c in ("C3", "C4"):
            np.testing.assert_array_equal(side_ids(a, c, "val"), side_ids(a, c, "val"))
            self.assertFalse(np.array_equal(side_ids(a, c, "train", 1), side_ids(a, c, "train", 2)))

    def test_only_second_step_changed(self):
        a = self.o
        b = signal(a, "P", "val")
        self.assertTrue((a[:, 1] != b[:, 1]).all())
        np.testing.assert_array_equal(a[:, 0], b[:, 0])
        np.testing.assert_array_equal(a[:, 2:], b[:, 2:])

    def test_autoregression_and_side_stability(self):
        r, s, o = map(tf.convert_to_tensor, inputs_only(self.es))
        z = tf.convert_to_tensor(side_ids(self.o, "C3", "val"))
        seen = []

        def fake(x):
            seen.append(x[3].numpy().copy())
            np.testing.assert_array_equal(x[4], z)
            return tf.one_hot(tf.fill(np.shape(x[3]), 2), 5)

        logits = ar(fake, r, s, o, z)
        self.assertTrue((logits.argmax(-1) == 2).all())
        self.assertTrue((seen[0][:, 1:] == 0).all())
        for j in range(1, len(seen)):
            np.testing.assert_array_equal(seen[j][:, j], np.where(o[:, j] >= 0, 4, 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
