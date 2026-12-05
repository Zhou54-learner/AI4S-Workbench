"""Phase-2 Transformer, same weights and memory. Only the decoder side IDs vary."""

import tensorflow as tf
from fixtures import CFG
from models import Transformer, sinusoid


class Controlled(Transformer):
    def __init__(self, enabled):
        super().__init__(5, 3, CFG["transformer"])
        self.enabled = enabled

    def call(self, inputs, training=False):
        r, s, o, p, side = inputs
        x, s, ops = self.emb((r, s, o))
        types = self.types(tf.range(3))
        scale = tf.sqrt(float(self.d))
        mem = tf.concat(
            [
                x * scale + types[0],
                s * scale + types[1],
                ops * scale + sinusoid(tf.shape(o)[1], self.d) + types[2],
            ],
            1,
        )
        valid = tf.concat(
            [tf.ones_like(r[:, :, 0], tf.bool), tf.ones_like(s[:, :, 0], tf.bool), o >= 0], 1
        )
        mem = self.drop(mem, training=training)
        for layer in self.enc:
            mem = layer(mem, valid, training=training)
        x = self.dst(p) * scale + sinusoid(tf.shape(p)[1], self.d)
        if self.enabled:
            x = x + self.emb.op(side[:, : tf.shape(p)[1]] + 1) * scale
        x = self.drop(x, training=training)
        for layer in self.dec:
            x = layer(x, p != 0, mem, valid, training=training)
        return self.out(x)
