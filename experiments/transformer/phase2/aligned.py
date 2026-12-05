"""Controlled decoder intervention: supply the aligned operation via an EXISTING embedding.

All learned variables and encoder computations match phase 1. The new, externally
specified timestep-to-operation connection is an inductive bias, not a rule lookup.
"""

import tensorflow as tf
from models import Transformer, sinusoid


class Aligned(Transformer):
    def __init__(self, c, inject=True):
        super().__init__(5, 3, c)
        self.inject = inject

    def call(self, inputs, training=False):
        r, s, o, prefix = inputs
        x, s, ops = self.emb((r, s, o))
        types = self.types(tf.range(3))
        scale = tf.sqrt(float(self.d))
        op_content = ops * scale
        mem = tf.concat(
            [
                x * scale + types[0],
                s * scale + types[1],
                op_content + sinusoid(tf.shape(o)[1], self.d) + types[2],
            ],
            axis=1,
        )
        valid = tf.concat(
            [tf.ones_like(r[:, :, 0], tf.bool), tf.ones_like(s[:, :, 0], tf.bool), o >= 0], 1
        )
        mem = self.drop(mem, training=training)
        for layer in self.enc:
            mem = layer(mem, valid, training=training)
        x = self.dst(prefix) * scale + sinusoid(tf.shape(prefix)[1], self.d)
        if self.inject:
            x = x + op_content[:, : tf.shape(prefix)[1], :]
        x = self.drop(x, training=training)
        for layer in self.dec:
            x = layer(x, prefix != 0, mem, valid, training=training)
        return self.out(x)
