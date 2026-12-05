"""Task models consume only record triples, start state, operations and shifted prefix."""

import tensorflow as tf
from tensorflow import keras
from keras import layers as L


class Single(keras.Model):
    """T0-style query row only: the excluded self value is never a candidate."""

    def __init__(self, n, m, c):
        super().__init__()
        self.n = n
        self.m = m
        self.d = c["key_dim"]
        self.q = L.Dense(self.d, use_bias=False)
        self.k = L.Dense(self.d, use_bias=False)
        self.v = L.Dense(n, use_bias=False)

    def call(self, inputs, training=False):
        r, s, o, _ = inputs
        n, m = self.n, self.m
        x = tf.concat(
            [tf.one_hot(r[:, :, 0], n), tf.one_hot(r[:, :, 1], m), tf.one_hot(r[:, :, 2], n)], -1
        )
        query = tf.concat(
            [tf.one_hot(s, n), tf.one_hot(o[:, 0], m), tf.zeros_like(tf.one_hot(s, n))], -1
        )
        a = tf.nn.softmax(
            self.q(query[:, None, :]) @ tf.transpose(self.k(x), [0, 2, 1]) / tf.sqrt(float(self.d))
        )
        return a @ self.v(x)


class Embed(L.Layer):
    def __init__(self, n, m, d):
        super().__init__()
        self.state = L.Embedding(n, d)
        self.op = L.Embedding(m + 1, d)
        self.record = L.Dense(d)

    def call(self, inputs):
        r, s, o = inputs
        x = self.record(
            tf.concat([self.state(r[:, :, 0]), self.op(r[:, :, 1] + 1), self.state(r[:, :, 2])], -1)
        )
        return x, self.state(s)[:, None, :], self.op(o + 1)


class Multi(keras.Model):
    def __init__(self, n, m, c):
        super().__init__()
        d = c["dimension"]
        h = c["heads"]
        self.emb = Embed(n, m, d)
        self.q = L.Dense(d)
        self.att = L.MultiHeadAttention(h, d // h)
        self.out = L.Dense(n)

    def call(self, inputs, training=False):
        r, s, o, _ = inputs
        x, s, o = self.emb((r, s, o))
        q = self.q(tf.concat([s, o[:, :1]], -1))
        return self.out(self.att(q, x, training=training))


def sinusoid(length, d):
    pos = tf.cast(tf.range(length)[:, None], tf.float32)
    i = tf.range(d)[None, :]
    angle = pos * tf.pow(10000.0, -2.0 * tf.cast(i // 2, tf.float32) / float(d))
    return tf.where(i % 2 == 0, tf.sin(angle), tf.cos(angle))[None, :, :]


class Block(L.Layer):
    def __init__(self, c, decoder):
        super().__init__()
        d = c["dimension"]
        h = c["heads"]
        dr = c["dropout"]
        self.decoder = decoder
        self.selfatt = L.MultiHeadAttention(h, d // h, dropout=dr)
        if decoder:
            self.cross = L.MultiHeadAttention(h, d // h, dropout=dr)
        self.ff = keras.Sequential([L.Dense(c["ff"], activation="relu"), L.Dense(d)])
        self.norm = [L.LayerNormalization(epsilon=1e-6) for _ in range(3 if decoder else 2)]
        self.drop = L.Dropout(dr)

    def call(self, x, valid, mem=None, mem_valid=None, training=False):
        z = self.selfatt(
            x, x, attention_mask=valid[:, None, :], use_causal_mask=self.decoder, training=training
        )
        x = self.norm[0](x + self.drop(z, training=training))
        if self.decoder:
            z = self.cross(x, mem, attention_mask=mem_valid[:, None, :], training=training)
            x = self.norm[1](x + self.drop(z, training=training))
        return self.norm[-1](x + self.drop(self.ff(x), training=training))


class Transformer(keras.Model):
    def __init__(self, n, m, c, final_only=False, query_pe=True):
        super().__init__()
        self.d = c["dimension"]
        self.emb = Embed(n, m, self.d)
        self.types = L.Embedding(3, self.d)
        self.enc = [Block(c, False) for _ in range(c["enc_layers"])]
        self.drop = L.Dropout(c["dropout"])
        self.final_only = final_only
        self.query_pe = query_pe
        if not final_only:
            self.dec = [Block(c, True) for _ in range(c["dec_layers"])]
            self.dst = L.Embedding(n + 2, self.d)
        self.out = L.Dense(n)

    def call(self, inputs, training=False):
        r, s, o, prefix = inputs
        x, s, ops = self.emb((r, s, o))
        types = self.types(tf.range(3))
        scale = tf.sqrt(float(self.d))
        if self.query_pe:
            ops = ops * scale + sinusoid(tf.shape(o)[1], self.d)
        else:
            ops = ops * scale
        mem = tf.concat([x * scale + types[0], s * scale + types[1], ops + types[2]], 1)
        valid = tf.concat(
            [tf.ones_like(r[:, :, 0], tf.bool), tf.ones_like(s[:, :, 0], tf.bool), o >= 0], 1
        )
        mem = self.drop(mem, training=training)
        for layer in self.enc:
            mem = layer(mem, valid, training=training)
        if self.final_only:
            # Start token reads the SET of records and the operations; no decoder or true prefix.
            return self.out(tf.gather(mem, tf.shape(r)[1], axis=1)[:, None, :])
        x = self.drop(
            self.dst(prefix) * scale + sinusoid(tf.shape(prefix)[1], self.d), training=training
        )
        for layer in self.dec:
            x = layer(x, prefix != 0, mem, valid, training=training)
        return self.out(x)


class Baseline(keras.Model):
    def __init__(self, n, m, c, kind, width):
        super().__init__()
        d = c["dimension"]
        self.emb = Embed(n, m, d)
        self.kind = kind
        self.width = width
        self.ctx = L.Dense(d, activation="relu")
        self.dst = L.Embedding(n + 2, d)
        self.out = L.Dense(n)
        self.body = (
            L.LSTM(d, return_sequences=True)
            if kind == "lstm"
            else L.Dense(c["ff"], activation="relu")
        )

    def call(self, inputs, training=False):
        r, s, o, p = inputs
        rec, start, ops = self.emb((r, s, o))
        b = tf.shape(o)[0]
        t = tf.shape(p)[1]
        # Identical raw information. Fixed-width ordered operation slots; no lookup, no target in context.
        ops = tf.where((o >= 0)[:, :, None], ops, 0.0)
        ops = tf.pad(ops, [[0, 0], [0, self.width - tf.shape(o)[1]], [0, 0]])
        features = tf.concat(
            [
                tf.reduce_mean(tf.nn.relu(rec), 1),
                start[:, 0],
                tf.reshape(ops, [b, self.width * self.dst.output_dim]),
            ],
            -1,
        )
        ctx = tf.repeat(self.ctx(features)[:, None, :], t, axis=1)
        dst = self.dst(p)
        if self.kind == "mlp":
            # Each time step gets ONLY the preceding, right-shifted slots (including BOS).
            prefix = tf.pad(dst, [[0, 0], [0, self.width - t], [0, 0]])[:, None, :, :]
            causal = tf.range(self.width)[None, :] <= tf.range(t)[:, None]
            prefix = tf.reshape(
                prefix * tf.cast(causal[None, :, :, None], dst.dtype),
                [b, t, self.width * self.dst.output_dim],
            )
        else:
            prefix = dst
        return self.out(self.body(tf.concat([ctx, prefix], -1)))


def build(kind, n, m, c, width):
    if kind == "single":
        return Single(n, m, c)
    if kind == "multi":
        return Multi(n, m, c)
    if kind in ("transformer", "final-pe", "final-set"):
        return Transformer(n, m, c, kind != "transformer", kind != "final-set")
    return Baseline(n, m, c, kind, width)
