"""Fixed December matrix and shared entry points from the original Track A implementation."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LEGACY = ROOT / 'practice/mnist-mlp-keras/e02-e03-track-a'
REVIEW = LEGACY.parent / 'e02-e03-review/results'
sys.path.insert(0, str(LEGACY))

import records  # Sets the original cache and TensorFlow backend before importing Keras.
from settings import BATCH_SIZE, EPOCHS, LEARNING_RATE, PROBE_SEED, PROBE_SIZE, TRAINING_SEED, VALIDATION_BATCH_SIZE

ACTIVATIONS = ('linear', 'sigmoid', 'tanh', 'relu', 'leaky_relu', 'gelu')
DEPTHS = (1, 2, 3, 4, 6, 8)
WIDTHS = (138, 119, 108, 100, 88, 80)
BASE = 109386
PROBE_FILE_SHA = 'f56d72f05aea1dd51f9122bd06e3ecf60f7e1cd45a97135cfa0ef03d25f0573e'


def matrix():
    cases = []
    for depth, width, count in zip(DEPTHS, WIDTHS, (109720, 108895, 109414, 109810, 109130, 108970), strict=True):
        cases.append(dict(group='E03-04', label=f'D{depth}', hidden=[width]*depth, activation='relu', parameters=count))
    cases.append(dict(group='E03-04', label='baseline', hidden=[128, 64], activation='relu', parameters=BASE))
    for depth, count in ((2, 118282), (4, 151306), (8, 217354)):
        for activation in ACTIVATIONS:
            cases.append(dict(group='E04-01', label=f'D{depth}-{activation}', hidden=[128]*depth,
                              activation=activation, parameters=count))
    return cases


def param_count(hidden):
    dims = [784, *hidden, 10]
    return sum((a+1)*b for a, b in zip(dims, dims[1:]))


def identity(case):
    return case['group'] + '/' + case['label']


def settings():
    return dict(seed=TRAINING_SEED, split_seed=42, epochs=EPOCHS, batch_size=BATCH_SIZE,
                learning_rate=LEARNING_RATE, validation_batch_size=VALIDATION_BATCH_SIZE,
                probe_seed=PROBE_SEED, probe_size=PROBE_SIZE, shuffle='NumPy default_rng(seed), one permutation per epoch',
                kernel='GlorotUniform', bias='zeros', optimizer='Adam', output='softmax', loss='sparse_categorical_crossentropy',
                leaky_relu_negative_slope=0.01, gelu_approximate=False, jit_compile=False)
