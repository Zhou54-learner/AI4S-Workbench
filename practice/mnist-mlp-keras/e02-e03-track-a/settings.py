"""Track A adjustable parameters. Epoch numbers in schedules start at one."""

# Common defaults and the fixed training/observation budgets.
TRAINING_SEED = 42
LEARNING_RATE = 0.001
EPOCHS = 10
BATCH_SIZE = 128
BASELINE = (128, 64)
OPTIMIZER, HIDDEN_ACTIVATION, OUTPUT_ACTIVATION = "Adam", "relu", "softmax"
TARGET_STEPS, VALIDATE_EVERY_STEPS = 4220, 422
VALIDATION_BATCH_SIZE = 512
PROBE_SIZE, PROBE_SEED = 256, 20261207

# E02: each scaling rate corresponds to the batch size at the same position.
BATCH_SIZES = (16, 32, 64, 128, 256, 512, 1024)
SCALED_RATES = (0.000125, 0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008)
LR_PHASES = ((1, LEARNING_RATE), (4, 0.0005), (7, 0.00025))
BATCH_PHASES = ((1, BATCH_SIZE), (4, 256), (7, 512))

# E03: hidden layers only; each tuple is ordered from input to output.
WIDTHS = (32, 64, 128, 256, 512)
DEPTH_WIDTH, DEPTHS = 128, (1, 2, 3, 4, 6, 8)
FIXED_TOTAL = ((192,), (96, 96), (64,) * 3, (48,) * 4, (32,) * 6, (24,) * 8)
