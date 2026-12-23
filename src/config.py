"""Settings shared by all scripts."""
SIZE = 128
SEED = 42
N_FOLDS = 5
EPOCHS = 20
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
LAMBDA_BOUNDARY = 0.5
LAMBDA_HAUSDORFF = 0.01
NAMES = {"dice": "Dice (baseline)", "dice_boundary": "Dice + Boundary",
         "dice_hausdorff": "Dice + Hausdorff"}
