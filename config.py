import os

# data (source: https://doi.org/10.5061/dryad.2v6wwpzp4)
IMAGE_EXT = ".jpg"
MASK_EXT = ".png"
RESIZE = 224  # H, W
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# training
BACKBONE = 'resnet18'
PRETRAINED = True
EPOCHS = 100
LR_WARMUP_EPOCHS = 10
LR_DECAY_EPOCHS = 1e10 # effectively disable LR decay
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 32
MAX_TRAIN_STEPS = 100
MAX_LR = 1e-4
MIN_LR = 1e-6
WEIGHT_DECAY = 1e-4
N_WORKERS = 8
ENTROPY_LOSS_WEIGHT = 10.0
DICE_LOSS_WEIGHT = 1.0

# checkpointing
CHECKPOINT_PATH = os.path.join('checkpoints', 'checkpoint_model-{}_tile-{}.pt')
LOG_PATH = os.path.join('logs', 'log_model-{}_tile-{}.csv')

# random seeds
SEED = 42