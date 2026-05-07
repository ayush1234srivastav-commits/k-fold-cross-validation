import os
import torch

# Project Configuration
PROJECT_NAME = "K-Fold Cross-Validation Ensemble"
ARCHITECTURE = "U-Net with Focal Loss, MobileNet-V3 backbone"
DATASET_STRATEGY = "Pascal VOC 2012 Segmentation (21 classes including background)"
CONSTRAINTS = "Inference speed strictly < 50ms per image, target IoU > 80"

# Paths
DATA_DIR = os.path.join(os.getcwd(), 'data')
IMAGE_DIR = os.path.join(DATA_DIR, 'images')
MASK_DIR = os.path.join(DATA_DIR, 'masks')
MODEL_DIR = os.path.join(os.getcwd(), 'models')
LOG_DIR = os.path.join(os.getcwd(), 'logs')
RESULTS_DIR = os.path.join(os.getcwd(), 'results')

# Ensure directories exist
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Hyperparameters
BATCH_SIZE = 8
NUM_WORKERS = 4
LEARNING_RATE = 1e-4
NUM_EPOCHS = 50
NUM_CLASSES = 21  # VOC has 21 classes
NUM_FOLDS = 5  # Train 5 models for ensemble
IMAGE_SIZE = (256, 256)  # Resize images to this size
USE_AMP = True  # Automatic Mixed Precision
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Model Configuration
BACKBONE = 'mobilenet_v3_small'
FREEZE_BACKBONE = False  # Set to True to freeze backbone layers

# Focal Loss parameters
FOCAL_ALPHA = 0.25
FOCAL_GAMMA = 2.0

# Random Seeds
RANDOM_SEED = 42

# Logging
LOG_LEVEL = 'INFO'