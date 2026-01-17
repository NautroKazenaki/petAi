"""
Configuration file for ML training and inference
"""
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATASET_DIR = PROJECT_ROOT / "dataset"
RUNS_DIR = PROJECT_ROOT / "runs"
MODELS_DIR = PROJECT_ROOT / "models"
NOTEBOOKS_DIR = PROJECT_ROOT.parent / "notebooks"

# Dataset configuration
DATA_YAML = DATASET_DIR / "data.yaml"
TRAIN_IMAGES = DATASET_DIR / "train" / "images"
TRAIN_LABELS = DATASET_DIR / "train" / "labels"
VAL_IMAGES = DATASET_DIR / "val" / "images"
VAL_LABELS = DATASET_DIR / "val" / "labels"
TEST_IMAGES = DATASET_DIR / "test" / "images"
TEST_LABELS = DATASET_DIR / "test" / "labels"

# Training hyperparameters
class TrainingConfig:
    # Model selection: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x
    MODEL_SIZE = "yolov8n"  # nano - fastest for initial experiments
    
    # Training parameters
    EPOCHS = 100
    BATCH_SIZE = 16
    IMAGE_SIZE = 640
    DEVICE = 0  # 0 for first GPU, 'cpu' for CPU
    
    # Learning rate
    LR0 = 0.01  # initial learning rate
    LRF = 0.01  # final learning rate
    
    # Data augmentation (built into YOLO)
    AUGMENT = True
    
    # Early stopping
    PATIENCE = 20  # epochs to wait for improvement
    
    # Save configuration
    SAVE_PERIOD = 10  # save checkpoint every N epochs
    
    # Validation
    VAL_SPLIT = 0.2  # 20% for validation
    
    # Multi-GPU training
    DDP = False  # Distributed Data Parallel
    
    # Project name
    PROJECT = str(RUNS_DIR / "train")
    NAME = "license_plate_detector"

# Inference configuration
class InferenceConfig:
    # Model path (will be set after training)
    MODEL_PATH = RUNS_DIR / "train" / "license_plate_detector" / "weights" / "best.pt"
    
    # Inference parameters
    CONF_THRESHOLD = 0.25  # confidence threshold
    IOU_THRESHOLD = 0.45  # NMS IoU threshold
    MAX_DETECTIONS = 100  # maximum detections per image
    
    # Image processing
    IMAGE_SIZE = 640
    
    # Device
    DEVICE = 0  # 0 for GPU, 'cpu' for CPU

# API configuration
class APIConfig:
    HOST = "0.0.0.0"
    PORT = 8000
    RELOAD = True  # auto-reload on code changes
    WORKERS = 1  # number of worker processes
    
    # File upload limits
    MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
    ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    
    # CORS settings
    CORS_ORIGINS = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
    ]

# Dataset sources (for reference)
DATASET_SOURCES = {
    "roboflow": "https://universe.roboflow.com/search?q=license%20plate",
    "kaggle": "https://www.kaggle.com/datasets/andrewmvd/car-plate-detection",
    "kaggle_alt": "https://www.kaggle.com/datasets/elysian01/car-license-plate-detection",
}

# Class names
CLASS_NAMES = ["license_plate"]
NUM_CLASSES = len(CLASS_NAMES)
