"""
Main training script for YOLOv8 license plate detection
"""
import sys
from pathlib import Path
import torch
from ultralytics import YOLO
import yaml

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from config import TrainingConfig, DATA_YAML, RUNS_DIR

def check_dataset(data_yaml_path: Path) -> bool:
    """Verify dataset configuration and files exist"""
    print("=" * 50)
    print("Checking Dataset")
    print("=" * 50)
    
    if not data_yaml_path.exists():
        print(f"✗ data.yaml not found at: {data_yaml_path}")
        print("Run prepare_dataset.py first!")
        return False
    
    # Load and verify data.yaml
    with open(data_yaml_path, 'r') as f:
        data_config = yaml.safe_load(f)
    
    print(f"✓ Found data.yaml")
    print(f"  Classes: {data_config.get('nc', 0)}")
    print(f"  Names: {data_config.get('names', [])}")
    
    # Check if train/val directories have images
    dataset_path = Path(data_config['path'])
    train_images = dataset_path / data_config['train']
    val_images = dataset_path / data_config['val']
    
    train_count = len(list(train_images.glob('*.jpg'))) + len(list(train_images.glob('*.png')))
    val_count = len(list(val_images.glob('*.jpg'))) + len(list(val_images.glob('*.png')))
    
    print(f"\nDataset Statistics:")
    print(f"  Training images: {train_count}")
    print(f"  Validation images: {val_count}")
    
    if train_count == 0:
        print("\n✗ No training images found!")
        print("Please add images to the dataset/train/images/ folder")
        return False
    
    if val_count == 0:
        print("\n⚠ Warning: No validation images found!")
        print("Consider adding images to dataset/val/images/ for better training")
    
    return True

def setup_training_environment():
    """Setup and verify training environment"""
    print("\n" + "=" * 50)
    print("Setup Training Environment")
    print("=" * 50)
    
    # Check CUDA
    if torch.cuda.is_available():
        print(f"✓ CUDA available")
        print(f"  Device: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    else:
        print("⚠ CUDA not available, training will use CPU (slow)")
    
    # Create runs directory
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"✓ Runs directory: {RUNS_DIR}")

def train_model(
    model_size: str = TrainingConfig.MODEL_SIZE,
    epochs: int = TrainingConfig.EPOCHS,
    batch_size: int = TrainingConfig.BATCH_SIZE,
    image_size: int = TrainingConfig.IMAGE_SIZE,
    device: int = TrainingConfig.DEVICE,
    data_yaml: Path = DATA_YAML,
    project: str = TrainingConfig.PROJECT,
    name: str = TrainingConfig.NAME,
    resume: bool = False
):
    """
    Train YOLOv8 model for license plate detection
    
    Args:
        model_size: Model size (yolov8n, yolov8s, yolov8m, yolov8l, yolov8x)
        epochs: Number of training epochs
        batch_size: Batch size (adjust based on GPU memory)
        image_size: Input image size
        device: GPU device ID or 'cpu'
        data_yaml: Path to data.yaml file
        project: Project directory for saving runs
        name: Run name
        resume: Resume from last checkpoint
    """
    print("\n" + "=" * 50)
    print("Starting Training")
    print("=" * 50)
    
    # Load model
    model_name = f"{model_size}.pt"
    print(f"\nLoading model: {model_name}")
    print("(This will download pretrained weights on first run)")
    
    model = YOLO(model_name)
    
    print("\nModel Architecture:")
    print(f"  Backbone: CSPDarknet")
    print(f"  Neck: PANet")
    print(f"  Head: YOLO Detection Head")
    print(f"  Parameters: ~{sum(p.numel() for p in model.model.parameters()) / 1e6:.1f}M")
    
    # Training parameters
    print("\n" + "=" * 50)
    print("Training Configuration")
    print("=" * 50)
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Image size: {image_size}")
    print(f"  Device: {device}")
    print(f"  Data: {data_yaml}")
    print(f"  Project: {project}")
    print(f"  Name: {name}")
    
    # Start training
    print("\n" + "=" * 50)
    print("Training Started")
    print("=" * 50)
    print("\nThis may take several hours depending on:")
    print("  - Dataset size")
    print("  - GPU performance")
    print("  - Number of epochs")
    print("\nYou can monitor progress:")
    print("  - Console output (mAP, loss, etc.)")
    print("  - TensorBoard: tensorboard --logdir runs/train")
    print("  - Training plots in runs/train/<name>/")
    print("\n" + "-" * 50 + "\n")
    
    try:
        results = model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=image_size,
            batch=batch_size,
            device=device,
            project=project,
            name=name,
            patience=TrainingConfig.PATIENCE,
            save=True,
            save_period=TrainingConfig.SAVE_PERIOD,
            plots=True,
            lr0=TrainingConfig.LR0,
            lrf=TrainingConfig.LRF,
            resume=resume,
            verbose=True
        )
        
        print("\n" + "=" * 50)
        print("Training Complete!")
        print("=" * 50)
        
        # Print results
        best_model_path = Path(project) / name / "weights" / "best.pt"
        last_model_path = Path(project) / name / "weights" / "last.pt"
        
        print(f"\nSaved models:")
        print(f"  Best: {best_model_path}")
        print(f"  Last: {last_model_path}")
        
        print(f"\nTraining metrics:")
        print(f"  Best mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
        print(f"  Best mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")
        
        print(f"\nVisualization:")
        print(f"  Results: {Path(project) / name}")
        print(f"  TensorBoard: tensorboard --logdir {project}")
        
        return results
        
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        print("Progress has been saved. Resume with resume=True")
        return None
    except Exception as e:
        print(f"\n\n✗ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    """Main function"""
    print("=" * 50)
    print("YOLOv8 License Plate Detection Training")
    print("=" * 50)
    
    # Setup environment
    setup_training_environment()
    
    # Check dataset
    if not check_dataset(DATA_YAML):
        print("\n✗ Dataset check failed. Please prepare your dataset first.")
        print("Run: python scripts/prepare_dataset.py")
        return 1
    
    # Confirm training
    print("\n" + "=" * 50)
    print("Ready to Train")
    print("=" * 50)
    print("\nThis will start training. Press Ctrl+C to stop at any time.")
    print("Progress will be saved automatically.\n")
    
    try:
        input("Press Enter to start training (or Ctrl+C to cancel)...")
    except KeyboardInterrupt:
        print("\nTraining cancelled.")
        return 0
    
    # Train model
    results = train_model()
    
    if results is not None:
        print("\n✓ Training completed successfully!")
        print("\nNext steps:")
        print("1. Evaluate the model: python evaluate.py")
        print("2. Test inference: python api/inference.py")
        print("3. Start API service: python api/main.py")
        return 0
    else:
        return 1

if __name__ == "__main__":
    sys.exit(main())
