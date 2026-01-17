"""
Evaluation script for trained license plate detection model
"""
import sys
from pathlib import Path
import torch
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
from typing import List, Tuple

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from config import InferenceConfig, DATASET_DIR, RUNS_DIR

def evaluate_on_test_set(model_path: Path, data_yaml: Path):
    """
    Evaluate model on test dataset
    """
    print("=" * 50)
    print("Evaluating Model on Test Set")
    print("=" * 50)
    
    if not model_path.exists():
        print(f"✗ Model not found at: {model_path}")
        return None
    
    print(f"Loading model: {model_path}")
    model = YOLO(str(model_path))
    
    # Run validation
    print("\nRunning evaluation...")
    metrics = model.val(
        data=str(data_yaml),
        split='test',
        imgsz=InferenceConfig.IMAGE_SIZE,
        conf=InferenceConfig.CONF_THRESHOLD,
        iou=InferenceConfig.IOU_THRESHOLD,
        plots=True,
        save_json=True
    )
    
    # Print metrics
    print("\n" + "=" * 50)
    print("Evaluation Results")
    print("=" * 50)
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    
    return metrics

def visualize_predictions(
    model_path: Path,
    image_dir: Path,
    output_dir: Path,
    num_samples: int = 10
):
    """
    Visualize model predictions on sample images
    """
    print("\n" + "=" * 50)
    print("Visualizing Predictions")
    print("=" * 50)
    
    if not model_path.exists():
        print(f"✗ Model not found at: {model_path}")
        return
    
    model = YOLO(str(model_path))
    
    # Get sample images
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    images = [f for f in image_dir.iterdir() 
              if f.suffix.lower() in image_extensions]
    
    if not images:
        print(f"✗ No images found in {image_dir}")
        return
    
    images = images[:num_samples]
    print(f"Processing {len(images)} images...")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each image
    for i, img_path in enumerate(images):
        print(f"  {i+1}/{len(images)}: {img_path.name}")
        
        # Run inference
        results = model(str(img_path), conf=InferenceConfig.CONF_THRESHOLD)
        
        # Get annotated image
        result = results[0]
        annotated = result.plot()
        
        # Save
        output_path = output_dir / f"pred_{img_path.name}"
        cv2.imwrite(str(output_path), annotated)
    
    print(f"\n✓ Saved predictions to: {output_dir}")

def test_single_image(model_path: Path, image_path: Path):
    """
    Test model on a single image and display results
    """
    print("\n" + "=" * 50)
    print("Single Image Inference Test")
    print("=" * 50)
    
    if not model_path.exists():
        print(f"✗ Model not found at: {model_path}")
        return
    
    if not image_path.exists():
        print(f"✗ Image not found at: {image_path}")
        return
    
    print(f"Model: {model_path}")
    print(f"Image: {image_path}")
    
    # Load model
    model = YOLO(str(model_path))
    
    # Run inference
    print("\nRunning inference...")
    results = model(str(image_path), conf=InferenceConfig.CONF_THRESHOLD)
    
    # Extract results
    result = results[0]
    boxes = result.boxes
    
    print("\n" + "=" * 50)
    print("Detection Results")
    print("=" * 50)
    print(f"Number of detections: {len(boxes)}")
    
    if len(boxes) > 0:
        for i, box in enumerate(boxes):
            conf = box.conf[0].item()
            cls = int(box.cls[0].item())
            xyxy = box.xyxy[0].cpu().numpy()
            
            print(f"\nDetection {i+1}:")
            print(f"  Class: {result.names[cls]}")
            print(f"  Confidence: {conf:.4f}")
            print(f"  Box: [{xyxy[0]:.1f}, {xyxy[1]:.1f}, {xyxy[2]:.1f}, {xyxy[3]:.1f}]")
    
    # Display result
    annotated = result.plot()
    cv2.imshow('Detection Result', annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def analyze_training_results(run_dir: Path):
    """
    Analyze and display training results
    """
    print("\n" + "=" * 50)
    print("Training Results Analysis")
    print("=" * 50)
    
    if not run_dir.exists():
        print(f"✗ Run directory not found: {run_dir}")
        return
    
    # Check for results CSV
    results_csv = run_dir / "results.csv"
    if results_csv.exists():
        import pandas as pd
        df = pd.read_csv(results_csv)
        df.columns = df.columns.str.strip()
        
        print("\nTraining Summary:")
        print(f"  Total epochs: {len(df)}")
        print(f"  Best mAP50: {df['metrics/mAP50(B)'].max():.4f}")
        print(f"  Best mAP50-95: {df['metrics/mAP50-95(B)'].max():.4f}")
        print(f"  Final train loss: {df['train/box_loss'].iloc[-1]:.4f}")
        print(f"  Final val loss: {df['val/box_loss'].iloc[-1]:.4f}")
    
    # List generated plots
    print("\nGenerated visualizations:")
    plots = list(run_dir.glob("*.png"))
    for plot in plots:
        print(f"  - {plot.name}")
    
    if plots:
        print(f"\n✓ View plots in: {run_dir}")

def main():
    """Main evaluation function"""
    print("=" * 50)
    print("Model Evaluation")
    print("=" * 50)
    
    # Default paths
    model_path = InferenceConfig.MODEL_PATH
    run_dir = model_path.parent.parent
    data_yaml = DATASET_DIR / "data.yaml"
    test_images_dir = DATASET_DIR / "test" / "images"
    
    # Check if model exists
    if not model_path.exists():
        print(f"\n✗ Trained model not found at: {model_path}")
        print("\nPlease train a model first:")
        print("  python train.py")
        return 1
    
    # Evaluate on test set
    if test_images_dir.exists() and list(test_images_dir.iterdir()):
        evaluate_on_test_set(model_path, data_yaml)
        
        # Visualize predictions
        output_dir = run_dir / "test_predictions"
        visualize_predictions(model_path, test_images_dir, output_dir)
    else:
        print("\n⚠ No test images found, skipping test set evaluation")
    
    # Analyze training results
    analyze_training_results(run_dir)
    
    print("\n" + "=" * 50)
    print("Evaluation Complete")
    print("=" * 50)
    print("\nNext steps:")
    print("1. Review the visualizations and metrics")
    print("2. If results are good, deploy with: python api/main.py")
    print("3. If results need improvement, adjust hyperparameters and retrain")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
