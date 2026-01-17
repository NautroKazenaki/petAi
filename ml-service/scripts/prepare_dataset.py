"""
Script to prepare and validate license plate dataset for YOLO training
"""
import os
import shutil
from pathlib import Path
import random
from typing import Tuple, List
import yaml

def create_directory_structure(base_dir: Path):
    """Create dataset directory structure"""
    dirs = [
        base_dir / "train" / "images",
        base_dir / "train" / "labels",
        base_dir / "val" / "images",
        base_dir / "val" / "labels",
        base_dir / "test" / "images",
        base_dir / "test" / "labels",
    ]
    
    for dir_path in dirs:
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"Created: {dir_path}")

def create_data_yaml(dataset_dir: Path, num_classes: int = 1):
    """Create data.yaml configuration file for YOLO"""
    data_config = {
        'path': str(dataset_dir.absolute()),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'nc': num_classes,
        'names': ['license_plate']
    }
    
    yaml_path = dataset_dir / "data.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(data_config, f, default_flow_style=False)
    
    print(f"\nCreated data.yaml at: {yaml_path}")
    print("Configuration:")
    print(yaml.dump(data_config, default_flow_style=False))
    
    return yaml_path

def validate_yolo_annotation(label_path: Path, image_width: int, image_height: int) -> bool:
    """
    Validate YOLO format annotation
    Format: <class_id> <x_center> <y_center> <width> <height>
    All coordinates are normalized (0-1)
    """
    try:
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                print(f"Invalid annotation format in {label_path}: {line}")
                return False
            
            class_id, x_center, y_center, width, height = map(float, parts)
            
            # Check if values are normalized
            if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 
                    0 <= width <= 1 and 0 <= height <= 1):
                print(f"Invalid coordinates in {label_path}: {line}")
                return False
        
        return True
    except Exception as e:
        print(f"Error validating {label_path}: {e}")
        return False

def split_dataset(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42
):
    """
    Split dataset into train/val/test sets
    """
    # Validate ratios
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.001, "Ratios must sum to 1.0"
    
    # Get all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    images = [f for f in images_dir.iterdir() 
              if f.suffix.lower() in image_extensions]
    
    print(f"\nFound {len(images)} images")
    
    # Shuffle with seed for reproducibility
    random.seed(seed)
    random.shuffle(images)
    
    # Calculate split indices
    total = len(images)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    
    splits = {
        'train': images[:train_end],
        'val': images[train_end:val_end],
        'test': images[val_end:]
    }
    
    # Copy files to appropriate directories
    for split_name, split_images in splits.items():
        print(f"\nProcessing {split_name} set ({len(split_images)} images)...")
        
        for img_path in split_images:
            # Copy image
            dst_img = output_dir / split_name / "images" / img_path.name
            shutil.copy2(img_path, dst_img)
            
            # Copy label if exists
            label_name = img_path.stem + '.txt'
            label_path = labels_dir / label_name
            
            if label_path.exists():
                dst_label = output_dir / split_name / "labels" / label_name
                shutil.copy2(label_path, dst_label)
            else:
                print(f"Warning: No label found for {img_path.name}")
    
    # Print statistics
    print("\n" + "=" * 50)
    print("Dataset Split Summary")
    print("=" * 50)
    for split_name in ['train', 'val', 'test']:
        img_count = len(list((output_dir / split_name / "images").iterdir()))
        lbl_count = len(list((output_dir / split_name / "labels").iterdir()))
        print(f"{split_name.capitalize():5s}: {img_count} images, {lbl_count} labels")

def create_sample_dataset(dataset_dir: Path):
    """
    Create a sample dataset structure with instructions
    This is for demonstration purposes
    """
    print("\n" + "=" * 50)
    print("Sample Dataset Structure Created")
    print("=" * 50)
    print("\nTo use your own dataset:")
    print("1. Place all images in a source folder")
    print("2. Place corresponding .txt label files with same names")
    print("3. Each label file should contain YOLO format annotations:")
    print("   <class_id> <x_center> <y_center> <width> <height>")
    print("   (all coordinates normalized 0-1)")
    print("4. Run this script with your source folders")
    print("\nRecommended dataset sources:")
    print("- Roboflow: https://universe.roboflow.com/search?q=license%20plate")
    print("- Kaggle: https://www.kaggle.com/datasets/andrewmvd/car-plate-detection")
    
    # Create README
    readme_path = dataset_dir / "README.md"
    with open(readme_path, 'w') as f:
        f.write("""# License Plate Dataset

## Directory Structure
```
dataset/
├── data.yaml          # YOLO configuration file
├── train/
│   ├── images/        # Training images
│   └── labels/        # Training labels (YOLO format)
├── val/
│   ├── images/        # Validation images
│   └── labels/        # Validation labels
└── test/
    ├── images/        # Test images
    └── labels/        # Test labels
```

## YOLO Label Format
Each .txt file contains one bounding box per line:
```
<class_id> <x_center> <y_center> <width> <height>
```

Where:
- `class_id`: 0 for license_plate
- `x_center`, `y_center`: center coordinates (normalized 0-1)
- `width`, `height`: box dimensions (normalized 0-1)

Example:
```
0 0.512 0.634 0.123 0.089
```

## Getting Started

1. Download a dataset from:
   - Roboflow Universe (recommended for beginners)
   - Kaggle
   - Or create your own using LabelImg

2. Use `prepare_dataset.py` to organize your data

3. Verify data.yaml points to correct paths

4. Start training with `train.py`
""")
    print(f"\nCreated README at: {readme_path}")

def main():
    """Main function"""
    from config import DATASET_DIR
    
    print("=" * 50)
    print("License Plate Dataset Preparation")
    print("=" * 50)
    
    # Create directory structure
    create_directory_structure(DATASET_DIR)
    
    # Create data.yaml
    create_data_yaml(DATASET_DIR, num_classes=1)
    
    # Create sample documentation
    create_sample_dataset(DATASET_DIR)
    
    print("\n" + "=" * 50)
    print("Setup Complete!")
    print("=" * 50)
    print("\nNext steps:")
    print("1. Download a license plate dataset from Roboflow or Kaggle")
    print("2. Extract and place images/labels in source folders")
    print("3. Run this script with split_dataset() to organize the data")
    print("4. Proceed to training with train.py")

if __name__ == "__main__":
    # Add parent directory to path to import config
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    
    from config import DATASET_DIR
    main()
