# License Plate Detection Training Guide

Complete guide for training your own YOLOv8 license plate detection model.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Environment Setup](#environment-setup)
3. [Dataset Preparation](#dataset-preparation)
4. [Training Process](#training-process)
5. [Evaluation](#evaluation)
6. [Deployment](#deployment)
7. [Troubleshooting](#troubleshooting)

## Prerequisites

### Hardware Requirements

- **GPU**: NVIDIA GPU with 6GB+ VRAM (RTX 4060 is perfect!)
- **RAM**: 16GB recommended
- **Storage**: 5GB+ free space for dataset and models
- **CUDA**: Version 11.8 or higher

### Software Requirements

- Python 3.10+
- CUDA Toolkit 11.8+
- cuDNN (installed with PyTorch)

## Environment Setup

### 1. Install Python Dependencies

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install PyTorch with CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install -r requirements.txt
```

### 2. Verify CUDA Installation

```bash
python setup_check.py
```

Expected output:
```
✓ Python version is compatible (3.10+)
✓ CUDA available
✓ GPU test passed successfully!
✓ YOLOv8 is installed
✓ OpenCV is installed
✓ FastAPI and Uvicorn are installed
```

## Dataset Preparation

### Option 1: Download Pre-made Dataset (Recommended for Beginners)

1. **Roboflow Universe** (Easiest)
   - Visit: https://universe.roboflow.com/search?q=license%20plate
   - Choose a dataset with 500+ images
   - Download in "YOLO v8" format
   - Extract to `ml-service/dataset/`

2. **Kaggle**
   - Dataset: "Car License Plate Detection"
   - Download and convert to YOLO format

### Option 2: Create Your Own Dataset

1. **Collect Images**
   - Take photos of cars with visible license plates
   - Aim for 500+ images minimum
   - Include variety: different angles, lighting, weather

2. **Label Images**
   - Use LabelImg or Roboflow Annotate
   - Draw bounding boxes around license plates
   - Export in YOLO format

3. **Organize Dataset**

```bash
python scripts/prepare_dataset.py
```

Expected structure:
```
dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

### YOLO Annotation Format

Each `.txt` label file contains:
```
<class_id> <x_center> <y_center> <width> <height>
```

Example:
```
0 0.512 0.634 0.123 0.089
```

Where:
- `class_id`: 0 for license_plate
- All coordinates are normalized (0-1)
- `x_center, y_center`: center of bounding box
- `width, height`: dimensions of bounding box

## Training Process

### 1. Configure Training Parameters

Edit `config.py`:

```python
class TrainingConfig:
    MODEL_SIZE = "yolov8n"  # n, s, m, l, x (n = fastest)
    EPOCHS = 100
    BATCH_SIZE = 16  # Reduce if GPU memory issues
    IMAGE_SIZE = 640
    DEVICE = 0  # GPU ID
```

### 2. Start Training

```bash
python train.py
```

This will:
- Download pretrained YOLOv8 weights (first time only)
- Start training on your dataset
- Save checkpoints every 10 epochs
- Generate training plots
- Save best model based on mAP

### 3. Monitor Training

**Console Output:**
```
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
  1/100     2.1G      1.234      0.456      0.789        128        640
```

**Metrics to Watch:**
- `mAP50`: Mean Average Precision at 50% IoU (higher is better)
- `mAP50-95`: mAP averaged over 50-95% IoU (harder metric)
- `box_loss`: Bounding box localization loss (lower is better)
- `cls_loss`: Classification loss (lower is better)

**TensorBoard:**
```bash
tensorboard --logdir runs/train
```

### 4. Training Tips

**If GPU runs out of memory:**
- Reduce `BATCH_SIZE` (try 8 or 4)
- Use smaller model (`yolov8n`)
- Reduce `IMAGE_SIZE` (try 416)

**If model isn't improving:**
- Train longer (more epochs)
- Get more data (500+ images minimum)
- Check data quality (correct annotations)
- Try data augmentation (enabled by default)

**Typical Training Times (RTX 4060):**
- YOLOv8n, 500 images, 100 epochs: ~2 hours
- YOLOv8s, 1000 images, 100 epochs: ~4 hours

## Evaluation

### 1. Evaluate on Test Set

```bash
python evaluate.py
```

This will:
- Run model on test images
- Calculate metrics (mAP, precision, recall)
- Generate visualizations
- Save predictions

### 2. Understand Metrics

**mAP50** (Mean Average Precision at 50% IoU)
- Good: > 0.8
- Acceptable: 0.5 - 0.8
- Poor: < 0.5

**Precision**: How many detections are correct
- Formula: TP / (TP + FP)
- Good: > 0.9

**Recall**: How many objects were found
- Formula: TP / (TP + FN)
- Good: > 0.9

### 3. Test on New Images

```python
from api.inference import LicensePlateDetector

detector = LicensePlateDetector(
    model_path='runs/train/license_plate_detector/weights/best.pt'
)

# Detect on image
detections = detector.detect('test_image.jpg')

# Visualize
detector.detect_and_visualize('test_image.jpg', show=True)
```

## Deployment

### 1. Start ML Service

```bash
cd ml-service
python api/main.py
```

Service runs on: http://localhost:8000

### 2. Test API

```bash
curl -X POST "http://localhost:8000/detect" \
  -F "file=@test_image.jpg"
```

### 3. Start Backend

```bash
cd backend
npm install
npm run start:dev
```

Backend runs on: http://localhost:3001

### 4. Start Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend runs on: http://localhost:5173

## Troubleshooting

### CUDA Not Available

**Problem:** PyTorch can't find CUDA

**Solution:**
1. Check NVIDIA driver: `nvidia-smi`
2. Reinstall PyTorch with CUDA:
   ```bash
   pip uninstall torch torchvision torchaudio
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

### Out of Memory Error

**Problem:** `RuntimeError: CUDA out of memory`

**Solution:**
1. Reduce batch size in `config.py`
2. Use smaller model (yolov8n)
3. Close other applications
4. Restart training

### Poor Detection Results

**Problem:** Model doesn't detect license plates well

**Solutions:**
1. **More Data**: Aim for 1000+ images
2. **Better Quality**: Check annotations are correct
3. **More Training**: Increase epochs to 200
4. **Larger Model**: Try yolov8s or yolov8m
5. **Balanced Dataset**: Similar number of images per lighting/angle

### Training Freezes

**Problem:** Training stops responding

**Solution:**
1. Check GPU usage: `nvidia-smi`
2. Reduce batch size
3. Check disk space
4. Restart system

### API Connection Error

**Problem:** Frontend can't connect to backend

**Solution:**
1. Check ML service is running (port 8000)
2. Check backend is running (port 3001)
3. Check CORS settings in `api/main.py`
4. Verify firewall settings

## Advanced Topics

### Fine-tuning Hyperparameters

```python
# config.py
class TrainingConfig:
    LR0 = 0.01  # Initial learning rate
    LRF = 0.01  # Final learning rate
    MOMENTUM = 0.937
    WEIGHT_DECAY = 0.0005
```

### Data Augmentation

YOLOv8 includes built-in augmentation:
- Mosaic
- Mixup
- Random perspective
- Color jitter
- Horizontal flip

Configure in training:
```python
model.train(
    data='dataset/data.yaml',
    augment=True,
    mosaic=1.0,
    mixup=0.1,
)
```

### Export to ONNX

For faster inference:
```python
from ultralytics import YOLO

model = YOLO('runs/train/best.pt')
model.export(format='onnx', simplify=True)
```

### Multi-GPU Training

```python
# config.py
class TrainingConfig:
    DEVICE = '0,1'  # Use GPUs 0 and 1
    DDP = True  # Distributed Data Parallel
```

## Resources

- **YOLOv8 Docs**: https://docs.ultralytics.com/
- **PyTorch Docs**: https://pytorch.org/docs/
- **Roboflow Universe**: https://universe.roboflow.com/
- **Computer Vision Datasets**: https://www.kaggle.com/datasets

## Next Steps

1. ✅ Setup environment
2. ✅ Prepare dataset
3. ✅ Train model
4. ✅ Evaluate results
5. ✅ Deploy application
6. 🎯 Improve model with more data
7. 🎯 Experiment with different hyperparameters
8. 🎯 Try advanced techniques (ensemble, TTA)

Happy training! 🚀
