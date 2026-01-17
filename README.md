# 🚗 License Plate Detection System

A complete machine learning application for detecting license plates in images, built with YOLOv8, FastAPI, NestJS, and Electron.

![License Plate Detection](https://img.shields.io/badge/ML-YOLOv8-00D9FF?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-007ACC?style=flat-square&logo=typescript&logoColor=white)
![React](https://img.shields.io/badge/React-61DAFB?style=flat-square&logo=react&logoColor=black)

## 🎯 Project Overview

This project provides a complete pipeline for training and deploying a license plate detection system:

- **ML Training**: Train YOLOv8 model from scratch on custom dataset
- **ML API**: FastAPI service for real-time inference
- **Backend**: NestJS proxy for frontend-ML communication
- **Frontend**: Beautiful Electron + React desktop application
- **Learning**: Comprehensive guides and notebooks for ML beginners

## 🏗️ Architecture

```
┌─────────────────┐
│  React/Electron │
│   (Frontend)    │
└────────┬────────┘
         │ HTTP
┌────────▼────────┐
│   NestJS API    │
│   (Backend)     │
└────────┬────────┘
         │ HTTP
┌────────▼────────┐
│   FastAPI ML    │
│   (Inference)   │
└────────┬────────┘
         │
┌────────▼────────┐
│  YOLOv8 Model   │
│  (Detection)    │
└─────────────────┘
```

## ✨ Features

- 🎓 **Learn by Doing**: Perfect for ML beginners
- 🚀 **Full Stack**: Complete application from ML to UI
- 💪 **GPU Accelerated**: CUDA support for fast training
- 📊 **Real-time Detection**: Fast inference with YOLOv8
- 🎨 **Modern UI**: Beautiful React interface with drag & drop
- 📈 **Training Monitoring**: TensorBoard integration
- 📚 **Educational**: Comprehensive guides and notebooks

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Node.js 18+
- NVIDIA GPU with CUDA 11.8+ (optional but recommended)
- 16GB RAM

### 1. Setup Python Environment

```bash
# Navigate to ML service
cd ml-service

# Create virtual environment
python -m venv venv

# Activate
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install PyTorch with CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install dependencies
pip install -r requirements.txt

# Verify setup
python setup_check.py
```

### 2. Prepare Dataset

**Option A: Download from Roboflow (Recommended)**
1. Visit [Roboflow Universe](https://universe.roboflow.com/search?q=license%20plate)
2. Choose a license plate dataset (500+ images)
3. Download in "YOLOv8" format
4. Extract to `ml-service/dataset/`

**Option B: Organize your own data**
```bash
python scripts/prepare_dataset.py
```

### 3. Train Model

```bash
python train.py
```

Training will:
- Download pretrained YOLOv8 weights
- Train on your dataset
- Save best model to `runs/train/license_plate_detector/weights/best.pt`
- Generate training plots

Expected time: 2-4 hours on RTX 4060 for 100 epochs

### 4. Evaluate Model

```bash
python evaluate.py
```

### 5. Start Services

**Terminal 1 - ML Service:**
```bash
cd ml-service
python api/main.py
# Runs on http://localhost:8000
```

**Terminal 2 - Backend:**
```bash
cd backend
npm install
npm run start:dev
# Runs on http://localhost:3001
```

**Terminal 3 - Frontend:**
```bash
cd frontend
npm install
npm run dev
# Runs on http://localhost:5173
```

### 6. Use the Application

1. Open http://localhost:5173
2. Upload an image with a license plate
3. Click "Detect License Plates"
4. View results with bounding boxes!

## 📁 Project Structure

```
petAi/
├── ml-service/              # Python ML service
│   ├── api/                 # FastAPI application
│   │   ├── main.py          # API server
│   │   ├── inference.py     # Detection logic
│   │   └── utils.py         # Utility functions
│   ├── scripts/             # Helper scripts
│   │   └── prepare_dataset.py
│   ├── dataset/             # Training data
│   │   ├── data.yaml
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   ├── runs/                # Training outputs
│   ├── config.py            # Configuration
│   ├── train.py             # Training script
│   ├── evaluate.py          # Evaluation script
│   ├── setup_check.py       # Environment verification
│   ├── requirements.txt     # Python dependencies
│   ├── TRAINING_GUIDE.md    # Detailed training guide
│   └── ML_CONCEPTS.md       # ML concepts explained
│
├── backend/                 # NestJS backend
│   ├── src/
│   │   ├── ml/              # ML module
│   │   │   ├── ml.controller.ts
│   │   │   ├── ml.service.ts
│   │   │   └── dto/
│   │   ├── app.module.ts
│   │   └── main.ts
│   ├── package.json
│   └── tsconfig.json
│
├── frontend/                # React + Electron frontend
│   ├── src/
│   │   ├── components/
│   │   │   ├── ImageUploader.tsx
│   │   │   ├── ImageCanvas.tsx
│   │   │   └── DetectionResult.tsx
│   │   ├── pages/
│   │   │   └── DetectionPage.tsx
│   │   ├── services/
│   │   │   └── ml.service.ts
│   │   ├── App.tsx
│   │   └── main.tsx
│   ├── electron/
│   │   ├── main.ts
│   │   └── preload.ts
│   ├── package.json
│   └── vite.config.ts
│
├── notebooks/               # Jupyter notebooks
│   └── 01_dataset_exploration.ipynb
│
└── README.md               # This file
```

## 📚 Learning Resources

### For ML Beginners

1. **[ML_CONCEPTS.md](ml-service/ML_CONCEPTS.md)** - Understanding machine learning basics
   - What is machine learning?
   - How neural networks work
   - Object detection explained
   - YOLO architecture
   - Training process
   - Evaluation metrics

2. **[TRAINING_GUIDE.md](ml-service/TRAINING_GUIDE.md)** - Step-by-step training guide
   - Environment setup
   - Dataset preparation
   - Training process
   - Hyperparameter tuning
   - Troubleshooting
   - Advanced topics

3. **[Jupyter Notebooks](notebooks/)** - Interactive learning
   - Dataset exploration
   - Model training walkthrough
   - Evaluation analysis
   - Inference examples

## 🎓 Learning Path

For absolute beginners, follow this path:

1. ✅ **Setup Environment** (1-2 hours)
   - Install Python, CUDA, dependencies
   - Verify GPU is working
   - Run `setup_check.py`

2. 📖 **Read ML_CONCEPTS.md** (1-2 hours)
   - Understand basic concepts
   - Learn about YOLO
   - Understand training process

3. 📊 **Prepare Dataset** (2-3 hours)
   - Download from Roboflow
   - Understand YOLO format
   - Run dataset exploration notebook

4. 🏋️ **Train First Model** (3-4 hours + GPU time)
   - Read TRAINING_GUIDE.md
   - Start with YOLOv8n
   - Monitor training
   - Evaluate results

5. 🚀 **Deploy Application** (2-3 hours)
   - Start ML API
   - Setup backend
   - Run frontend
   - Test detection

6. 🔬 **Experiment & Improve** (Ongoing)
   - Try different hyperparameters
   - Collect more data
   - Try larger models
   - Optimize performance

## 🛠️ Technology Stack

### Machine Learning
- **PyTorch** - Deep learning framework
- **YOLOv8** (Ultralytics) - Object detection model
- **OpenCV** - Computer vision library
- **CUDA** - GPU acceleration

### Backend
- **FastAPI** - ML API service
- **NestJS** - Application backend
- **Python 3.10+** - ML runtime
- **Node.js 18+** - Backend runtime

### Frontend
- **React 18** - UI framework
- **TypeScript** - Type safety
- **Electron** - Desktop application
- **Vite** - Build tool
- **TanStack Query** - Data fetching
- **React Dropzone** - File upload

## 📊 Performance

**Model Performance:**
- mAP50: > 0.8 (on well-prepared dataset)
- Inference speed: ~30-50 FPS (RTX 4060)
- Model size: 6-20MB (depending on variant)

**System Requirements:**
- Training: NVIDIA GPU with 6GB+ VRAM
- Inference: Any GPU or CPU (slower)
- Recommended: RTX 3060 or better

## 🐛 Troubleshooting

### CUDA Not Available
```bash
# Check NVIDIA driver
nvidia-smi

# Reinstall PyTorch
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Out of Memory
- Reduce batch size in `config.py`
- Use smaller model (yolov8n)
- Close other applications

### Poor Detection Results
- Get more training data (1000+ images)
- Train longer (200+ epochs)
- Check annotation quality
- Try larger model (yolov8s, yolov8m)

### API Connection Errors
- Verify all services are running
- Check firewall settings
- Verify CORS configuration

See [TRAINING_GUIDE.md](ml-service/TRAINING_GUIDE.md) for detailed troubleshooting.

## 📈 Future Improvements

- [ ] OCR integration for plate text recognition
- [ ] Real-time video stream processing
- [ ] Multi-country plate support
- [ ] Model quantization for mobile deployment
- [ ] Cloud deployment guides
- [ ] Docker containerization
- [ ] Automated hyperparameter tuning
- [ ] Model ensemble for better accuracy

## 🤝 Contributing

This project is designed for learning. Feel free to:
- Experiment with different models
- Try new datasets
- Improve the UI
- Add new features
- Share your results

## 📝 License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- **Ultralytics** - YOLOv8 implementation
- **PyTorch** - Deep learning framework
- **Roboflow** - Dataset hosting and tools
- **FastAPI** - Modern Python web framework
- **React** - UI framework
- **Electron** - Desktop application framework

## 📞 Support

For issues and questions:
1. Check [TRAINING_GUIDE.md](ml-service/TRAINING_GUIDE.md) troubleshooting section
2. Review [ML_CONCEPTS.md](ml-service/ML_CONCEPTS.md) for conceptual questions
3. Explore Jupyter notebooks for examples

## 🎯 Next Steps

1. **Complete the setup** - Follow Quick Start guide
2. **Train your first model** - Use a small dataset first
3. **Experiment** - Try different configurations
4. **Learn** - Read the guides and notebooks
5. **Build** - Create your own variations
6. **Share** - Share what you learned!

---

**Happy Learning and Building! 🚀🤖**

Made with ❤️ for ML beginners learning computer vision
