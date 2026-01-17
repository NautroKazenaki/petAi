"""
Script to verify CUDA and GPU availability for ML training
"""
import sys

def check_python_version():
    """Check Python version"""
    print("=" * 50)
    print("Checking Python Version")
    print("=" * 50)
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor >= 10:
        print("✓ Python version is compatible (3.10+)")
        return True
    else:
        print("✗ Python version should be 3.10 or higher")
        return False

def check_torch():
    """Check PyTorch installation and CUDA availability"""
    print("\n" + "=" * 50)
    print("Checking PyTorch and CUDA")
    print("=" * 50)
    
    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"CUDA version: {torch.version.cuda}")
            print(f"Number of GPUs: {torch.cuda.device_count()}")
            
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                print(f"\nGPU {i}: {props.name}")
                print(f"  - Memory: {props.total_memory / 1024**3:.2f} GB")
                print(f"  - Compute Capability: {props.major}.{props.minor}")
            
            # Test GPU with simple operation
            try:
                x = torch.randn(1000, 1000).cuda()
                y = torch.randn(1000, 1000).cuda()
                z = torch.mm(x, y)
                print("\n✓ GPU test passed successfully!")
                return True
            except Exception as e:
                print(f"\n✗ GPU test failed: {e}")
                return False
        else:
            print("✗ CUDA is not available. Training will use CPU (slow).")
            print("Please install PyTorch with CUDA support:")
            print("pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
            return False
            
    except ImportError:
        print("✗ PyTorch is not installed")
        print("Install with: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
        return False

def check_ultralytics():
    """Check Ultralytics YOLO installation"""
    print("\n" + "=" * 50)
    print("Checking Ultralytics YOLOv8")
    print("=" * 50)
    
    try:
        from ultralytics import YOLO
        import ultralytics
        print(f"Ultralytics version: {ultralytics.__version__}")
        print("✓ YOLOv8 is installed")
        return True
    except ImportError:
        print("✗ Ultralytics is not installed")
        print("Install with: pip install ultralytics")
        return False

def check_opencv():
    """Check OpenCV installation"""
    print("\n" + "=" * 50)
    print("Checking OpenCV")
    print("=" * 50)
    
    try:
        import cv2
        print(f"OpenCV version: {cv2.__version__}")
        print("✓ OpenCV is installed")
        return True
    except ImportError:
        print("✗ OpenCV is not installed")
        print("Install with: pip install opencv-python")
        return False

def check_fastapi():
    """Check FastAPI installation"""
    print("\n" + "=" * 50)
    print("Checking FastAPI")
    print("=" * 50)
    
    try:
        import fastapi
        import uvicorn
        print(f"FastAPI version: {fastapi.__version__}")
        print(f"Uvicorn version: {uvicorn.__version__}")
        print("✓ FastAPI and Uvicorn are installed")
        return True
    except ImportError as e:
        print(f"✗ FastAPI or Uvicorn not installed: {e}")
        print("Install with: pip install fastapi uvicorn[standard]")
        return False

def main():
    """Run all checks"""
    print("\n" + "=" * 50)
    print("ML Environment Setup Check")
    print("=" * 50)
    
    checks = [
        check_python_version(),
        check_torch(),
        check_ultralytics(),
        check_opencv(),
        check_fastapi()
    ]
    
    print("\n" + "=" * 50)
    print("Summary")
    print("=" * 50)
    passed = sum(checks)
    total = len(checks)
    print(f"Passed: {passed}/{total} checks")
    
    if all(checks):
        print("\n✓ All checks passed! Your environment is ready for ML training.")
        return 0
    else:
        print("\n✗ Some checks failed. Please install missing dependencies.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
