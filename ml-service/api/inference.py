"""
Inference logic for license plate detection
"""
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np
import cv2
from dataclasses import dataclass
import io

try:
    from ultralytics import YOLO
    import torch
except ImportError:
    print("Warning: ultralytics or torch not installed")
    YOLO = None
    torch = None

@dataclass
class DetectionResult:
    """Container for detection results"""
    bbox: List[float]  # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: str
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            "bbox": {
                "x1": float(self.bbox[0]),
                "y1": float(self.bbox[1]),
                "x2": float(self.bbox[2]),
                "y2": float(self.bbox[3])
            },
            "confidence": float(self.confidence),
            "class_id": int(self.class_id),
            "class_name": self.class_name
        }

class LicensePlateDetector:
    """License plate detector using YOLOv8"""
    
    def __init__(
        self,
        model_path: Path,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: int = 0
    ):
        """
        Initialize detector
        
        Args:
            model_path: Path to trained YOLO model
            conf_threshold: Confidence threshold for detections
            iou_threshold: IOU threshold for NMS
            device: Device ID (0 for GPU, 'cpu' for CPU)
        """
        if YOLO is None:
            raise ImportError("ultralytics not installed. Run: pip install ultralytics")
        
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        
        # Load model
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. "
                "Please train a model first with train.py"
            )
        
        print(f"Loading model from: {self.model_path}")
        self.model = YOLO(str(self.model_path))
        
        # Set device
        if torch is not None and torch.cuda.is_available() and device != 'cpu':
            self.model.to(f'cuda:{device}')
            print(f"Using GPU: {torch.cuda.get_device_name(device)}")
        else:
            print("Using CPU")
    
    def detect(self, image_path: Path) -> List[DetectionResult]:
        """
        Detect license plates in image file
        
        Args:
            image_path: Path to image file
            
        Returns:
            List of DetectionResult objects
        """
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Run inference
        results = self.model(
            str(image_path),
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False
        )
        
        return self._parse_results(results[0])
    
    def detect_from_bytes(self, image_bytes: bytes) -> List[DetectionResult]:
        """
        Detect license plates from image bytes
        
        Args:
            image_bytes: Image data as bytes
            
        Returns:
            List of DetectionResult objects
        """
        # Decode image
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise ValueError("Failed to decode image")
        
        # Run inference
        results = self.model(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False
        )
        
        return self._parse_results(results[0])
    
    def detect_from_array(self, image: np.ndarray) -> List[DetectionResult]:
        """
        Detect license plates from numpy array
        
        Args:
            image: Image as numpy array (BGR format)
            
        Returns:
            List of DetectionResult objects
        """
        results = self.model(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False
        )
        
        return self._parse_results(results[0])
    
    def _parse_results(self, result) -> List[DetectionResult]:
        """
        Parse YOLO results into DetectionResult objects
        
        Args:
            result: YOLO result object
            
        Returns:
            List of DetectionResult objects
        """
        detections = []
        boxes = result.boxes
        
        for box in boxes:
            # Extract box data
            xyxy = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())
            cls = int(box.cls[0].cpu().numpy())
            cls_name = result.names[cls]
            
            detection = DetectionResult(
                bbox=xyxy.tolist(),
                confidence=conf,
                class_id=cls,
                class_name=cls_name
            )
            detections.append(detection)
        
        return detections
    
    def detect_and_visualize(
        self,
        image_path: Path,
        output_path: Optional[Path] = None,
        show: bool = True
    ) -> Tuple[List[DetectionResult], np.ndarray]:
        """
        Detect and visualize results
        
        Args:
            image_path: Path to input image
            output_path: Optional path to save annotated image
            show: Whether to display the image
            
        Returns:
            Tuple of (detections, annotated_image)
        """
        # Run detection
        results = self.model(
            str(image_path),
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False
        )
        
        result = results[0]
        detections = self._parse_results(result)
        
        # Get annotated image
        annotated = result.plot()
        
        # Save if output path provided
        if output_path is not None:
            cv2.imwrite(str(output_path), annotated)
        
        # Show if requested
        if show:
            cv2.imshow('License Plate Detection', annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
        return detections, annotated
    
    def get_model_info(self) -> dict:
        """Get model information"""
        return {
            "model_path": str(self.model_path),
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
            "device": str(self.device),
            "class_names": self.model.names
        }

def main():
    """Test inference"""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from config import InferenceConfig, DATASET_DIR
    
    print("=" * 50)
    print("Testing License Plate Detection")
    print("=" * 50)
    
    # Initialize detector
    try:
        detector = LicensePlateDetector(
            model_path=InferenceConfig.MODEL_PATH,
            conf_threshold=InferenceConfig.CONF_THRESHOLD,
            device=InferenceConfig.DEVICE
        )
    except FileNotFoundError as e:
        print(f"\n✗ {e}")
        print("\nPlease train a model first:")
        print("  python train.py")
        return 1
    
    # Find test images
    test_dir = DATASET_DIR / "test" / "images"
    if not test_dir.exists():
        test_dir = DATASET_DIR / "val" / "images"
    
    if not test_dir.exists() or not list(test_dir.iterdir()):
        print(f"\n✗ No test images found in {test_dir}")
        print("Please add some test images to the dataset")
        return 1
    
    # Test on first image
    test_images = list(test_dir.glob("*.jpg")) + list(test_dir.glob("*.png"))
    test_image = test_images[0]
    
    print(f"\nTesting on: {test_image.name}")
    
    # Run detection
    detections, annotated = detector.detect_and_visualize(
        test_image,
        show=True
    )
    
    print(f"\n✓ Found {len(detections)} license plate(s)")
    for i, det in enumerate(detections):
        print(f"\nDetection {i+1}:")
        print(f"  Confidence: {det.confidence:.4f}")
        print(f"  BBox: {det.bbox}")
    
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
