"""
Utility functions for API service
"""
from pathlib import Path
from typing import List, Tuple
import numpy as np
import cv2
from PIL import Image
import io

def validate_image(file_bytes: bytes, max_size_mb: int = 10) -> bool:
    """
    Validate image file
    
    Args:
        file_bytes: Image file bytes
        max_size_mb: Maximum file size in MB
        
    Returns:
        True if valid, False otherwise
    """
    # Check size
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > max_size_mb:
        return False
    
    # Try to decode
    try:
        nparr = np.frombuffer(file_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return img is not None
    except Exception:
        return False

def resize_image(image: np.ndarray, max_size: int = 1280) -> np.ndarray:
    """
    Resize image while maintaining aspect ratio
    
    Args:
        image: Input image
        max_size: Maximum dimension
        
    Returns:
        Resized image
    """
    h, w = image.shape[:2]
    
    if max(h, w) <= max_size:
        return image
    
    if h > w:
        new_h = max_size
        new_w = int(w * (max_size / h))
    else:
        new_w = max_size
        new_h = int(h * (max_size / w))
    
    return cv2.resize(image, (new_w, new_h))

def crop_detection(
    image: np.ndarray,
    bbox: List[float],
    padding: int = 10
) -> np.ndarray:
    """
    Crop detection from image with padding
    
    Args:
        image: Input image
        bbox: Bounding box [x1, y1, x2, y2]
        padding: Padding in pixels
        
    Returns:
        Cropped image
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    
    # Add padding
    x1 = max(0, int(x1) - padding)
    y1 = max(0, int(y1) - padding)
    x2 = min(w, int(x2) + padding)
    y2 = min(h, int(y2) + padding)
    
    return image[y1:y2, x1:x2]

def draw_detections(
    image: np.ndarray,
    detections: List,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2
) -> np.ndarray:
    """
    Draw bounding boxes on image
    
    Args:
        image: Input image
        detections: List of DetectionResult objects
        color: Box color (BGR)
        thickness: Line thickness
        
    Returns:
        Annotated image
    """
    annotated = image.copy()
    
    for det in detections:
        x1, y1, x2, y2 = map(int, det.bbox)
        
        # Draw box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        
        # Draw label
        label = f"{det.class_name} {det.confidence:.2f}"
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        
        # Background for text
        cv2.rectangle(
            annotated,
            (x1, y1 - label_size[1] - 10),
            (x1 + label_size[0], y1),
            color,
            -1
        )
        
        # Text
        cv2.putText(
            annotated,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )
    
    return annotated

def image_to_bytes(image: np.ndarray, format: str = 'JPEG') -> bytes:
    """
    Convert numpy image to bytes
    
    Args:
        image: Input image (BGR)
        format: Output format
        
    Returns:
        Image bytes
    """
    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Convert to PIL
    pil_image = Image.fromarray(image_rgb)
    
    # Save to bytes
    buffer = io.BytesIO()
    pil_image.save(buffer, format=format)
    
    return buffer.getvalue()

def bytes_to_image(image_bytes: bytes) -> np.ndarray:
    """
    Convert bytes to numpy image
    
    Args:
        image_bytes: Image bytes
        
    Returns:
        Image array (BGR)
    """
    nparr = np.frombuffer(image_bytes, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)

def calculate_iou(box1: List[float], box2: List[float]) -> float:
    """
    Calculate Intersection over Union
    
    Args:
        box1: First box [x1, y1, x2, y2]
        box2: Second box [x1, y1, x2, y2]
        
    Returns:
        IOU value
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Calculate intersection
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i < x1_i or y2_i < y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    
    # Calculate union
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0
