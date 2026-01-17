"""
FastAPI service for license plate detection inference
"""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
from typing import List, Dict, Any
import logging

from api.inference import LicensePlateDetector, DetectionResult
from config import APIConfig, InferenceConfig

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="License Plate Detection API",
    description="YOLOv8-based license plate detection service",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=APIConfig.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize detector (loaded once at startup)
detector: LicensePlateDetector = None

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    global detector
    logger.info("Loading license plate detection model...")
    
    try:
        detector = LicensePlateDetector(
            model_path=InferenceConfig.MODEL_PATH,
            conf_threshold=InferenceConfig.CONF_THRESHOLD,
            device=InferenceConfig.DEVICE
        )
        logger.info("✓ Model loaded successfully")
    except Exception as e:
        logger.error(f"✗ Failed to load model: {e}")
        logger.warning("API will start but detection will fail until model is available")
        detector = None

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down API service...")

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "service": "License Plate Detection API",
        "status": "running",
        "model_loaded": detector is not None
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    if detector is None:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "model_loaded": False,
                "message": "Model not loaded"
            }
        )
    
    return {
        "status": "healthy",
        "model_loaded": True,
        "model_path": str(InferenceConfig.MODEL_PATH),
        "conf_threshold": InferenceConfig.CONF_THRESHOLD,
        "device": str(InferenceConfig.DEVICE)
    }

@app.post("/detect", response_model=Dict[str, Any])
async def detect_license_plate(file: UploadFile = File(...)):
    """
    Detect license plates in uploaded image
    
    Args:
        file: Image file (jpg, png, etc.)
        
    Returns:
        JSON with detection results including bounding boxes and confidence scores
    """
    if detector is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train a model first."
        )
    
    # Check file extension
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in APIConfig.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {APIConfig.ALLOWED_EXTENSIONS}"
        )
    
    # Read file
    try:
        contents = await file.read()
        
        # Check file size
        if len(contents) > APIConfig.MAX_FILE_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"File too large. Max size: {APIConfig.MAX_FILE_SIZE / 1024 / 1024}MB"
            )
        
        # Run detection
        results = detector.detect_from_bytes(contents)
        
        return {
            "success": True,
            "filename": file.filename,
            "num_detections": len(results),
            "detections": [r.to_dict() for r in results]
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Detection error: {e}")
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")

@app.post("/detect/batch", response_model=Dict[str, Any])
async def detect_batch(files: List[UploadFile] = File(...)):
    """
    Detect license plates in multiple images
    
    Args:
        files: List of image files
        
    Returns:
        JSON with detection results for each image
    """
    if detector is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train a model first."
        )
    
    if len(files) > 10:
        raise HTTPException(
            status_code=400,
            detail="Maximum 10 images per batch"
        )
    
    results = []
    
    for file in files:
        try:
            contents = await file.read()
            detections = detector.detect_from_bytes(contents)
            
            results.append({
                "filename": file.filename,
                "success": True,
                "num_detections": len(detections),
                "detections": [d.to_dict() for d in detections]
            })
        except Exception as e:
            logger.error(f"Error processing {file.filename}: {e}")
            results.append({
                "filename": file.filename,
                "success": False,
                "error": str(e)
            })
    
    return {
        "success": True,
        "total_images": len(files),
        "results": results
    }

@app.get("/model/info")
async def model_info():
    """Get information about loaded model"""
    if detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return detector.get_model_info()

def main():
    """Start the API server"""
    logger.info("=" * 50)
    logger.info("License Plate Detection API")
    logger.info("=" * 50)
    logger.info(f"Host: {APIConfig.HOST}")
    logger.info(f"Port: {APIConfig.PORT}")
    logger.info(f"Model: {InferenceConfig.MODEL_PATH}")
    logger.info("=" * 50)
    
    uvicorn.run(
        "main:app",
        host=APIConfig.HOST,
        port=APIConfig.PORT,
        reload=APIConfig.RELOAD,
        workers=APIConfig.WORKERS
    )

if __name__ == "__main__":
    main()
