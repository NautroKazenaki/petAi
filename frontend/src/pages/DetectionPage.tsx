import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import ImageUploader from '../components/ImageUploader'
import DetectionResult from '../components/DetectionResult'
import ImageCanvas from '../components/ImageCanvas'
import { mlService, DetectionResult as DetectionResultType } from '../services/ml.service'
import './DetectionPage.css'

function DetectionPage() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [imageUrl, setImageUrl] = useState<string | null>(null)
  const [detectionResult, setDetectionResult] = useState<DetectionResultType | null>(null)

  const detectMutation = useMutation({
    mutationFn: (file: File) => mlService.detectLicensePlate(file),
    onSuccess: (data) => {
      setDetectionResult(data)
    },
  })

  const handleFileSelect = (file: File) => {
    setSelectedFile(file)
    setDetectionResult(null)
    
    // Create preview URL
    const url = URL.createObjectURL(file)
    setImageUrl(url)
  }

  const handleDetect = () => {
    if (selectedFile) {
      detectMutation.mutate(selectedFile)
    }
  }

  const handleReset = () => {
    setSelectedFile(null)
    setImageUrl(null)
    setDetectionResult(null)
    detectMutation.reset()
  }

  return (
    <div className="detection-page">
      <div className="detection-container">
        {!selectedFile ? (
          <ImageUploader onFileSelect={handleFileSelect} />
        ) : (
          <div className="detection-workspace">
            <div className="image-section">
              <div className="image-container">
                {imageUrl && (
                  <ImageCanvas
                    imageUrl={imageUrl}
                    detections={detectionResult?.detections || []}
                  />
                )}
              </div>
              
              <div className="actions">
                <button
                  onClick={handleDetect}
                  disabled={detectMutation.isPending}
                  className="btn btn-primary"
                >
                  {detectMutation.isPending ? 'Detecting...' : '🔍 Detect License Plates'}
                </button>
                <button onClick={handleReset} className="btn btn-secondary">
                  🔄 Upload New Image
                </button>
              </div>

              {detectMutation.isError && (
                <div className="error-message">
                  ❌ Detection failed: {detectMutation.error.message}
                  <br />
                  <small>Make sure the ML service is running (python ml-service/api/main.py)</small>
                </div>
              )}
            </div>

            {detectionResult && (
              <div className="results-section">
                <DetectionResult result={detectionResult} />
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

export default DetectionPage
