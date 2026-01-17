import { DetectionResult as DetectionResultType } from '../services/ml.service'
import './DetectionResult.css'

interface DetectionResultProps {
  result: DetectionResultType
}

function DetectionResult({ result }: DetectionResultProps) {
  return (
    <div className="detection-result">
      <div className="result-header">
        <h2>Detection Results</h2>
        <div className="result-badge">
          {result.num_detections} plate{result.num_detections !== 1 ? 's' : ''} found
        </div>
      </div>

      <div className="result-summary">
        <div className="summary-item">
          <span className="summary-label">File:</span>
          <span className="summary-value">{result.filename}</span>
        </div>
        <div className="summary-item">
          <span className="summary-label">Size:</span>
          <span className="summary-value">
            {(result.fileSize / 1024).toFixed(1)} KB
          </span>
        </div>
        <div className="summary-item">
          <span className="summary-label">Type:</span>
          <span className="summary-value">{result.mimeType}</span>
        </div>
      </div>

      {result.num_detections > 0 ? (
        <div className="detections-list">
          <h3>Detected License Plates</h3>
          {result.detections.map((detection, index) => (
            <div key={index} className="detection-item">
              <div className="detection-header">
                <span className="detection-index">#{index + 1}</span>
                <span className="detection-class">{detection.class_name}</span>
              </div>
              
              <div className="detection-details">
                <div className="detail-row">
                  <span className="detail-label">Confidence:</span>
                  <div className="confidence-bar-container">
                    <div
                      className="confidence-bar"
                      style={{ width: `${detection.confidence * 100}%` }}
                    />
                    <span className="confidence-text">
                      {(detection.confidence * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>
                
                <div className="detail-row">
                  <span className="detail-label">Bounding Box:</span>
                  <span className="detail-value bbox-value">
                    [{detection.bbox.x1.toFixed(0)}, {detection.bbox.y1.toFixed(0)}, {' '}
                     {detection.bbox.x2.toFixed(0)}, {detection.bbox.y2.toFixed(0)}]
                  </span>
                </div>
              </div>
            </div>
          ))}
        </div>
      ) : (
        <div className="no-detections">
          <p>❌ No license plates detected</p>
          <p className="no-detections-hint">
            Try uploading an image with a clearer view of the license plate
          </p>
        </div>
      )}
    </div>
  )
}

export default DetectionResult
