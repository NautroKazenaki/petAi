import { useEffect, useRef } from 'react'
import { Detection } from '../services/ml.service'
import './ImageCanvas.css'

interface ImageCanvasProps {
  imageUrl: string
  detections: Detection[]
}

function ImageCanvas({ imageUrl, detections }: ImageCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const imgRef = useRef<HTMLImageElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    const img = imgRef.current
    
    if (!canvas || !img) return

    const ctx = canvas.getContext('2d')
    if (!ctx) return

    // Wait for image to load
    const handleImageLoad = () => {
      // Set canvas size to match image
      canvas.width = img.naturalWidth
      canvas.height = img.naturalHeight

      // Draw image
      ctx.drawImage(img, 0, 0)

      // Draw detections
      detections.forEach((detection, index) => {
        const { bbox, confidence } = detection
        
        // Draw bounding box
        ctx.strokeStyle = '#00ff00'
        ctx.lineWidth = 4
        ctx.strokeRect(
          bbox.x1,
          bbox.y1,
          bbox.x2 - bbox.x1,
          bbox.y2 - bbox.y1
        )

        // Draw label background
        const label = `#${index + 1} ${(confidence * 100).toFixed(1)}%`
        ctx.font = 'bold 20px Arial'
        const textMetrics = ctx.measureText(label)
        const textHeight = 24
        const padding = 8

        ctx.fillStyle = '#00ff00'
        ctx.fillRect(
          bbox.x1,
          bbox.y1 - textHeight - padding * 2,
          textMetrics.width + padding * 2,
          textHeight + padding * 2
        )

        // Draw label text
        ctx.fillStyle = '#000000'
        ctx.fillText(label, bbox.x1 + padding, bbox.y1 - padding)
      })
    }

    if (img.complete) {
      handleImageLoad()
    } else {
      img.addEventListener('load', handleImageLoad)
      return () => img.removeEventListener('load', handleImageLoad)
    }
  }, [imageUrl, detections])

  return (
    <div className="image-canvas-container">
      <img
        ref={imgRef}
        src={imageUrl}
        alt="Detection input"
        style={{ display: 'none' }}
      />
      <canvas ref={canvasRef} className="image-canvas" />
    </div>
  )
}

export default ImageCanvas
