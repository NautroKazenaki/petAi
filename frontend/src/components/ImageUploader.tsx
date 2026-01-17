import { useCallback } from 'react'
import { useDropzone } from 'react-dropzone'
import './ImageUploader.css'

interface ImageUploaderProps {
  onFileSelect: (file: File) => void
}

function ImageUploader({ onFileSelect }: ImageUploaderProps) {
  const onDrop = useCallback((acceptedFiles: File[]) => {
    if (acceptedFiles.length > 0) {
      onFileSelect(acceptedFiles[0])
    }
  }, [onFileSelect])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'image/*': ['.png', '.jpg', '.jpeg', '.webp', '.bmp']
    },
    multiple: false,
    maxSize: 10 * 1024 * 1024 // 10MB
  })

  return (
    <div
      {...getRootProps()}
      className={`image-uploader ${isDragActive ? 'drag-active' : ''}`}
    >
      <input {...getInputProps()} />
      <div className="upload-content">
        <div className="upload-icon">📁</div>
        <h2>Upload Image</h2>
        {isDragActive ? (
          <p className="upload-text">Drop the image here...</p>
        ) : (
          <>
            <p className="upload-text">
              Drag & drop an image here, or click to select
            </p>
            <p className="upload-hint">
              Supported formats: JPG, PNG, WebP, BMP (max 10MB)
            </p>
          </>
        )}
        <button type="button" className="upload-button">
          Choose Image
        </button>
      </div>
    </div>
  )
}

export default ImageUploader
