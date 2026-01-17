import axios from 'axios'

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:3001'

export interface BoundingBox {
  x1: number
  y1: number
  x2: number
  y2: number
}

export interface Detection {
  bbox: BoundingBox
  confidence: number
  class_id: number
  class_name: string
}

export interface DetectionResult {
  success: boolean
  filename: string
  fileSize: number
  mimeType: string
  num_detections: number
  detections: Detection[]
}

class MLService {
  private axiosInstance

  constructor() {
    this.axiosInstance = axios.create({
      baseURL: API_BASE_URL,
      timeout: 30000,
    })
  }

  async checkHealth() {
    const response = await this.axiosInstance.get('/ml/health')
    return response.data
  }

  async getModelInfo() {
    const response = await this.axiosInstance.get('/ml/model-info')
    return response.data
  }

  async detectLicensePlate(file: File): Promise<DetectionResult> {
    const formData = new FormData()
    formData.append('file', file)

    const response = await this.axiosInstance.post<DetectionResult>(
      '/ml/detect',
      formData,
      {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      }
    )

    return response.data
  }
}

export const mlService = new MLService()
