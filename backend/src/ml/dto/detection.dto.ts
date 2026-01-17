export interface BoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface Detection {
  bbox: BoundingBox;
  confidence: number;
  class_id: number;
  class_name: string;
}

export interface DetectionResult {
  success: boolean;
  filename: string;
  fileSize: number;
  mimeType: string;
  num_detections: number;
  detections: Detection[];
}
