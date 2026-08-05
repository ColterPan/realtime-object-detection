/**
 * API contract types.
 *
 * These mirror the Pydantic schemas in backend/app/models/schemas.py. They are
 * hand-written rather than generated from the OpenAPI spec because the surface
 * is small and a generator would be more machinery than the problem warrants.
 * If the API grows past a handful of endpoints, generate them instead of
 * maintaining this by hand.
 */

export interface BoundingBox {
  /** Pixel coordinates in the ORIGINAL image space, not the letterboxed 640x640. */
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface Detection {
  class_id: number;
  class_name: string;
  /** 0..1 */
  confidence: number;
  bbox: BoundingBox;
}

export interface DetectionSummary {
  total_objects: number;
  unique_classes: number;
  top_class: string | null;
  class_counts: Record<string, number>;
}

export interface Timing {
  preprocess_ms: number;
  inference_ms: number;
  postprocess_ms: number;
  /** Time spent waiting for an admission slot, tracked separately from work. */
  queue_wait_ms: number;
  total_ms: number;
}

export interface ImageDetectionResponse {
  request_id: string;
  status: 'success';
  model_name: string;
  image_width: number;
  image_height: number;
  detections: Detection[];
  summary: DetectionSummary;
  timing: Timing;
  cached: boolean;
  created_at: string;
}

/** Uniform error envelope returned by every non-2xx response. */
export interface ApiErrorBody {
  error_code: string;
  message: string;
  request_id?: string;
  details?: {
    errors?: Array<{ field: string; message: string; type: string }>;
  };
}

export interface DetectionParams {
  confidenceThreshold?: number;
  iouThreshold?: number;
  model?: string;
  maxDetections?: number;
  /** Suppress overlapping boxes across classes, not just within one. */
  classAgnostic?: boolean;
  /** Comma-separated COCO class allowlist. */
  classes?: string;
}

export interface ModelInfo {
  name: string;
  display_name: string;
  description: string;
  input_size: number;
  num_classes: number;
  loaded: boolean;
  is_default: boolean;
  params_millions: number;
  /** Measured latency and throughput on the reference hardware. */
  relative_speed: string;
  quality: string;
}

export interface ServiceHealth {
  status: 'healthy' | 'degraded' | 'unhealthy';
  detail: string | null;
}

export interface HealthResponse {
  status: 'healthy' | 'degraded' | 'unhealthy';
  timestamp: string;
  version: string;
  services: Record<string, ServiceHealth>;
  inference: {
    model_name: string;
    in_flight: number;
    capacity: number;
    completed_total: number;
    rejected_total: number;
  };
}
