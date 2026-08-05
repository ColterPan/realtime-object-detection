/**
 * API client.
 *
 * The 503 handling is the interesting part. The backend sheds load at capacity
 * with `503 + Retry-After` (see docs/adr/0002-bounded-concurrency.md), and that
 * is a normal, expected outcome rather than a fault. Treating it like a generic
 * error would show users a scary message for something that resolves itself in
 * a second, so it gets its own error type and an automatic retry.
 */

import type {
  ApiErrorBody,
  DetectionParams,
  HealthResponse,
  ImageDetectionResponse,
  ModelInfo,
} from '../types/detection';

/** Relative by default: dev proxies /api, production serves both behind nginx. */
const API_BASE = import.meta.env['VITE_API_BASE'] ?? '';
const API_PREFIX = `${API_BASE}/api/v1`;

export class ApiError extends Error {
  readonly code: string;
  readonly status: number;
  readonly requestId: string | undefined;
  readonly fieldErrors: Array<{ field: string; message: string }>;

  constructor(
    message: string,
    status: number,
    code: string,
    requestId?: string,
    fieldErrors: Array<{ field: string; message: string }> = [],
  ) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.requestId = requestId;
    this.fieldErrors = fieldErrors;
  }

  /** True when the server is at capacity and the request is worth retrying. */
  get isCapacityError(): boolean {
    return this.status === 503 && this.code === 'CAPACITY_EXCEEDED';
  }

  /** True when the user must change the file or settings; retrying won't help. */
  get isClientError(): boolean {
    return this.status >= 400 && this.status < 500;
  }
}

async function toApiError(response: Response): Promise<ApiError> {
  let body: ApiErrorBody | null = null;
  try {
    body = (await response.json()) as ApiErrorBody;
  } catch {
    // A non-JSON error body (proxy timeout, nginx 502) is still an error; fall
    // through to a status-derived message rather than masking it.
  }

  const fieldErrors =
    body?.details?.errors?.map((e) => ({ field: e.field, message: e.message })) ?? [];

  return new ApiError(
    body?.message ?? `Request failed with status ${response.status}`,
    response.status,
    body?.error_code ?? `HTTP_${response.status}`,
    body?.request_id,
    fieldErrors,
  );
}

function parseRetryAfterMs(response: Response, fallbackMs: number): number {
  const header = response.headers.get('Retry-After');
  if (!header) return fallbackMs;
  const seconds = Number.parseInt(header, 10);
  return Number.isFinite(seconds) && seconds > 0 ? seconds * 1000 : fallbackMs;
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

export interface DetectImageOptions extends DetectionParams {
  /** Retries apply ONLY to 503 capacity responses, never to client errors. */
  maxRetries?: number;
  signal?: AbortSignal;
}

export async function detectImage(
  file: File,
  options: DetectImageOptions = {},
): Promise<ImageDetectionResponse> {
  const { maxRetries = 2, signal } = options;

  for (let attempt = 0; attempt <= maxRetries; attempt += 1) {
    const form = new FormData();
    form.append('image', file);
    if (options.confidenceThreshold !== undefined) {
      form.append('confidence_threshold', String(options.confidenceThreshold));
    }
    if (options.iouThreshold !== undefined) {
      form.append('iou_threshold', String(options.iouThreshold));
    }
    if (options.model) form.append('model', options.model);
    if (options.maxDetections !== undefined) {
      form.append('max_detections', String(options.maxDetections));
    }
    if (options.classAgnostic !== undefined) {
      form.append('class_agnostic', String(options.classAgnostic));
    }
    if (options.classes) form.append('classes', options.classes);

    // No Content-Type header: the browser must set the multipart boundary.
    const response = await fetch(`${API_PREFIX}/detect/image`, {
      method: 'POST',
      body: form,
      ...(signal ? { signal } : {}),
    });

    if (response.ok) {
      return (await response.json()) as ImageDetectionResponse;
    }

    const error = await toApiError(response);

    // Honour the server's own Retry-After rather than guessing a backoff. It
    // knows its queue depth; the client does not.
    if (error.isCapacityError && attempt < maxRetries) {
      await sleep(parseRetryAfterMs(response, 1000));
      continue;
    }
    throw error;
  }

  throw new ApiError('Server busy, retries exhausted', 503, 'CAPACITY_EXCEEDED');
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const response = await fetch(`${API_PREFIX}/health`, signal ? { signal } : {});
  // /health returns 503 with a valid body when degraded; that body is the
  // useful part, so parse it rather than throwing.
  if (!response.ok && response.status !== 503) {
    throw await toApiError(response);
  }
  return (await response.json()) as HealthResponse;
}


export async function fetchModels(signal?: AbortSignal): Promise<ModelInfo[]> {
  const response = await fetch(`${API_PREFIX}/models`, signal ? { signal } : {});
  if (!response.ok) throw await toApiError(response);
  return (await response.json()) as ModelInfo[];
}
