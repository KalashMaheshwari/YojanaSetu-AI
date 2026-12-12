import {
  ConfigResponse,
  ErrorResponse,
  FeedbackRequest,
  FeedbackResponse,
  HealthResponse,
  QueryRequest,
  QueryResponse,
} from "../types/api";

const DEFAULT_BASE_URL = import.meta.env.PROD
  ? "https://klshh-yojanasetuai.hf.space"
  : "http://localhost:8000";
const RAW_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.trim() || DEFAULT_BASE_URL;
const RAW_V1_PREFIX =
  import.meta.env.VITE_API_V1_PREFIX?.trim() || "/api/v1";

export const API_BASE_URL = RAW_BASE_URL.replace(/\/+$/, "");
export const API_V1_PREFIX = RAW_V1_PREFIX.startsWith("/")
  ? RAW_V1_PREFIX.replace(/\/+$/, "")
  : `/${RAW_V1_PREFIX.replace(/\/+$/, "")}`;
const IS_HF_GRADIO_BACKEND = API_BASE_URL.includes(".hf.space");

export class ApiClientError extends Error {
  public readonly status: number;
  public readonly code: string;
  public readonly details?: unknown;
  public readonly requestId?: string | null;
  public readonly isNetworkError: boolean;

  constructor(params: {
    message: string;
    status?: number;
    code?: string;
    details?: unknown;
    requestId?: string | null;
    isNetworkError?: boolean;
  }) {
    super(params.message);
    this.name = "ApiClientError";
    this.status = params.status ?? 0;
    this.code = params.code ?? "API_ERROR";
    this.details = params.details;
    this.requestId = params.requestId ?? null;
    this.isNetworkError = params.isNetworkError ?? false;
  }
}

function generateRequestId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `req-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

async function requestJson<T>(
  path: string,
  options: RequestInit & { timeoutMs?: number } = {}
): Promise<{ data: T; requestId: string | null }> {
  const { timeoutMs = 15000, headers, ...fetchOptions } = options;
  const controller = new AbortController();
  const timeoutHandle = window.setTimeout(() => controller.abort(), timeoutMs);
  const clientRequestId = generateRequestId();

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...fetchOptions,
      headers: {
        "Content-Type": "application/json",
        "X-Request-ID": clientRequestId,
        ...(headers ?? {}),
      },
      signal: controller.signal,
    });

    const responseRequestId =
      response.headers.get("X-Request-ID") ?? clientRequestId;

    let body: unknown = null;
    const contentType = response.headers.get("content-type") ?? "";
    if (contentType.includes("application/json")) {
      body = await response.json();
    } else {
      const text = await response.text();
      body = text ? { message: text } : null;
    }

    if (!response.ok) {
      const errBody = body as Partial<ErrorResponse> | null;
      const errDetail = errBody?.error;
      throw new ApiClientError({
        message:
          errDetail?.message ||
          `Request failed with status ${response.status}`,
        status: response.status,
        code: errDetail?.code || `HTTP_${response.status}`,
        details: errDetail?.details,
        requestId: errBody?.request_id ?? responseRequestId,
        isNetworkError: false,
      });
    }

    return {
      data: body as T,
      requestId: responseRequestId,
    };
  } catch (error) {
    if (error instanceof ApiClientError) {
      throw error;
    }
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new ApiClientError({
        message: "The request timed out while waiting for the server.",
        status: 504,
        code: "CLIENT_TIMEOUT",
        isNetworkError: true,
      });
    }
    throw new ApiClientError({
      message:
        "Unable to reach the backend server. Please verify it is running.",
      status: 0,
      code: "NETWORK_UNREACHABLE",
      isNetworkError: true,
    });
  } finally {
    window.clearTimeout(timeoutHandle);
  }
}

export async function fetchBackendHealth(): Promise<HealthResponse> {
  if (IS_HF_GRADIO_BACKEND) {
    await requestJson<Record<string, unknown>>("/gradio_api/info", {
      method: "GET",
      timeoutMs: 8000,
    });
    return {
      status: "healthy",
      service: "YojanaSetu AI (Hugging Face Space)",
      version: "0.1.0",
      timestamp: new Date().toISOString(),
      ai_integration_status: "configured",
    };
  }
  const { data } = await requestJson<HealthResponse>("/health", {
    method: "GET",
    timeoutMs: 4500,
  });
  return data;
}

export async function fetchBackendConfig(): Promise<ConfigResponse> {
  if (IS_HF_GRADIO_BACKEND) {
    return {
      app_name: "YojanaSetu AI (Hugging Face Space)",
      version: "0.1.0",
      default_language: "en",
      supported_languages: [
        { code: "en", name: "English", native_name: "English" },
        { code: "hi", name: "Hindi", native_name: "हिन्दी" },
        { code: "mr", name: "Marathi", native_name: "मराठी" },
      ],
      max_query_length: 1000,
      features: {
        feedback_enabled: false,
        voice_input_enabled: true,
        ai_pipeline_connected: true,
      },
    };
  }
  const { data } = await requestJson<ConfigResponse>(
    `${API_V1_PREFIX}/config`,
    {
      method: "GET",
      timeoutMs: 5000,
    }
  );
  return data;
}

async function submitGradioSpaceQuery(
  payload: QueryRequest
): Promise<{ data: QueryResponse; requestId: string | null }> {
  const controller = new AbortController();
  const timeoutHandle = window.setTimeout(() => controller.abort(), 150000);
  try {
    const startRes = await fetch(`${API_BASE_URL}/gradio_api/call/gradio_ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ data: [payload.query, payload.language] }),
      signal: controller.signal,
    });
    if (!startRes.ok) {
      throw new ApiClientError({
        message: `HF Space call failed (${startRes.status})`,
        status: startRes.status,
      });
    }
    const { event_id } = (await startRes.json()) as { event_id: string };
    const sseRes = await fetch(
      `${API_BASE_URL}/gradio_api/call/gradio_ask/${event_id}`,
      { signal: controller.signal }
    );
    if (!sseRes.ok) {
      throw new ApiClientError({
        message: `HF Space stream failed (${sseRes.status})`,
        status: sseRes.status,
      });
    }
    const text = await sseRes.text();
    const lines = text.split(/\r?\n/);
    let currentEvent = "";
    for (const ln of lines) {
      if (ln.startsWith("event:")) {
        currentEvent = ln.slice(6).trim();
      } else if (ln.startsWith("data:") && currentEvent === "complete") {
        const parsed = JSON.parse(ln.slice(5).trim()) as [string, QueryResponse];
        if (parsed && parsed[1]) {
          return { data: parsed[1], requestId: event_id };
        }
      } else if (ln.startsWith("data:") && currentEvent === "error") {
        const errObj = JSON.parse(ln.slice(5).trim()) as { error?: string };
        throw new ApiClientError({
          message: errObj?.error || "HF Space inference error",
          status: 500,
        });
      }
    }
    throw new ApiClientError({
      message: "Incomplete response from HF Space",
      status: 502,
    });
  } finally {
    window.clearTimeout(timeoutHandle);
  }
}

export async function submitQuery(
  payload: QueryRequest
): Promise<{ data: QueryResponse; requestId: string | null }> {
  // Enforce exact QueryRequest schema fields (backend uses extra="forbid")
  const sanitizedPayload: QueryRequest = {
    query: payload.query.trim(),
    language: payload.language.trim().toLowerCase(),
    ...(payload.session_id ? { session_id: payload.session_id.slice(0, 128) } : {}),
    ...(payload.metadata ? { metadata: payload.metadata } : {}),
  };

  if (IS_HF_GRADIO_BACKEND) {
    return submitGradioSpaceQuery(sanitizedPayload);
  }

  return requestJson<QueryResponse>(`${API_V1_PREFIX}/query`, {
    method: "POST",
    body: JSON.stringify(sanitizedPayload),
    timeoutMs: 120000,
  });
}

export async function submitFeedback(
  payload: FeedbackRequest
): Promise<FeedbackResponse> {
  // Enforce exact FeedbackRequest schema fields (backend uses extra="forbid")
  const sanitizedPayload: FeedbackRequest = {
    query: payload.query.trim().slice(0, 2000),
    language: payload.language.trim().toLowerCase(),
    rating: Math.min(5, Math.max(1, Math.round(payload.rating))),
    ...(payload.helpful !== undefined ? { helpful: payload.helpful } : {}),
    ...(payload.answer ? { answer: payload.answer.trim().slice(0, 5000) } : {}),
    ...(payload.query_id ? { query_id: payload.query_id.slice(0, 128) } : {}),
    ...(payload.category ? { category: payload.category } : {}),
    ...(payload.comment
      ? { comment: payload.comment.trim().slice(0, 2000) }
      : {}),
  };

  const { data } = await requestJson<FeedbackResponse>(
    `${API_V1_PREFIX}/feedback`,
    {
      method: "POST",
      body: JSON.stringify(sanitizedPayload),
      timeoutMs: 10000,
    }
  );
  return data;
}
