import type { z } from "zod";

import { apiErrorSchema } from "./schemas";

export type ApiErrorKind =
  "not-configured" | "offline" | "timeout" | "aborted" | "http" | "invalid-response";

export class ApiError extends Error {
  readonly kind: ApiErrorKind;
  readonly status: number | null;
  readonly code: string | null;

  constructor(
    message: string,
    kind: ApiErrorKind,
    options: { status?: number; code?: string; cause?: unknown } = {},
  ) {
    super(message, options.cause === undefined ? undefined : { cause: options.cause });
    this.name = "ApiError";
    this.kind = kind;
    this.status = options.status ?? null;
    this.code = options.code ?? null;
  }
}

interface RequestOptions {
  method?: "GET" | "POST";
  body?: unknown;
  timeoutMs?: number;
  signal?: AbortSignal;
}

export async function requestApi<T>(
  baseUrl: string,
  path: string,
  schema: z.ZodType<T>,
  options: RequestOptions = {},
): Promise<T> {
  const controller = new AbortController();
  let timedOut = false;
  const timeoutMs = options.timeoutMs ?? 10_000;
  const timer = globalThis.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);
  const abortFromCaller = () => controller.abort();
  options.signal?.addEventListener("abort", abortFromCaller, { once: true });
  if (options.signal?.aborted) controller.abort();

  try {
    const response = await fetch(`${baseUrl}${path}`, {
      method: options.method ?? "GET",
      ...(options.body === undefined
        ? {}
        : { headers: { "Content-Type": "application/json" }, body: JSON.stringify(options.body) }),
      signal: controller.signal,
    });

    let payload: unknown;
    try {
      payload = await response.json();
    } catch (error) {
      if (!response.ok) {
        throw new ApiError(`Model service returned HTTP ${response.status}.`, "http", {
          status: response.status,
          cause: error,
        });
      }
      throw new ApiError(
        "Invalid response from model service: malformed JSON.",
        "invalid-response",
        {
          status: response.status,
          cause: error,
        },
      );
    }

    if (!response.ok) {
      const errorPayload = apiErrorSchema.safeParse(payload);
      throw new ApiError(
        errorPayload.success
          ? errorPayload.data.error.message
          : `Model service returned HTTP ${response.status}.`,
        "http",
        {
          status: response.status,
          ...(errorPayload.success ? { code: errorPayload.data.error.code } : {}),
        },
      );
    }

    const parsed = schema.safeParse(payload);
    if (!parsed.success) {
      throw new ApiError("Invalid response from model service.", "invalid-response", {
        status: response.status,
        cause: parsed.error,
      });
    }
    return parsed.data;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (timedOut) {
      throw new ApiError("The model service did not respond before the timeout.", "timeout", {
        cause: error,
      });
    }
    if (controller.signal.aborted) {
      throw new ApiError("The model request was cancelled.", "aborted", { cause: error });
    }
    throw new ApiError("The model service is offline or unreachable.", "offline", { cause: error });
  } finally {
    globalThis.clearTimeout(timer);
    options.signal?.removeEventListener("abort", abortFromCaller);
  }
}
