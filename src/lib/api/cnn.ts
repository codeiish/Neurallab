import { CONTRACT_VERSION, getApiBaseUrl } from "./config";
import { ApiError, requestApi } from "./client";
import {
  healthSchema,
  modelsSchema,
  predictionSchema,
  type HealthResponse,
  type ModelsResponse,
  type PredictionResponse,
} from "./schemas";

function configuredBaseUrl(baseUrl?: string): string {
  const resolved = (baseUrl ?? getApiBaseUrl())?.replace(/\/+$/, "") ?? null;
  if (!resolved) {
    throw new ApiError("No trained model service is connected.", "not-configured");
  }
  return resolved;
}

export function getHealth(baseUrl?: string, signal?: AbortSignal): Promise<HealthResponse> {
  return requestApi(configuredBaseUrl(baseUrl), "/api/health", healthSchema, {
    timeoutMs: 5_000,
    ...(signal ? { signal } : {}),
  });
}

export function getModels(baseUrl?: string, signal?: AbortSignal): Promise<ModelsResponse> {
  return requestApi(configuredBaseUrl(baseUrl), "/api/models", modelsSchema, {
    timeoutMs: 8_000,
    ...(signal ? { signal } : {}),
  });
}

export function predictCnn(
  image: string,
  baseUrl?: string,
  signal?: AbortSignal,
): Promise<PredictionResponse> {
  return requestApi(configuredBaseUrl(baseUrl), "/api/cnn/predict", predictionSchema, {
    method: "POST",
    body: { image, model: "cnn_classifier", contract_version: CONTRACT_VERSION },
    timeoutMs: 30_000,
    ...(signal ? { signal } : {}),
  });
}
