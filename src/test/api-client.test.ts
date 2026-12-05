import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ApiError } from "@/lib/api/client";
import { getHealth, predictCnn } from "@/lib/api/cnn";

const BASE_URL = "https://model.example";
const validPrediction = () => ({
  predicted_class: "rocket",
  confidence: 0.8,
  probabilities: { airplane: 0.1, car: 0.1, rocket: 0.8 },
  model: "cnn_classifier",
  model_version: "2026.11.1",
  contract_version: "1",
  timing: { preprocess_ms: 2.5, inference_ms: 18, total_ms: 20.5 },
});

function jsonResponse(payload: unknown, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("external CNN API contract v1", () => {
  beforeEach(() => vi.stubGlobal("fetch", vi.fn()));
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it("sends raw base64, model id and contract version and returns a valid prediction", async () => {
    vi.mocked(fetch).mockResolvedValue(jsonResponse(validPrediction()));
    const result = await predictCnn("aGVsbG8=", BASE_URL);
    expect(result.predicted_class).toBe("rocket");
    expect(vi.mocked(fetch).mock.calls[0]?.[0]).toBe(`${BASE_URL}/api/cnn/predict`);
    const init = vi.mocked(fetch).mock.calls[0]?.[1];
    expect(JSON.parse(String(init?.body))).toEqual({
      image: "aGVsbG8=",
      model: "cnn_classifier",
      contract_version: "1",
    });
  });

  it("maps a network failure to offline without inventing a response", async () => {
    vi.mocked(fetch).mockRejectedValue(new TypeError("Failed to fetch"));
    await expect(predictCnn("abc", BASE_URL)).rejects.toMatchObject({ kind: "offline" });
  });

  it("aborts an unresponsive prediction after 30 seconds", async () => {
    vi.useFakeTimers();
    vi.mocked(fetch).mockImplementation(
      (_input, init) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener(
            "abort",
            () => reject(new DOMException("Aborted", "AbortError")),
            { once: true },
          );
        }),
    );
    const request = predictCnn("abc", BASE_URL);
    const rejection = expect(request).rejects.toMatchObject({ kind: "timeout" });
    await vi.advanceTimersByTimeAsync(30_000);
    await rejection;
  });

  it("preserves a 503 model_not_loaded error envelope", async () => {
    vi.mocked(fetch).mockResolvedValue(
      jsonResponse(
        {
          error: { code: "model_not_loaded", message: "Trained weights are not loaded." },
        },
        503,
      ),
    );
    const request = predictCnn("abc", BASE_URL);
    await expect(request).rejects.toMatchObject({
      kind: "http",
      status: 503,
      code: "model_not_loaded",
    });
  });

  it("rejects malformed JSON on a successful HTTP response", async () => {
    vi.mocked(fetch).mockResolvedValue(new Response("{broken", { status: 200 }));
    await expect(predictCnn("abc", BASE_URL)).rejects.toMatchObject({ kind: "invalid-response" });
  });

  it.each([
    [
      "missing class",
      (value: ReturnType<typeof validPrediction>) => {
        value.probabilities = { airplane: 0.1, car: 0.9 } as typeof value.probabilities;
      },
    ],
    [
      "bad probability sum",
      (value: ReturnType<typeof validPrediction>) => {
        value.probabilities.rocket = 0.7;
        value.confidence = 0.7;
      },
    ],
    [
      "argmax mismatch",
      (value: ReturnType<typeof validPrediction>) => {
        value.predicted_class = "airplane";
        value.confidence = 0.1;
      },
    ],
    [
      "confidence mismatch",
      (value: ReturnType<typeof validPrediction>) => {
        value.confidence = 0.7;
      },
    ],
    [
      "contract mismatch",
      (value: ReturnType<typeof validPrediction>) => {
        value.contract_version = "2";
      },
    ],
    [
      "non-finite timing encoded as null",
      (value: ReturnType<typeof validPrediction>) => {
        value.timing.inference_ms = null as unknown as number;
      },
    ],
    [
      "negative timing",
      (value: ReturnType<typeof validPrediction>) => {
        value.timing.total_ms = -1;
      },
    ],
    [
      "out-of-range probability",
      (value: ReturnType<typeof validPrediction>) => {
        value.probabilities.car = 1.2;
      },
    ],
  ])("rejects %s before displaying it", async (_name, mutate) => {
    const payload = validPrediction();
    mutate(payload);
    vi.mocked(fetch).mockResolvedValue(jsonResponse(payload));
    await expect(predictCnn("abc", BASE_URL)).rejects.toMatchObject({ kind: "invalid-response" });
  });

  it("rejects a health response from another contract", async () => {
    vi.mocked(fetch).mockResolvedValue(
      jsonResponse({
        status: "ok",
        model_loaded: true,
        model_version: "v1",
        contract_version: "2",
      }),
    );
    await expect(getHealth(BASE_URL)).rejects.toBeInstanceOf(ApiError);
    await vi.mocked(fetch).mockResolvedValue(
      jsonResponse({
        status: "ok",
        model_loaded: true,
        model_version: "v1",
        contract_version: "2",
      }),
    );
    await expect(getHealth(BASE_URL)).rejects.toMatchObject({ kind: "invalid-response" });
  });
});
