import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { ClassificationStep } from "@/components/cnn/ClassificationStep";
import { ApiError, type ApiErrorKind } from "@/lib/api/client";
import { sampleMatrix, type LoadedImage } from "@/lib/cnn/image";

const mocks = vi.hoisted(() => ({ predict: vi.fn(), models: vi.fn(), preprocess: vi.fn() }));
vi.mock("@/lib/api/cnn", () => ({ predictCnn: mocks.predict, getModels: mocks.models }));
vi.mock("@/lib/api/preprocess", () => ({ prepareModelImage: mocks.preprocess }));
vi.mock("@/hooks/useBackendStatus", () => ({
  useBackendStatus: () => ({
    status: "live",
    health: { status: "ok", model_loaded: true, model_version: "v1", contract_version: "1" },
    isChecking: false,
    retry: vi.fn(),
  }),
}));

const image: LoadedImage = {
  matrix: sampleMatrix(16),
  original: { rows: 16, cols: 16 },
  name: "rocket-photo.png",
  source: new Blob(["image"], { type: "image/png" }),
};

function renderStep() {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={queryClient}>
      <ClassificationStep image={image} onChooseImage={vi.fn()} />
    </QueryClientProvider>,
  );
}

const validResult = {
  predicted_class: "rocket",
  confidence: 0.8,
  probabilities: { airplane: 0.1, car: 0.1, rocket: 0.8 },
  model: "cnn_classifier",
  model_version: "v1",
  contract_version: "1",
  timing: { preprocess_ms: 2, inference_ms: 15, total_ms: 17 },
};

describe("ClassificationStep", () => {
  beforeEach(() => {
    mocks.predict.mockReset();
    mocks.models.mockReset().mockResolvedValue({ models: [] });
    mocks.preprocess.mockReset().mockResolvedValue({ image: "aGVsbG8=", bytes: 8 });
  });

  it.each([
    ["offline", "offline"],
    ["timeout", "timeout"],
    ["503 model not loaded", "http"],
    ["malformed JSON", "invalid-response"],
    ["bad probability sum", "invalid-response"],
    ["argmax mismatch", "invalid-response"],
    ["contract mismatch", "invalid-response"],
    ["non-finite timing", "invalid-response"],
  ] as const)("shows an error and no percentages for %s", async (_name, kind) => {
    mocks.predict.mockRejectedValue(
      new ApiError("Service failure", kind as ApiErrorKind, { status: 503 }),
    );
    renderStep();
    fireEvent.click(screen.getByRole("button", { name: "Run real classification" }));
    expect(await screen.findByRole("alert")).toBeVisible();
    expect(screen.queryByTestId("prediction-result")).not.toBeInTheDocument();
    expect(screen.queryByText(/%/)).not.toBeInTheDocument();
  });

  it("renders only a validated response with model and timing details", async () => {
    mocks.predict.mockResolvedValue(validResult);
    renderStep();
    fireEvent.click(screen.getByRole("button", { name: "Run real classification" }));
    expect(await screen.findByTestId("prediction-result")).toBeVisible();
    expect(screen.getByText("80.0%")).toBeVisible();
    expect(screen.getByText("version v1")).toBeVisible();
    expect(screen.getByText("Inference · server")).toBeVisible();
    expect(screen.getByText("Browser round-trip")).toBeVisible();
  });

  it("never invents scores for the synthetic calibration image", () => {
    const queryClient = new QueryClient();
    render(
      <QueryClientProvider client={queryClient}>
        <ClassificationStep
          image={{ ...image, source: null, name: "Calibration square" }}
          onChooseImage={vi.fn()}
        />
      </QueryClientProvider>,
    );
    expect(screen.getByText("Upload a real image to classify")).toBeVisible();
    expect(screen.queryByText(/%/)).not.toBeInTheDocument();
    expect(mocks.predict).not.toHaveBeenCalled();
  });
});
