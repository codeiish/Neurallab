import { useQuery } from "@tanstack/react-query";
import {
  AlertTriangle,
  BrainCircuit,
  CheckCircle2,
  Clock3,
  CloudOff,
  LoaderCircle,
  RefreshCw,
  Server,
  ShieldCheck,
  Upload,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import { useBackendStatus } from "@/hooks/useBackendStatus";
import { getModels, predictCnn } from "@/lib/api/cnn";
import { ApiError } from "@/lib/api/client";
import { getApiBaseUrl } from "@/lib/api/config";
import { prepareModelImage } from "@/lib/api/preprocess";
import { CLASS_NAMES, type PredictionResponse } from "@/lib/api/schemas";
import type { LoadedImage } from "@/lib/cnn/image";

const CLASS_LABELS = { airplane: "Airplane", car: "Car", rocket: "Rocket" } as const;

function errorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.kind === "invalid-response")
      return "Invalid response from model service. No scores were displayed.";
    if (error.kind === "offline")
      return "Model service is offline. Local math remains available; no prediction was generated.";
    if (error.kind === "timeout")
      return "Model request timed out. Please retry; no prediction was generated.";
    if (error.kind === "aborted") return "The previous request was cancelled.";
    return error.message;
  }
  return error instanceof Error
    ? error.message
    : "The image could not be prepared for classification.";
}

export function ClassificationStep({
  image,
  onChooseImage,
}: {
  image: LoadedImage;
  onChooseImage: () => void;
}) {
  const baseUrl = getApiBaseUrl();
  const backend = useBackendStatus();
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [roundTripMs, setRoundTripMs] = useState<number | null>(null);
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const requestVersion = useRef(0);
  const abortRef = useRef<AbortController | null>(null);

  const modelsQuery = useQuery({
    queryKey: ["backend-models", baseUrl],
    queryFn: ({ signal }) => getModels(baseUrl ?? undefined, signal),
    enabled: backend.status === "live",
    retry: false,
    staleTime: 5 * 60_000,
  });
  const modelInfo = modelsQuery.data?.models.find((model) => model.id === "cnn_classifier") ?? null;

  useEffect(() => {
    requestVersion.current += 1;
    abortRef.current?.abort();
    setResult(null);
    setRoundTripMs(null);
    setError("");
    setPending(false);
    return () => abortRef.current?.abort();
  }, [image]);

  async function classify() {
    if (!image.source || backend.status !== "live") return;
    const version = ++requestVersion.current;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setPending(true);
    setError("");
    setResult(null);
    setRoundTripMs(null);
    const started = performance.now();
    try {
      const prepared = await prepareModelImage(image.source);
      const prediction = await predictCnn(prepared.image, baseUrl ?? undefined, controller.signal);
      if (version !== requestVersion.current) return;
      setResult(prediction);
      setRoundTripMs(performance.now() - started);
    } catch (caught) {
      if (version === requestVersion.current) setError(errorMessage(caught));
    } finally {
      if (version === requestVersion.current) setPending(false);
    }
  }

  const statusCopy = {
    unconfigured: "Demo mode — no trained model service is connected.",
    checking: "Checking the trained model service…",
    live: "Live inference — the trained PyTorch service is ready.",
    degraded: "The service responded, but no trained model is loaded.",
    offline: "Demo mode — the configured model service is unreachable.",
    invalid: "The health response does not match contract v1.",
  }[backend.status];

  return (
    <section className="mt-6 space-y-5" aria-label="Step 7: Real model classification">
      <div className="rounded-lg border border-border bg-card p-5 sm:p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="flex items-center gap-2 font-mono text-xs text-cyan">
              <BrainCircuit className="size-4" />
              STEP 7 · TRAINED PYTORCH CLASSIFICATION
            </p>
            <h2 className="mt-2 text-2xl font-semibold">Rocket, Airplane or Car?</h2>
            <p className="mt-2 max-w-2xl text-sm leading-relaxed text-muted-foreground">
              This step sends a separate 224×224 RGB image to the external ResNet-18 service. Only
              validated probabilities returned by that trained model appear here.
            </p>
          </div>
          <span
            className={`inline-flex items-center gap-2 rounded-full border px-3 py-1.5 font-mono text-xs ${
              backend.status === "live"
                ? "border-positive/40 bg-positive/10 text-positive"
                : backend.status === "invalid"
                  ? "border-negative/40 bg-negative/10 text-negative"
                  : "border-warning/40 bg-warning/10 text-warning"
            }`}
            data-testid="classification-service-status"
          >
            {backend.status === "live" ? <CheckCircle2 /> : <CloudOff />}
            {backend.status === "live" ? "LIVE MODEL" : "NO PREDICTION"}
          </span>
        </div>

        <div className="mt-5 flex flex-wrap items-center gap-3 border-y border-border py-4 text-sm">
          <span className="text-muted-foreground">{statusCopy}</span>
          {backend.status !== "checking" && backend.status !== "unconfigured" && (
            <Button variant="ghost" size="sm" onClick={backend.retry} disabled={backend.isChecking}>
              <RefreshCw className={backend.isChecking ? "animate-spin" : ""} />
              Retry health check
            </Button>
          )}
        </div>

        {!image.source ? (
          <div className="mt-5 rounded-lg border border-warning/35 bg-warning/5 p-5">
            <h3 className="font-semibold text-warning">Upload a real image to classify</h3>
            <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
              The calibration square is for local matrix mathematics only. Choose a PNG, JPEG or
              WebP photo of a rocket, airplane or car; no class scores exist for the synthetic
              sample.
            </p>
            <Button className="mt-4" variant="outline" onClick={onChooseImage}>
              <Upload />
              Choose an image
            </Button>
          </div>
        ) : (
          <div className="mt-5 flex flex-wrap items-center justify-between gap-4 rounded-lg border border-border bg-background/50 p-4">
            <div className="min-w-0">
              <p className="truncate text-sm font-medium">{image.name}</p>
              <p className="mt-1 font-mono text-xs text-muted-foreground">
                RGB PNG · 224×224 · ImageNet normalization · contract v1
              </p>
            </div>
            <Button onClick={() => void classify()} disabled={pending || backend.status !== "live"}>
              {pending ? <LoaderCircle className="animate-spin" /> : <BrainCircuit />}
              {pending ? "Running real inference…" : "Run real classification"}
            </Button>
          </div>
        )}

        {error && (
          <div
            role="alert"
            className="mt-5 flex items-start gap-3 rounded-lg border border-negative/40 bg-negative/10 p-4 text-sm text-negative"
          >
            <AlertTriangle className="mt-0.5 size-4 shrink-0" />
            <div>
              <strong>Classification unavailable</strong>
              <p className="mt-1">{error}</p>
            </div>
          </div>
        )}

        {result && (
          <div
            className="mt-6 grid gap-5 lg:grid-cols-[minmax(0,1.2fr)_minmax(260px,0.8fr)]"
            data-testid="prediction-result"
          >
            <div className="rounded-lg border border-positive/35 bg-positive/5 p-5">
              <p className="flex items-center gap-2 font-mono text-xs text-positive">
                <ShieldCheck className="size-4" />
                VALIDATED TRAINED-MODEL RESULT
              </p>
              <p className="mt-4 text-sm text-muted-foreground">Predicted class</p>
              <p className="mt-1 text-3xl font-semibold capitalize text-positive">
                {result.predicted_class}
              </p>
              <div className="mt-6 space-y-4">
                {CLASS_NAMES.map((name) => (
                  <div key={name}>
                    <div className="mb-1.5 flex items-center justify-between text-sm">
                      <span>{CLASS_LABELS[name]}</span>
                      <span className="font-mono text-cyan">
                        {(result.probabilities[name] * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div
                      className="h-2 overflow-hidden rounded-full bg-muted"
                      aria-label={`${CLASS_LABELS[name]} probability`}
                    >
                      <div
                        className="h-full rounded-full bg-cyan"
                        style={{ width: `${result.probabilities[name] * 100}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="space-y-4 rounded-lg border border-border bg-background/50 p-5 text-sm">
              <div>
                <p className="flex items-center gap-2 font-mono text-xs text-muted-foreground">
                  <Server className="size-4" />
                  MODEL
                </p>
                <p className="mt-2 font-medium">
                  {modelInfo?.architecture ?? "ResNet-18"} · {result.model}
                </p>
                <p className="mt-1 break-all font-mono text-xs text-muted-foreground">
                  version {result.model_version}
                </p>
                {modelInfo?.trained_at && (
  <p className="mt-2 text-xs text-muted-foreground">
    Trained {new Date(modelInfo.trained_at).toLocaleDateString()}
  </p>
)}
              </div>
              <div className="border-t border-border pt-4">
                <p className="flex items-center gap-2 font-mono text-xs text-muted-foreground">
                  <Clock3 className="size-4" />
                  TIMING
                </p>
                <dl className="mt-3 space-y-2 font-mono text-xs">
                  <div className="flex justify-between gap-3">
                    <dt className="text-muted-foreground">Preprocess · server</dt>
                    <dd>{result.timing.preprocess_ms.toFixed(1)} ms</dd>
                  </div>
                  <div className="flex justify-between gap-3">
                    <dt className="text-muted-foreground">Inference · server</dt>
                    <dd>{result.timing.inference_ms.toFixed(1)} ms</dd>
                  </div>
                  <div className="flex justify-between gap-3">
                    <dt className="text-muted-foreground">Total · server</dt>
                    <dd>{result.timing.total_ms.toFixed(1)} ms</dd>
                  </div>
                  {roundTripMs !== null && (
                    <div className="flex justify-between gap-3 border-t border-border pt-2">
                      <dt className="text-muted-foreground">Browser round-trip</dt>
                      <dd className="text-cyan">{roundTripMs.toFixed(1)} ms</dd>
                    </div>
                  )}
                </dl>
              </div>
            </div>
          </div>
        )}
      </div>

      <div className="rounded-lg border border-border bg-card/50 p-4 text-xs leading-relaxed text-muted-foreground">
        <strong className="text-foreground">Two separate pipelines:</strong> the previous steps
        compute educational grayscale convolutions locally with illustrative dense weights. This
        step alone uses the deployed, trained ResNet-18 and its RGB preprocessing contract. Neither
        pipeline substitutes for the other.
      </div>
    </section>
  );
}
