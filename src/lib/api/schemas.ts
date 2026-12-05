import { z } from "zod";

import { CONTRACT_VERSION } from "./config";

export const CLASS_NAMES = ["airplane", "car", "rocket"] as const;
export type ClassName = (typeof CLASS_NAMES)[number];

const finiteProbability = z.number().finite().min(0).max(1);
const nonNegativeTiming = z.number().finite().min(0);

export const healthSchema = z.strictObject({
  status: z.enum(["ok", "degraded"]),
  model_loaded: z.boolean(),
  model_version: z.string().min(1).nullable(),
  contract_version: z.literal(CONTRACT_VERSION),
});

const modelInputSchema = z.strictObject({
  width: z.literal(224),
  height: z.literal(224),
  channels: z.literal(3),
  format: z.literal("png"),
  mean: z.tuple([z.literal(0.485), z.literal(0.456), z.literal(0.406)]),
  std: z.tuple([z.literal(0.229), z.literal(0.224), z.literal(0.225)]),
});

export const modelInfoSchema = z.strictObject({
  id: z.literal("cnn_classifier"),
  architecture: z.literal("resnet18"),
  version: z.string().min(1),
  classes: z.tuple([z.literal("airplane"), z.literal("car"), z.literal("rocket")]),
  input: modelInputSchema,
  metrics: z.strictObject({
    val_accuracy: finiteProbability,
    test_accuracy: finiteProbability.nullable(),
  }),
  trained_at: z.iso.datetime({ offset: true }).nullable(),
});

export const modelsSchema = z.strictObject({ models: z.array(modelInfoSchema) });

export const predictionSchema = z
  .strictObject({
    predicted_class: z.enum(CLASS_NAMES),
    confidence: finiteProbability,
    probabilities: z.strictObject({
      airplane: finiteProbability,
      car: finiteProbability,
      rocket: finiteProbability,
    }),
    model: z.literal("cnn_classifier"),
    model_version: z.string().min(1),
    contract_version: z.literal(CONTRACT_VERSION),
    timing: z.strictObject({
      preprocess_ms: nonNegativeTiming,
      inference_ms: nonNegativeTiming,
      total_ms: nonNegativeTiming,
    }),
  })
  .superRefine((prediction, context) => {
    const entries = CLASS_NAMES.map((name) => [name, prediction.probabilities[name]] as const);
    const sum = entries.reduce((total, [, probability]) => total + probability, 0);
    if (Math.abs(sum - 1) > 0.01) {
      context.addIssue({
        code: "custom",
        message: "Class probabilities must sum to 1 within 0.01.",
      });
    }

    const [argmax] = entries.reduce((best, entry) => (entry[1] > best[1] ? entry : best));
    if (prediction.predicted_class !== argmax) {
      context.addIssue({
        code: "custom",
        message: "predicted_class must match the largest probability.",
      });
    }
    if (
      Math.abs(prediction.confidence - prediction.probabilities[prediction.predicted_class]) > 1e-6
    ) {
      context.addIssue({
        code: "custom",
        message: "confidence must equal the predicted class probability.",
      });
    }
  });

export const apiErrorSchema = z.strictObject({
  error: z.strictObject({
    code: z.enum([
      "invalid_image",
      "image_too_large",
      "unknown_model",
      "contract_mismatch",
      "model_not_loaded",
      "internal",
    ]),
    message: z.string().min(1),
  }),
});

export type HealthResponse = z.infer<typeof healthSchema>;
export type ModelInfo = z.infer<typeof modelInfoSchema>;
export type ModelsResponse = z.infer<typeof modelsSchema>;
export type PredictionResponse = z.infer<typeof predictionSchema>;
