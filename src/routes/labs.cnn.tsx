import { createFileRoute } from "@tanstack/react-router";
import { CnnLab } from "@/components/cnn/CnnLab";

export const Route = createFileRoute("/labs/cnn")({
  head: () => ({
    meta: [
      { title: "CNN Interactive Laboratory — NeuralLab" },
      {
        name: "description",
        content:
          "Step-by-step Convolutional Neural Network laboratory: pixel matrices, real 3×3 cross-correlation, feature maps, ReLU, max pooling, and PyTorch classification.",
      },
      { property: "og:title", content: "CNN Interactive Laboratory — NeuralLab" },
      {
        property: "og:description",
        content: "Inspect every CNN computation live from raw pixels to model predictions.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: CnnLab,
});