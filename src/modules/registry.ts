export type ModuleStatus = "available" | "coming-soon";

export type ModuleCategory =
  | "Computer Vision"
  | "Deep Learning"
  | "Language Models"
  | "AI Systems";

export interface LearningModule {
  id: string;
  title: string;
  subtitle: string;
  description: string;
  category: ModuleCategory;
  difficulty: "Foundational" | "Intermediate" | "Advanced";
  durationMinutes: number;
  stepsCount?: number;
  status: ModuleStatus;
  route?: "/labs/cnn";
  topics: string[];
}

export interface LearningPath {
  id: string;
  title: string;
  summary: string;
  moduleIds: string[];
  level: string;
}

export const LEARNING_MODULES: readonly LearningModule[] = [
  {
    id: "cnn-visualizer",
    title: "CNN Visualizer",
    subtitle: "From Pixels to Predictions",
    description:
      "Inspect raw pixel matrices, run real 3×3 cross-correlation kernels, visualize feature maps, ReLU, 2×2 max pooling, and connect to a trained PyTorch classifier.",
    category: "Computer Vision",
    difficulty: "Foundational",
    durationMinutes: 25,
    stepsCount: 7,
    status: "available",
    route: "/labs/cnn",
    topics: ["Cross-Correlation", "Feature Maps", "ReLU", "Max Pooling", "PyTorch Inference"],
  },
  {
    id: "transformer-architecture",
    title: "Transformer Architecture",
    subtitle: "Self-Attention & Positional Encoding",
    description:
      "Query-key-value dot products, scaled attention weights, multi-head projections, and residual stream routing.",
    category: "Language Models",
    difficulty: "Intermediate",
    durationMinutes: 30,
    status: "coming-soon",
    topics: ["Self-Attention", "QKV Matrices", "Multi-Head"],
  },
  {
    id: "how-llms-work",
    title: "How Large Language Models Work",
    subtitle: "Tokenization to Next-Token Sampling",
    description:
      "Byte-pair encoding, autoregressive decoding loops, logits, temperature scaling, and top-p sampling.",
    category: "Language Models",
    difficulty: "Intermediate",
    durationMinutes: 30,
    status: "coming-soon",
    topics: ["BPE Tokens", "Logits", "Sampling"],
  },
  {
    id: "neural-networks",
    title: "Neural Networks",
    subtitle: "Perceptrons & Decision Boundaries",
    description:
      "Matrix multiplication, bias shifts, non-linear decision boundaries, and hidden layer representations.",
    category: "Deep Learning",
    difficulty: "Foundational",
    durationMinutes: 20,
    status: "coming-soon",
    topics: ["Linear Algebra", "Activations", "Boundaries"],
  },
  {
    id: "backpropagation",
    title: "Backpropagation",
    subtitle: "Computational Graphs & Gradients",
    description:
      "Reverse-mode automatic differentiation, chain rule flow, loss landscapes, and gradient descent updates.",
    category: "Deep Learning",
    difficulty: "Intermediate",
    durationMinutes: 25,
    status: "coming-soon",
    topics: ["Chain Rule", "Autograd", "Optimizers"],
  },
  {
    id: "rag-architecture",
    title: "RAG Architecture",
    subtitle: "Embeddings & Vector Retrieval",
    description:
      "Chunking strategies, dense vector similarity, hybrid reranking, and grounded context assembly.",
    category: "AI Systems",
    difficulty: "Intermediate",
    durationMinutes: 25,
    status: "coming-soon",
    topics: ["Embeddings", "ANN Search", "Reranking"],
  },
  {
    id: "computer-vision",
    title: "Computer Vision",
    subtitle: "Detection, Segmentation & ViTs",
    description:
      "Feature pyramids, anchor-free detection heads, patch embeddings, and spatial reasoning.",
    category: "Computer Vision",
    difficulty: "Advanced",
    durationMinutes: 35,
    status: "coming-soon",
    topics: ["Object Detection", "Patch Tokens", "IoU"],
  },
  {
    id: "kubernetes-architecture",
    title: "Kubernetes Architecture",
    subtitle: "Control Plane & ML Workloads",
    description:
      "Scheduler loops, etcd reconciliation, GPU pod placement, and autoscaling inference replicas.",
    category: "AI Systems",
    difficulty: "Advanced",
    durationMinutes: 30,
    status: "coming-soon",
    topics: ["Control Plane", "Scheduling", "GPU Serving"],
  },
] as const;

export const LEARNING_PATHS: readonly LearningPath[] = [
  {
    id: "vision-foundations",
    title: "Visual Intelligence Track",
    summary: "Master spatial feature extraction from raw pixel grids to real PyTorch image classifiers.",
    moduleIds: ["cnn-visualizer", "computer-vision"],
    level: "Start here",
  },
  {
    id: "core-deep-learning",
    title: "Core Deep Learning Math",
    summary: "Build intuition for matrix layers, non-linearities, and gradient-based learning.",
    moduleIds: ["neural-networks", "backpropagation"],
    level: "Foundational",
  },
  {
    id: "modern-ai-systems",
    title: "Modern AI Systems & LLMs",
    summary: "Follow tokens through attention blocks, retrieval pipelines, and production clusters.",
    moduleIds: ["transformer-architecture", "how-llms-work", "rag-architecture", "kubernetes-architecture"],
    level: "Systems",
  },
] as const;

export const TOPIC_CATEGORIES: readonly { name: ModuleCategory; count: number; focus: string }[] = [
  {
    name: "Computer Vision",
    count: 2,
    focus: "Spatial kernels, activation maps, pooling, and visual recognition.",
  },
  {
    name: "Deep Learning",
    count: 2,
    focus: "Perceptrons, gradients, and numerical optimization mechanics.",
  },
  {
    name: "Language Models",
    count: 2,
    focus: "Attention tensors, embeddings, and autoregressive generation.",
  },
  {
    name: "AI Systems",
    count: 2,
    focus: "Retrieval indexing, model serving, and distributed scheduling.",
  },
] as const;