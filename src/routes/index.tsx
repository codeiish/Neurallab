import { createFileRoute, Link } from "@tanstack/react-router";
import { motion } from "framer-motion";
import { ArrowRight, Calculator, Cpu, Layers, Lock, Server } from "lucide-react";
import { MiniConvPreview } from "@/components/landing/MiniConvPreview";
import { NeuralHeroCanvas } from "@/components/landing/NeuralHeroCanvas";
import { LEARNING_MODULES, LEARNING_PATHS, TOPIC_CATEGORIES } from "@/modules/registry";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "NeuralLab — Understand AI From the Inside" },
      {
        name: "description",
        content:
          "Explore the algorithms, architectures, and mathematics behind modern artificial intelligence through real interactive computations.",
      },
      { property: "og:title", content: "NeuralLab — Understand AI From the Inside" },
      {
        property: "og:description",
        content:
          "Interactive CNN laboratory with real matrix cross-correlation, ReLU, max pooling, and external PyTorch inference integration.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: LandingPage,
});

function LandingPage() {
  const cnnModule = LEARNING_MODULES[0];
  const upcomingModules = LEARNING_MODULES.slice(1, 5);

  return (
    <div className="relative">
      <section className="lab-hero-glow lab-grid relative overflow-hidden border-b border-border/80">
        <NeuralHeroCanvas />
        <div className="relative mx-auto max-w-7xl px-4 py-20 sm:px-6 lg:py-28">
          <div className="grid items-center gap-12 lg:grid-cols-12">
            <motion.div
              initial={{ opacity: 0, y: 16 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.45 }}
              className="lg:col-span-7"
            >
              <p className="font-mono text-xs uppercase tracking-[0.18em] text-cyan">
                Interactive Scientific Computing · AI Education
              </p>
              <h1 className="mt-4 text-4xl font-bold tracking-tight text-foreground sm:text-5xl lg:text-[3.35rem] lg:leading-[1.08]">
                Understand AI From the Inside.
              </h1>
              <p className="mt-5 max-w-2xl text-base leading-relaxed text-muted-foreground sm:text-lg">
                Explore the algorithms, architectures, and mathematics behind modern artificial
                intelligence through interactive experiments. Every matrix, kernel, and activation
                is computed live—never faked.
              </p>
              <div className="mt-8 flex flex-wrap items-center gap-3">
                <Link
                  to="/labs"
                  className="inline-flex items-center gap-2 rounded-lg bg-primary px-5 py-2.5 text-sm font-semibold text-primary-foreground transition-opacity hover:opacity-90"
                >
                  Explore Learning Labs
                  <ArrowRight className="h-4 w-4" />
                </Link>
                <a
                  href="#how-it-works"
                  className="inline-flex items-center gap-2 rounded-lg border border-border bg-secondary/60 px-5 py-2.5 text-sm font-medium text-foreground transition-colors hover:bg-secondary"
                >
                  How It Works
                </a>
              </div>
            </motion.div>

            <motion.div
              initial={{ opacity: 0, y: 18 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5, delay: 0.08 }}
              className="lg:col-span-5"
            >
              <MiniConvPreview />
            </motion.div>
          </div>
        </div>
      </section>

      <section className="mx-auto max-w-7xl px-4 py-16 sm:px-6 lg:py-20">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-2xl font-semibold text-foreground sm:text-3xl">
              Featured Learning Modules
            </h2>
            <p className="mt-2 max-w-2xl text-sm text-muted-foreground">
              Start with our flagship Convolutional Neural Network laboratory, built on an
              extensible module registry for upcoming architectures.
            </p>
          </div>
          <Link
            to="/labs"
            className="inline-flex items-center gap-1.5 font-mono text-xs text-cyan hover:underline"
          >
            View all 8 modules
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>

        <div className="mt-8 grid gap-6 lg:grid-cols-12">
          {cnnModule && (
            <div className="lab-panel lab-glow flex flex-col justify-between rounded-xl p-6 lg:col-span-7">
              <div>
                <div className="flex items-center justify-between gap-3">
                  <span className="inline-flex items-center gap-1.5 rounded-full border border-positive/40 bg-positive/10 px-2.5 py-0.5 font-mono text-xs text-positive">
                    Available · {cnnModule.stepsCount} Interactive Steps
                  </span>
                  <span className="font-mono text-xs text-muted-foreground">
                    {cnnModule.category}
                  </span>
                </div>
                <h3 className="mt-4 text-2xl font-semibold text-foreground">{cnnModule.title}</h3>
                <p className="mt-1 font-mono text-xs text-cyan">{cnnModule.subtitle}</p>
                <p className="mt-3 text-sm leading-relaxed text-muted-foreground">
                  {cnnModule.description}
                </p>
                <div className="mt-5 flex flex-wrap gap-2">
                  {cnnModule.topics.map((topic) => (
                    <span
                      key={topic}
                      className="rounded border border-border bg-background/60 px-2 py-0.5 font-mono text-xs text-muted-foreground"
                    >
                      {topic}
                    </span>
                  ))}
                </div>
              </div>
              <div className="mt-6 flex items-center justify-between border-t border-border/70 pt-4">
                <span className="font-mono text-xs text-muted-foreground">
                  ~{cnnModule.durationMinutes} min · Local Math + Optional PyTorch API
                </span>
                <Link
                  to="/labs/cnn"
                  className="inline-flex items-center gap-1.5 rounded-md bg-primary px-4 py-2 text-sm font-semibold text-primary-foreground transition-opacity hover:opacity-90"
                >
                  Launch Laboratory
                  <ArrowRight className="h-4 w-4" />
                </Link>
              </div>
            </div>
          )}

          <div className="grid gap-3 sm:grid-cols-2 lg:col-span-5 lg:grid-cols-1">
            {upcomingModules.map((mod) => (
              <div
                key={mod.id}
                className="flex items-start justify-between gap-3 rounded-xl border border-border/80 bg-card/70 p-4"
              >
                <div>
                  <h3 className="text-sm font-semibold text-foreground">{mod.title}</h3>
                  <p className="mt-1 text-xs text-muted-foreground">{mod.subtitle}</p>
                </div>
                <span className="inline-flex shrink-0 items-center gap-1 rounded border border-border px-2 py-0.5 font-mono text-[11px] text-muted-foreground">
                  <Lock className="h-3 w-3" />
                  Soon
                </span>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section id="how-it-works" className="border-y border-border/80 bg-card/40">
        <div className="mx-auto max-w-7xl px-4 py-16 sm:px-6 lg:py-20">
          <h2 className="text-2xl font-semibold text-foreground sm:text-3xl">How It Works</h2>
          <p className="mt-2 max-w-2xl text-sm text-muted-foreground">
            NeuralLab strictly separates deterministic educational math in your browser from trained
            PyTorch model inference on an external FastAPI service.
          </p>
          <div className="mt-8 grid gap-6 md:grid-cols-3">
            <div className="rounded-xl border border-border bg-background/70 p-5">
              <Calculator className="h-5 w-5 text-cyan" />
              <h3 className="mt-3 text-base font-semibold text-foreground">
                1. Deterministic Local Math
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
                Grayscale conversion, 3×3 cross-correlation, flipped true convolution, ReLU, and
                2×2 max pooling execute with exact floating-point math right in the browser.
              </p>
            </div>
            <div className="rounded-xl border border-border bg-background/70 p-5">
              <Layers className="h-5 w-5 text-primary" />
              <h3 className="mt-3 text-base font-semibold text-foreground">
                2. Cell-Level Inspection
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
                Pause any layer, edit kernel weights, inspect all 9 multiplications and sums for any
                feature map cell, and verify padding and stride output dimensions live.
              </p>
            </div>
            <div className="rounded-xl border border-border bg-background/70 p-5">
              <Server className="h-5 w-5 text-positive" />
              <h3 className="mt-3 text-base font-semibold text-foreground">
                3. Real PyTorch Inference Only
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
                Classification (Rocket, Airplane, Car) calls your external FastAPI + PyTorch server
                with Contract v1 validation. If offline, Demo Mode displays zero fabricated scores.
              </p>
            </div>
          </div>
        </div>
      </section>

      <section className="mx-auto max-w-7xl px-4 py-16 sm:px-6 lg:py-20">
        <div className="grid gap-12 lg:grid-cols-12">
          <div className="lg:col-span-7">
            <h2 className="text-2xl font-semibold text-foreground">Learning Paths</h2>
            <p className="mt-2 text-sm text-muted-foreground">
              Structured tracks designed to connect low-level linear algebra to full ML systems.
            </p>
            <div className="mt-6 space-y-4">
              {LEARNING_PATHS.map((path) => (
                <div
                  key={path.id}
                  className="rounded-xl border border-border bg-card/70 p-5 transition-colors hover:border-primary/40"
                >
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="text-base font-semibold text-foreground">{path.title}</h3>
                    <span className="font-mono text-xs text-cyan">{path.level}</span>
                  </div>
                  <p className="mt-1.5 text-sm text-muted-foreground">{path.summary}</p>
                  <p className="mt-3 font-mono text-xs text-muted-foreground">
                    {path.moduleIds.length} modules in track
                  </p>
                </div>
              ))}
            </div>
          </div>

          <div className="lg:col-span-5">
            <h2 className="text-2xl font-semibold text-foreground">Technical Topics</h2>
            <p className="mt-2 text-sm text-muted-foreground">
              Core computer science and machine learning domains covered by the platform.
            </p>
            <div className="mt-6 grid gap-3">
              {TOPIC_CATEGORIES.map((cat) => (
                <div key={cat.name} className="rounded-xl border border-border bg-card/60 p-4">
                  <div className="flex items-center justify-between">
                    <span className="flex items-center gap-2 text-sm font-semibold text-foreground">
                      <Cpu className="h-4 w-4 text-primary" />
                      {cat.name}
                    </span>
                    <span className="font-mono text-xs text-muted-foreground">
                      {cat.count} labs
                    </span>
                  </div>
                  <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">
                    {cat.focus}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
