import { createFileRoute, Link } from "@tanstack/react-router";
import { ArrowRight, Clock, Layers, Lock } from "lucide-react";
import { LEARNING_MODULES } from "@/modules/registry";

export const Route = createFileRoute("/labs/")({
  head: () => ({
    meta: [
      { title: "Learning Labs — NeuralLab" },
      {
        name: "description",
        content:
          "Launch interactive AI laboratories starting with the CNN Visualizer, plus upcoming modules across deep learning and AI systems.",
      },
      { property: "og:title", content: "Learning Labs — NeuralLab" },
      {
        property: "og:description",
        content:
          "Explore the CNN Visualizer and upcoming interactive AI architecture laboratories.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: LabsDashboard,
});

function LabsDashboard() {
  const activeModules = LEARNING_MODULES.filter((m) => m.status === "available");
  const upcomingModules = LEARNING_MODULES.filter((m) => m.status === "coming-soon");

  return (
    <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 lg:py-16">
      <div className="border-b border-border/80 pb-8">
        <p className="font-mono text-xs uppercase tracking-[0.16em] text-cyan">
          Interactive Curriculum
        </p>
        <h1 className="mt-2 text-3xl font-bold tracking-tight text-foreground sm:text-4xl">
          Learning Labs
        </h1>
        <p className="mt-3 max-w-2xl text-sm leading-relaxed text-muted-foreground sm:text-base">
          Each laboratory executes real mathematical operations with step-by-step inspection. Future
          modules are listed transparently as coming soon with no simulated placeholders.
        </p>
      </div>

      <section className="mt-10">
        <h2 className="font-mono text-xs uppercase tracking-wider text-positive">
          Available Now ({activeModules.length})
        </h2>
        <div className="mt-4 grid gap-6">
          {activeModules.map((mod) => (
            <div
              key={mod.id}
              className="lab-panel lab-glow flex flex-col justify-between gap-6 rounded-xl p-6 lg:flex-row lg:items-center"
            >
              <div className="max-w-3xl">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="rounded-full border border-positive/40 bg-positive/10 px-2.5 py-0.5 font-mono text-xs text-positive">
                    Interactive Lab
                  </span>
                  <span className="font-mono text-xs text-muted-foreground">{mod.category}</span>
                  <span className="font-mono text-xs text-muted-foreground">·</span>
                  <span className="font-mono text-xs text-muted-foreground">{mod.difficulty}</span>
                </div>
                <h3 className="mt-3 text-2xl font-semibold text-foreground">
                  {mod.title} — {mod.subtitle}
                </h3>
                <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
                  {mod.description}
                </p>
                <div className="mt-4 flex flex-wrap gap-2">
                  {mod.topics.map((topic) => (
                    <span
                      key={topic}
                      className="rounded border border-border bg-background/70 px-2 py-0.5 font-mono text-xs text-muted-foreground"
                    >
                      {topic}
                    </span>
                  ))}
                </div>
              </div>
              <div className="flex shrink-0 flex-col items-start gap-3 lg:items-end">
                <div className="flex items-center gap-4 font-mono text-xs text-muted-foreground">
                  <span className="inline-flex items-center gap-1">
                    <Layers className="h-3.5 w-3.5 text-cyan" />
                    {mod.stepsCount} steps
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <Clock className="h-3.5 w-3.5 text-cyan" />
                    {mod.durationMinutes} min
                  </span>
                </div>
                <Link
                  to="/labs/cnn"
                  className="inline-flex items-center gap-2 rounded-lg bg-primary px-5 py-2.5 text-sm font-semibold text-primary-foreground transition-opacity hover:opacity-90"
                >
                  Enter CNN Laboratory
                  <ArrowRight className="h-4 w-4" />
                </Link>
              </div>
            </div>
          ))}
        </div>
      </section>

      <section className="mt-14">
        <h2 className="font-mono text-xs uppercase tracking-wider text-muted-foreground">
          Coming Soon ({upcomingModules.length})
        </h2>
        <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {upcomingModules.map((mod) => (
            <div
              key={mod.id}
              aria-disabled="true"
              className="flex flex-col justify-between rounded-xl border border-border/75 bg-card/55 p-5 opacity-85"
            >
              <div>
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-xs text-muted-foreground">{mod.category}</span>
                  <span className="inline-flex items-center gap-1 rounded-full border border-border bg-background/70 px-2 py-0.5 font-mono text-[11px] text-muted-foreground">
                    <Lock className="h-3 w-3" />
                    Coming Soon
                  </span>
                </div>
                <h3 className="mt-3 text-lg font-semibold text-foreground">{mod.title}</h3>
                <p className="mt-0.5 font-mono text-xs text-cyan/80">{mod.subtitle}</p>
                <p className="mt-2.5 text-xs leading-relaxed text-muted-foreground">
                  {mod.description}
                </p>
              </div>
              <div className="mt-4 flex flex-wrap gap-1.5 border-t border-border/60 pt-3">
                {mod.topics.map((topic) => (
                  <span
                    key={topic}
                    className="rounded border border-border/70 bg-background/50 px-2 py-0.5 font-mono text-[11px] text-muted-foreground"
                  >
                    {topic}
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}