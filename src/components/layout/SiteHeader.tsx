import { Link, useRouterState } from "@tanstack/react-router";
import { FlaskConical, Menu, X } from "lucide-react";
import { useState } from "react";
import { useBackendStatus, type BackendStatus } from "@/hooks/useBackendStatus";

export function SiteHeader() {
  const [open, setOpen] = useState(false);
  const pathname = useRouterState({ select: (s) => s.location.pathname });
  const { status } = useBackendStatus();
  const statusLabel: Record<BackendStatus, string> = {
    unconfigured: "Demo Mode · Local Math",
    checking: "Checking Model…",
    live: "Live Inference",
    degraded: "Model Unavailable",
    offline: "Demo Mode · API Offline",
    invalid: "API Contract Error",
  };
  const statusClass =
    status === "live"
      ? "border-positive/40 bg-positive/10 text-positive"
      : status === "invalid"
        ? "border-negative/40 bg-negative/10 text-negative"
        : status === "checking"
          ? "border-border bg-muted text-muted-foreground"
          : "border-warning/35 bg-warning/10 text-warning";
  const dotClass =
    status === "live"
      ? "bg-positive"
      : status === "invalid"
        ? "bg-negative"
        : status === "checking"
          ? "bg-muted-foreground"
          : "bg-warning";

  const navLinkClass = (active: boolean) =>
    `whitespace-nowrap rounded-md px-3 py-1.5 text-sm font-medium transition-colors ${
      active
        ? "bg-secondary text-foreground"
        : "text-muted-foreground hover:bg-secondary/60 hover:text-foreground"
    }`;

  return (
    <header className="sticky top-0 z-40 border-b border-border/80 bg-background/85 backdrop-blur-md">
      <div className="mx-auto flex h-15 max-w-7xl items-center justify-between px-4 sm:px-6">
        <Link to="/" className="flex shrink-0 items-center gap-2.5 text-foreground">
          <img
            src="/codeiish-logo.jpeg"
            alt="Codeiish"
            className="h-8 w-8 rounded-lg object-cover"
          />
          <span className="font-display text-base font-semibold tracking-tight">Codeiish</span>
        </Link>

        <nav className="hidden items-center gap-1 lg:flex" aria-label="Main navigation">
          <Link to="/" className={navLinkClass(pathname === "/")}>
            Overview
          </Link>
          <Link to="/labs" className={navLinkClass(pathname === "/labs")}>
            Learning Labs
          </Link>
          <Link to="/labs/cnn" className={navLinkClass(pathname === "/labs/cnn")}>
            CNN Laboratory
          </Link>
        </nav>

        <div className="hidden items-center gap-3 lg:flex">
          <span
            data-testid="backend-status-badge"
            className={`inline-flex whitespace-nowrap items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-xs ${statusClass}`}
          >
            <span className={`h-1.5 w-1.5 rounded-full ${dotClass}`} />
            {statusLabel[status]}
          </span>
          <Link
            to="/labs/cnn"
            className="inline-flex whitespace-nowrap items-center gap-1.5 rounded-md bg-primary px-3.5 py-1.5 text-sm font-medium text-primary-foreground transition-opacity hover:opacity-90"
          >
            <FlaskConical className="h-3.5 w-3.5" />
            Open CNN Lab
          </Link>
        </div>

        <div className="flex items-center gap-2 lg:hidden">
          <span
            className={`hidden whitespace-nowrap items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-xs sm:inline-flex ${statusClass}`}
          >
            <span className={`h-1.5 w-1.5 rounded-full ${dotClass}`} />
            {statusLabel[status]}
          </span>
          <button
            type="button"
            aria-label="Toggle navigation menu"
            onClick={() => setOpen((v) => !v)}
            className="inline-flex h-9 w-9 items-center justify-center rounded-md border border-border text-foreground"
          >
            {open ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          </button>
        </div>
      </div>

      {open && (
        <div className="border-t border-border bg-background px-4 py-3 lg:hidden">
          <div className="flex flex-col gap-1">
            <Link to="/" onClick={() => setOpen(false)} className={navLinkClass(pathname === "/")}>
              Overview
            </Link>
            <Link
              to="/labs"
              onClick={() => setOpen(false)}
              className={navLinkClass(pathname === "/labs")}
            >
              Learning Labs
            </Link>
            <Link
              to="/labs/cnn"
              onClick={() => setOpen(false)}
              className={navLinkClass(pathname === "/labs/cnn")}
            >
              CNN Laboratory
            </Link>
          </div>
          <div className="mt-3 flex items-center justify-between border-t border-border pt-3">
            <span
              className={`inline-flex items-center gap-2 rounded-full border px-2.5 py-1 font-mono text-xs ${statusClass}`}
            >
              <span className={`h-1.5 w-1.5 rounded-full ${dotClass}`} />
              {statusLabel[status]}
            </span>
          </div>
        </div>
      )}
    </header>
  );
}
