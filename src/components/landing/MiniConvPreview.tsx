import { useEffect, useState } from "react";

const SAMPLE_INPUT: readonly (readonly number[])[] = [
  [12, 18, 210, 215, 22],
  [15, 24, 224, 218, 19],
  [14, 20, 230, 225, 25],
  [16, 22, 220, 212, 20],
  [11, 19, 208, 205, 18],
];

const SOBEL_X: readonly (readonly number[])[] = [
  [-1, 0, 1],
  [-2, 0, 2],
  [-1, 0, 1],
];

function computeCrossCorrelation3x3(row: number, col: number): number {
  let sum = 0;
  for (let kr = 0; kr < 3; kr++) {
    for (let kc = 0; kc < 3; kc++) {
      const pix = SAMPLE_INPUT[row + kr]?.[col + kc] ?? 0;
      const w = SOBEL_X[kr]?.[kc] ?? 0;
      sum += pix * w;
    }
  }
  return sum;
}

export function MiniConvPreview() {
  const [step, setStep] = useState(0);

  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const id = window.setInterval(() => {
      setStep((s) => (s + 1) % 9);
    }, 1100);
    return () => window.clearInterval(id);
  }, []);

  const outRow = Math.floor(step / 3);
  const outCol = step % 3;
  const currentVal = computeCrossCorrelation3x3(outRow, outCol);

  return (
    <div className="lab-panel rounded-xl p-4 sm:p-5">
      <div className="mb-3 flex items-center justify-between gap-2">
        <span className="font-mono text-xs uppercase tracking-wider text-cyan">
          Live 3×3 Cross-Correlation
        </span>
        <span className="font-mono text-xs text-muted-foreground">
          Sobel X · Pos ({outRow}, {outCol})
        </span>
      </div>

      <div className="grid grid-cols-1 items-center gap-4 sm:grid-cols-[1fr_auto_auto]">
        <div>
          <p className="mb-1.5 font-mono text-[11px] text-muted-foreground">Input 5×5 (grayscale)</p>
          <div className="grid grid-cols-5 gap-1">
            {SAMPLE_INPUT.map((r, rIdx) =>
              r.map((val, cIdx) => {
                const inWindow =
                  rIdx >= outRow && rIdx < outRow + 3 && cIdx >= outCol && cIdx < outCol + 3;
                return (
                  <div
                    key={`${rIdx}-${cIdx}`}
                    className={`flex h-9 items-center justify-center rounded font-mono text-[11px] tabular-nums transition-colors ${
                      inWindow
                        ? "border border-cyan bg-primary/25 text-foreground"
                        : "border border-border/60 bg-secondary/40 text-muted-foreground"
                    }`}
                  >
                    {val}
                  </div>
                );
              }),
            )}
          </div>
        </div>

        <div className="hidden text-center font-mono text-sm text-muted-foreground sm:block">→</div>

        <div>
          <p className="mb-1.5 font-mono text-[11px] text-muted-foreground">Feature Map 3×3</p>
          <div className="grid grid-cols-3 gap-1">
            {[0, 1, 2].map((rIdx) =>
              [0, 1, 2].map((cIdx) => {
                const val = computeCrossCorrelation3x3(rIdx, cIdx);
                const active = rIdx === outRow && cIdx === outCol;
                return (
                  <button
                    key={`${rIdx}-${cIdx}`}
                    type="button"
                    onClick={() => setStep(rIdx * 3 + cIdx)}
                    className={`flex h-9 w-full min-w-12 items-center justify-center rounded font-mono text-[11px] tabular-nums transition-colors sm:w-12 ${
                      active
                        ? "border border-cyan bg-cyan/20 font-semibold text-cyan"
                        : "border border-border/60 bg-background/60 text-muted-foreground hover:border-primary/50"
                    }`}
                  >
                    {val}
                  </button>
                );
              }),
            )}
          </div>
        </div>
      </div>

      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-border/70 pt-2.5 font-mono text-xs">
        <span className="text-muted-foreground">Real dot product at ({outRow},{outCol}):</span>
        <span className={currentVal >= 0 ? "text-cyan" : "text-negative"}>
          Σ(patch · K) = {currentVal}
        </span>
      </div>
    </div>
  );
}