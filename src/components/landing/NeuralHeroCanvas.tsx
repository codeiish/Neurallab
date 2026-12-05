import { useEffect, useRef } from "react";

interface NodePoint {
  x: number;
  y: number;
  vx: number;
  vy: number;
  layer: number;
}

export function NeuralHeroCanvas() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let rafId = 0;
    let width = 0;
    let height = 0;
    const nodes: NodePoint[] = [];

    const init = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = Math.max(rect.width, 320);
      height = Math.max(rect.height, 360);
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      nodes.length = 0;
      const layers = [4, 6, 6, 5, 3];
      layers.forEach((count, lIdx) => {
        const lx = (width * (lIdx + 0.7)) / (layers.length + 0.4);
        for (let i = 0; i < count; i++) {
          const ly = (height * (i + 1)) / (count + 1);
          const seed = (lIdx * 13 + i * 7) % 11;
          nodes.push({
            x: lx + (seed - 5) * 3.5,
            y: ly + ((seed * 3) % 7 - 3) * 4,
            vx: (seed % 2 === 0 ? 1 : -1) * 0.08,
            vy: (i % 2 === 0 ? 1 : -1) * 0.09,
            layer: lIdx,
          });
        }
      });
    };

    init();
    window.addEventListener("resize", init);

    const draw = (time: number) => {
      ctx.clearRect(0, 0, width, height);
      const t = time * 0.0007;

      for (const a of nodes) {
        for (const b of nodes) {
          if (b.layer !== a.layer + 1) continue;
          const dist = Math.hypot(b.x - a.x, b.y - a.y);
          if (dist > width * 0.38) continue;
          ctx.strokeStyle = "rgba(88, 166, 255, 0.11)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();

          if (!reducedMotion && (a.layer + Math.round(a.y)) % 3 === 0) {
            const p = (t + a.layer * 0.27 + (a.y % 100) * 0.005) % 1;
            const px = a.x + (b.x - a.x) * p;
            const py = a.y + (b.y - a.y) * p;
            ctx.fillStyle = "rgba(76, 219, 232, 0.55)";
            ctx.beginPath();
            ctx.arc(px, py, 1.8, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }

      for (const n of nodes) {
        if (!reducedMotion) {
          n.x += n.vx * Math.sin(t * 2 + n.layer);
          n.y += n.vy * Math.cos(t * 1.6 + n.layer);
        }
        ctx.fillStyle = n.layer % 2 === 0 ? "rgba(79, 156, 255, 0.72)" : "rgba(76, 219, 232, 0.72)";
        ctx.beginPath();
        ctx.arc(n.x, n.y, 3, 0, Math.PI * 2);
        ctx.fill();
      }

      if (!reducedMotion) {
        rafId = requestAnimationFrame(draw);
      }
    };

    draw(0);
    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", init);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 h-full w-full opacity-55"
    />
  );
}