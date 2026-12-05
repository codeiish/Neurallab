import { useEffect, useRef, useState } from 'react';
import { Minus, Plus } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip';
import { tensorStatistics } from '@/lib/cnn/math';
import type { Matrix } from '@/lib/cnn/types';

export function numberLabel(value: number): string {
  if (value === 0) return '0';
  if (Math.abs(value) < 0.0001 || Math.abs(value) > 9999) return value.toExponential(3);
  return Number(value.toFixed(4)).toString();
}
interface Props {
  title: string; matrix: Matrix; grayscale?: boolean;
  selected?: { row: number; col: number };
  onSelect?: (row: number, col: number) => void;
  region?: { row: number; col: number; rows: number; cols: number };
  activePixel?: { row: number; col: number };
  highlightNegativeMask?: Matrix;
  compact?: boolean;
  active?: boolean;
}
export function MatrixView({ title, matrix, grayscale = false, selected, onSelect, region, activePixel, highlightNegativeMask, compact = false, active = false }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [zoom, setZoom] = useState(1);
  const [cursor, setCursor] = useState({ row: 0, col: 0 });
  const stats = tensorStatistics(matrix);
  const { rows, cols } = stats.shape;
  const row = Math.min(selected?.row ?? cursor.row, rows - 1), col = Math.min(selected?.col ?? cursor.col, cols - 1);
  const cell = Math.max(4, Math.floor((compact ? 176 : 250) / Math.max(rows, cols))) * zoom;
  const scale = Math.max(Math.abs(stats.min), Math.abs(stats.max)) || 1;
  useEffect(() => {
    const node = canvas.current, context = node?.getContext('2d');
    if (!node || !context) return;
    const css = getComputedStyle(node);
    const token = (name: string) => css.getPropertyValue(`--${name}`).trim();
    context.fillStyle = token('background'); context.fillRect(0, 0, node.width, node.height);
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const value = matrix[r]?.[c];
      if (value === undefined) continue;
      context.globalAlpha = 1; context.fillStyle = token('muted');
      context.fillRect(c * cell, r * cell, cell, cell);
      context.fillStyle = token(grayscale ? 'foreground' : value < 0 ? 'negative' : 'cyan');
      context.globalAlpha = grayscale ? value : Math.abs(value) / scale;
      context.fillRect(c * cell + 0.5, r * cell + 0.5, cell - 1, cell - 1);
      context.globalAlpha = 1;
      const masked = highlightNegativeMask?.[r]?.[c];
      if (masked !== undefined && masked < 0 && value === 0) {
        context.fillStyle = token('negative');
        context.globalAlpha = 0.22;
        context.fillRect(c * cell + 0.5, r * cell + 0.5, cell - 1, cell - 1);
        context.globalAlpha = 0.75;
        context.strokeStyle = token('negative');
        context.lineWidth = 1;
        context.strokeRect(c * cell + 1, r * cell + 1, cell - 2, cell - 2);
        context.globalAlpha = 1;
      }
      if (region && r >= region.row && r < region.row + region.rows && c >= region.col && c < region.col + region.cols) {
        context.strokeStyle = token('primary'); context.lineWidth = 1.5;
        context.strokeRect(c * cell + 1, r * cell + 1, cell - 2, cell - 2);
      }
      if (cell >= 38) {
        const bright = grayscale ? value > 0.55 : Math.abs(value) / scale > 0.65;
        context.fillStyle = token(bright ? 'background' : 'foreground'); context.font = '10px monospace'; context.textAlign = 'center'; context.textBaseline = 'middle';
        context.fillText(numberLabel(value), c * cell + cell / 2, r * cell + cell / 2, cell - 4);
      }
    }
    const marker = activePixel ?? { row, col };
    if (marker.row >= 0 && marker.col >= 0 && marker.row < rows && marker.col < cols) {
      context.strokeStyle = token('warning'); context.lineWidth = 2;
      context.strokeRect(marker.col * cell + 1, marker.row * cell + 1, cell - 2, cell - 2);
    }
  }, [matrix, rows, cols, cell, grayscale, scale, row, col, region, activePixel, highlightNegativeMask]);
  function pick(r: number, c: number) { setCursor({ row: r, col: c }); onSelect?.(r, c); }
  const value = matrix[row]?.[col] ?? 0;
  return (
    <section className={`min-w-0 border rounded-lg bg-card p-4 transition-colors ${active ? 'border-cyan lab-glow' : 'border-border'}`} aria-label={title}>
      <div className="flex items-center justify-between gap-2">
        <h2 className="text-sm font-semibold">{title}</h2>
        <span className="font-mono text-xs text-cyan">{rows} × {cols}</span>
      </div>
      <div className="my-3 flex items-center justify-between gap-2">
        <span className="text-xs text-muted-foreground font-mono">{rows * cols} values</span>
        <div className="flex items-center gap-1">
          <Tooltip><TooltipTrigger asChild><Button variant="ghost" size="icon" className="h-7 w-7" aria-label={`Zoom out ${title}`} disabled={zoom === 1} onClick={() => setZoom(z => z / 2)}><Minus /></Button></TooltipTrigger><TooltipContent>Zoom out</TooltipContent></Tooltip>
          <span className="text-xs font-mono w-8 text-center">{zoom}×</span>
          <Tooltip><TooltipTrigger asChild><Button variant="ghost" size="icon" className="h-7 w-7" aria-label={`Zoom in ${title}`} disabled={zoom === 4} onClick={() => setZoom(z => z * 2)}><Plus /></Button></TooltipTrigger><TooltipContent>Zoom in</TooltipContent></Tooltip>
        </div>
      </div>
      <div className={`${compact ? 'h-48' : 'h-64'} max-w-full overflow-auto bg-background rounded border border-border p-1`}>
        <canvas ref={canvas} width={cols * cell} height={rows * cell} className="block cursor-crosshair focus-visible:outline-2 focus-visible:outline-primary" tabIndex={0}
          aria-label={`${title} matrix. Selected cell (${row}, ${col}), value ${numberLabel(value)}`}
          onClick={event => {
            const rect = event.currentTarget.getBoundingClientRect();
            pick(Math.min(rows - 1, Math.max(0, Math.floor((event.clientY - rect.top) / cell))), Math.min(cols - 1, Math.max(0, Math.floor((event.clientX - rect.left) / cell))));
          }}
          onKeyDown={event => {
            if (!['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(event.key)) return;
            event.preventDefault();
            pick(Math.max(0, Math.min(rows - 1, row + (event.key === 'ArrowDown' ? 1 : event.key === 'ArrowUp' ? -1 : 0))), Math.max(0, Math.min(cols - 1, col + (event.key === 'ArrowRight' ? 1 : event.key === 'ArrowLeft' ? -1 : 0))));
          }} />
      </div>
      <div className="mt-3 flex justify-between gap-2 font-mono text-xs" aria-live="polite"><span className="text-muted-foreground">({row}, {col})</span><span>{numberLabel(value)}</span></div>
      <dl className="mt-3 grid grid-cols-3 gap-2 border-t border-border pt-3 text-xs font-mono">
        <div><dt className="text-muted-foreground">min</dt><dd>{numberLabel(stats.min)}</dd></div>
        <div><dt className="text-muted-foreground">max</dt><dd>{numberLabel(stats.max)}</dd></div>
        <div><dt className="text-muted-foreground">mean</dt><dd>{numberLabel(stats.mean)}</dd></div>
      </dl>
    </section>
  );
}
