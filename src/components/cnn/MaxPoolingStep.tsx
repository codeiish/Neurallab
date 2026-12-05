import { useEffect, useMemo, useState } from 'react';
import { Grid2x2, Pause, Play, RotateCcw, SkipBack, SkipForward } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Switch } from '@/components/ui/switch';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { flatten, inspectMaxPoolCell, maxPool, tensorStatistics } from '@/lib/cnn/math';
import type { Matrix } from '@/lib/cnn/types';
import { MatrixView, numberLabel } from './MatrixView';

interface Props {
  rawOutput: Matrix;
  activatedOutput: Matrix;
  useRelu: boolean;
  onUseReluChange: (value: boolean) => void;
  poolWindow: number;
  onPoolWindowChange: (value: number) => void;
  poolStride: number;
  onPoolStrideChange: (value: number) => void;
}

export function MaxPoolingStep({
  rawOutput, activatedOutput, useRelu, onUseReluChange,
  poolWindow, onPoolWindowChange, poolStride, onPoolStrideChange,
}: Props) {
  const [selected, setSelected] = useState({ row: 0, col: 0 });
  const [playing, setPlaying] = useState(false);
  const poolInput = useRelu ? activatedOutput : rawOutput;
  const inputShape = tensorStatistics(poolInput).shape;

  const result = useMemo(() => {
    try {
      const pooled = maxPool(poolInput, poolWindow, poolStride);
      const outShape = tensorStatistics(pooled).shape;
      const vector = flatten(pooled);
      return { pooled, outShape, vector, error: '' };
    } catch (err) {
      return { pooled: null, outShape: null, vector: null, error: err instanceof Error ? err.message : 'Invalid pooling parameters.' };
    }
  }, [poolInput, poolWindow, poolStride]);

  const outRows = result.outShape?.rows ?? 1;
  const outCols = result.outShape?.cols ?? 1;
  const totalCells = outRows * outCols;
  const row = Math.min(selected.row, outRows - 1);
  const col = Math.min(selected.col, outCols - 1);
  const linearIndex = row * outCols + col;

  useEffect(() => {
    if (!playing || !result.pooled || totalCells <= 1) return;
    const id = window.setInterval(() => {
      setSelected(prev => {
        const idx = (prev.row * outCols + prev.col + 1) % totalCells;
        return { row: Math.floor(idx / outCols), col: idx % outCols };
      });
    }, 650);
    return () => window.clearInterval(id);
  }, [playing, result.pooled, outCols, totalCells]);

  const inspection = useMemo(() => {
    if (!result.pooled) return null;
    return inspectMaxPoolCell(poolInput, row, col, poolWindow, poolStride);
  }, [poolInput, result.pooled, row, col, poolWindow, poolStride]);

  const droppedRows = result.outShape ? inputShape.rows - ((result.outShape.rows - 1) * poolStride + poolWindow) : 0;
  const droppedCols = result.outShape ? inputShape.cols - ((result.outShape.cols - 1) * poolStride + poolWindow) : 0;
  const hasRemainder = droppedRows > 0 || droppedCols > 0;

  function jump(nextIdx: number) {
    const clamped = ((nextIdx % totalCells) + totalCells) % totalCells;
    setSelected({ row: Math.floor(clamped / outCols), col: clamped % outCols });
  }

  return (
    <section className="space-y-6" aria-label="Step 5: Max pooling">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-border pb-4">
        <div>
          <p className="flex items-center gap-2 text-xs font-mono text-cyan"><Grid2x2 className="size-4" />STEP 5 · MAX POOLING DOWNSAMPLING</p>
          <h2 className="mt-1 text-xl font-semibold">Spatial Reduction via Maximum Window Selection</h2>
          <p className="mt-1 text-sm text-muted-foreground">A {poolWindow}×{poolWindow} window slides with stride {poolStride}, keeping only the strongest activation in each patch.</p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2 rounded border border-border bg-card px-3 py-1.5">
            <Switch id="pool-step-relu" checked={useRelu} onCheckedChange={onUseReluChange} />
            <label htmlFor="pool-step-relu" className="text-xs">Use ReLU input</label>
          </div>
          <Select value={String(poolWindow)} onValueChange={v => { setPlaying(false); onPoolWindowChange(Number(v)); }}>
            <SelectTrigger className="w-36" aria-label="Pooling window size"><SelectValue /></SelectTrigger>
            <SelectContent>{[2, 3, 4].map(n => <SelectItem key={n} value={String(n)}>{n}×{n} window</SelectItem>)}</SelectContent>
          </Select>
          <Select value={String(poolStride)} onValueChange={v => { setPlaying(false); onPoolStrideChange(Number(v)); }}>
            <SelectTrigger className="w-28" aria-label="Pooling stride"><SelectValue /></SelectTrigger>
            <SelectContent>{[1, 2, 3, 4].map(n => <SelectItem key={n} value={String(n)}>stride {n}</SelectItem>)}</SelectContent>
          </Select>
        </div>
      </div>

      {result.error ? (
        <div role="alert" className="rounded-lg border border-negative/40 bg-negative/10 p-4 text-sm text-negative">
          Pooling unavailable: {result.error}
        </div>
      ) : result.pooled && result.outShape && inspection ? (
        <>
          <div className="flex flex-wrap items-center justify-between gap-4 rounded-lg border border-border bg-card px-4 py-3">
            <div className="font-mono text-xs space-y-1" data-testid="pool-dimension-formula">
              <p className="flex flex-wrap items-center gap-x-3 gap-y-1 text-foreground">
                <span>Dimensions: <span className="text-muted-foreground">{inputShape.rows}×{inputShape.cols}</span> → <span className="text-cyan">{result.outShape.rows}×{result.outShape.cols}</span></span>
                <span className="text-muted-foreground">O = floor((I − W) / S) + 1</span>
              </p>
              <p className="text-muted-foreground">
                H: floor(({inputShape.rows} − {poolWindow}) / {poolStride}) + 1 = {result.outShape.rows} · W: floor(({inputShape.cols} − {poolWindow}) / {poolStride}) + 1 = {result.outShape.cols}
              </p>
              {hasRemainder && (
                <p className="text-warning" data-testid="pool-floor-notice">
                  Odd/remainder floor rule (PyTorch default): {droppedRows} trailing row(s) and {droppedCols} trailing column(s) discarded.
                </p>
              )}
            </div>
            <div className="flex items-center gap-1.5">
              <Button size="icon" variant="outline" aria-label="Previous pool window" onClick={() => { setPlaying(false); jump(linearIndex - 1); }}><SkipBack className="size-4" /></Button>
              <Button size="sm" variant="outline" aria-label={playing ? 'Pause pooling scan' : 'Play pooling scan'} onClick={() => setPlaying(p => !p)}>
                {playing ? <><Pause className="size-4" />Pause</> : <><Play className="size-4" />Scan</>}
              </Button>
              <Button size="icon" variant="outline" aria-label="Next pool window" onClick={() => { setPlaying(false); jump(linearIndex + 1); }}><SkipForward className="size-4" /></Button>
              <Button size="icon" variant="ghost" aria-label="Reset pool window" onClick={() => { setPlaying(false); setSelected({ row: 0, col: 0 }); }}><RotateCcw className="size-4" /></Button>
            </div>
          </div>

          <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_240px_minmax(0,1fr)]">
            <MatrixView
              title={useRelu ? 'Pool input (Post-ReLU)' : 'Pool input (Raw feature map)'}
              matrix={poolInput}
              region={{ row: row * poolStride, col: col * poolStride, rows: poolWindow, cols: poolWindow }}
              activePixel={{ row: inspection.winnerRow, col: inspection.winnerCol }}
            />

            <div className="min-w-0 rounded-lg border border-border bg-card p-4" data-testid="pool-window-inspector">
              <div className="flex items-center justify-between font-mono text-xs">
                <span className="text-muted-foreground">Window ({row}, {col})</span>
                <span className="text-cyan">{linearIndex + 1}/{totalCells}</span>
              </div>
              <div className="mt-3 grid gap-1.5 font-mono text-xs" style={{ gridTemplateColumns: `repeat(${poolWindow}, minmax(0, 1fr))` }}>
                {inspection.cells.map((c, idx) => (
                  <div key={idx} className={`rounded border p-2 text-center ${c.isMax ? 'border-warning bg-warning/15 text-warning font-semibold' : 'border-border bg-background text-muted-foreground'}`}>
                    <div>{numberLabel(c.value)}</div>
                    <div className="mt-0.5 text-[10px] opacity-80">{c.inputRow},{c.inputCol}</div>
                  </div>
                ))}
              </div>
              <div className="mt-4 border-t border-border pt-3 font-mono text-xs space-y-1">
                <p className="text-muted-foreground">Winner pixel: <span className="text-foreground">({inspection.winnerRow}, {inspection.winnerCol})</span></p>
                <p className="text-muted-foreground">max = <strong className="text-warning" data-testid="pool-max-value">{numberLabel(inspection.maxValue)}</strong></p>
              </div>
              {result.vector && (
                <div className="mt-4 border-t border-border pt-3 font-mono text-xs">
                  <p className="text-muted-foreground">Flatten → [{result.vector.length}]</p>
                  <p className="mt-1 break-words text-[11px] text-foreground">
                    [{result.vector.slice(0, 6).map(numberLabel).join(', ')}{result.vector.length > 6 ? ', …' : ''}]
                  </p>
                </div>
              )}
            </div>

            <MatrixView
              title="Max-pooled output"
              matrix={result.pooled}
              selected={{ row, col }}
              onSelect={(r, c) => { setPlaying(false); setSelected({ row: r, col: c }); }}
            />
          </div>
        </>
      ) : null}
    </section>
  );
}