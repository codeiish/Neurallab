import { useMemo, useState } from 'react';
import { Layers } from 'lucide-react';
import { KERNEL_PRESETS } from '@/lib/cnn/kernels';
import { crossCorrelate, inspectCell, relu, tensorStatistics } from '@/lib/cnn/math';
import type { ConvOptions, Matrix } from '@/lib/cnn/types';
import { MatrixView, numberLabel } from './MatrixView';

interface Props {
  input: Matrix;
  options: ConvOptions;
}

export function FeatureMapsStep({ input, options }: Props) {
  const [activeId, setActiveId] = useState(KERNEL_PRESETS[0]?.id ?? 'sobel-x');
  const [selected, setSelected] = useState({ row: 0, col: 0 });

  const maps = useMemo(() => {
    return KERNEL_PRESETS.map(preset => {
      const output = crossCorrelate(input, preset.matrix, options);
      const activated = relu(output);
      const stats = tensorStatistics(output);
      return { preset, output, activated, stats };
    });
  }, [input, options]);

  const active = maps.find(m => m.preset.id === activeId) ?? maps[0];
  const maxRow = (active?.stats.shape.rows ?? 1) - 1;
  const maxCol = (active?.stats.shape.cols ?? 1) - 1;
  const row = Math.min(selected.row, Math.max(0, maxRow));
  const col = Math.min(selected.col, Math.max(0, maxCol));

  const inspection = useMemo(() => {
    if (!active) return null;
    return inspectCell(input, active.preset.matrix, row, col, options);
  }, [input, active, row, col, options]);

  const reluValue = inspection ? Math.max(0, inspection.sum) : 0;

  return (
    <section className="space-y-6" aria-label="Step 3: Feature maps">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-border pb-4">
        <div>
          <p className="flex items-center gap-2 text-xs font-mono text-cyan"><Layers className="size-4" />STEP 3 · MULTI-FILTER FEATURE MAPS</p>
          <h2 className="mt-1 text-xl font-semibold">Independent Filter Responses</h2>
          <p className="mt-1 text-sm text-muted-foreground">All {maps.length} convolution filters run live on your current image. Click any cell in any heatmap to inspect its exact dot-product breakdown.</p>
        </div>
        <div className="text-xs font-mono text-muted-foreground">
          {options.operation === 'convolution' ? 'True convolution (180° flip)' : 'CNN cross-correlation'} · {options.padding ?? 'valid'} · stride {options.stride ?? 1}
        </div>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {maps.map(({ preset, output }) => {
          const isSelected = preset.id === active?.preset.id;
          return (
            <div key={preset.id} className="min-w-0 space-y-2">
              <MatrixView
                title={preset.name}
                matrix={output}
                compact
                active={isSelected}
                {...(isSelected ? { selected: { row, col } } : {})}
                onSelect={(r, c) => { setActiveId(preset.id); setSelected({ row: r, col: c }); }}
              />
              <div className="flex items-center justify-between gap-2 rounded border border-border bg-card/60 px-3 py-2 text-xs font-mono">
                <span className="shrink-0 text-muted-foreground">3×3 kernel</span>
                <span className="min-w-0 truncate text-foreground" title={preset.matrix.map(r => `[${r.map(numberLabel).join(', ')}]`).join(' ')}>
                  {preset.matrix.map(r => `[${r.map(v => Number(v.toFixed(2))).join(',')}]`).join(' ')}
                </span>
              </div>
            </div>
          );
        })}
      </div>

      {active && inspection && (
        <div className="rounded-lg border border-border bg-card p-5" data-testid="feature-map-inspector">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border pb-4">
            <div>
              <h3 className="text-base font-semibold">
                Cell Calculation · <span className="text-cyan">{active.preset.name}</span> <span className="font-mono text-sm text-muted-foreground">({row}, {col})</span>
              </h3>
              <p className="mt-1 text-xs text-muted-foreground">
                Shared numerical evaluator · {options.operation === 'convolution' ? 'Kernel rotated 180°' : 'Kernel applied without flipping'}
              </p>
            </div>
            <div className="flex flex-wrap gap-4 font-mono text-sm">
              <div><span className="text-muted-foreground">Σ = </span><strong className="text-cyan" data-testid="fm-cell-sum">{numberLabel(inspection.sum)}</strong></div>
              <div><span className="text-muted-foreground">ReLU(Σ) = </span><strong className={reluValue === 0 && inspection.sum < 0 ? 'text-negative' : 'text-positive'}>{numberLabel(reluValue)}</strong></div>
            </div>
          </div>

          <div className="mt-4 grid gap-6 sm:grid-cols-2 lg:grid-cols-[220px_220px_minmax(0,1fr)]">
            <div className="min-w-0">
              <p className="mb-2 text-xs font-mono text-muted-foreground">3×3 Input patch</p>
              <div className="grid grid-cols-3 gap-1.5 font-mono text-xs">
                {inspection.terms.map((t, i) => (
                  <div key={i} className={`rounded border p-2 text-center ${t.padded ? 'border-dashed border-border bg-muted/40 text-muted-foreground' : 'border-border bg-background text-foreground'}`}>
                    <div>{numberLabel(t.input)}</div>
                    <div className="mt-0.5 text-[10px] text-muted-foreground">{t.padded ? 'pad' : `${t.inputRow},${t.inputCol}`}</div>
                  </div>
                ))}
              </div>
            </div>

            <div className="min-w-0">
              <p className="mb-2 text-xs font-mono text-muted-foreground">Effective 3×3 kernel</p>
              <div className="grid grid-cols-3 gap-1.5 font-mono text-xs">
                {inspection.terms.map((t, i) => (
                  <div key={i} className={`rounded border border-border bg-background p-2 text-center ${t.weight < 0 ? 'text-negative' : t.weight > 0 ? 'text-cyan' : 'text-muted-foreground'}`}>
                    <div>{numberLabel(t.weight)}</div>
                    <div className="mt-0.5 text-[10px] text-muted-foreground">w[{t.kernelRow},{t.kernelCol}]</div>
                  </div>
                ))}
              </div>
            </div>

            <div className="min-w-0 overflow-x-auto sm:col-span-2 lg:col-span-1">
              <p className="mb-2 text-xs font-mono text-muted-foreground">9 Element-wise products & running sum</p>
              <table className="w-full text-left text-xs font-mono tabular-nums">
                <thead className="text-muted-foreground">
                  <tr><th className="py-1.5">Input</th><th>Pixel</th><th>Weight</th><th>Product</th><th>Σ so far</th></tr>
                </thead>
                <tbody>
                  {inspection.terms.map((t, i) => (
                    <tr key={i} className="border-t border-border">
                      <td className="py-1.5 text-muted-foreground">{t.padded ? `pad (${t.inputRow},${t.inputCol})` : `(${t.inputRow},${t.inputCol})`}</td>
                      <td>{numberLabel(t.input)}</td>
                      <td className={t.weight < 0 ? 'text-negative' : t.weight > 0 ? 'text-cyan' : 'text-muted-foreground'}>{numberLabel(t.weight)}</td>
                      <td>{numberLabel(t.product)}</td>
                      <td className="text-foreground">{numberLabel(t.runningSum)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}