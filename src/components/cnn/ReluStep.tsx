import { useMemo, useState } from 'react';
import { Activity } from 'lucide-react';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { KERNEL_PRESETS } from '@/lib/cnn/kernels';
import { crossCorrelate, relu, tensorStatistics } from '@/lib/cnn/math';
import type { ConvOptions, Matrix } from '@/lib/cnn/types';
import { MatrixView, numberLabel } from './MatrixView';

interface Props {
  input: Matrix;
  activeKernel: Matrix;
  options: ConvOptions;
}

export function ReluStep({ input, activeKernel, options }: Props) {
  const [source, setSource] = useState('active');
  const [selected, setSelected] = useState({ row: 0, col: 0 });

  const { preRelu, postRelu, stats, zeroedCount, positiveCount, totalCount } = useMemo(() => {
    const kernel = source === 'active' ? activeKernel : (KERNEL_PRESETS.find(k => k.id === source)?.matrix ?? activeKernel);
    const pre = crossCorrelate(input, kernel, options);
    const post = relu(pre);
    const s = tensorStatistics(pre);
    let zeroed = 0, positive = 0;
    for (const r of pre) for (const v of r) {
      if (v < 0) zeroed++;
      else if (v > 0) positive++;
    }
    return { preRelu: pre, postRelu: post, stats: s, zeroedCount: zeroed, positiveCount: positive, totalCount: s.count };
  }, [input, activeKernel, options, source]);

  const row = Math.min(selected.row, stats.shape.rows - 1);
  const col = Math.min(selected.col, stats.shape.cols - 1);
  const xVal = preRelu[row]?.[col] ?? 0;
  const yVal = postRelu[row]?.[col] ?? 0;
  const domain = Math.max(Math.abs(stats.min), Math.abs(stats.max), 1);
  const zeroedPct = totalCount > 0 ? ((zeroedCount / totalCount) * 100).toFixed(1) : '0.0';

  // Map domain [-domain, +domain] -> SVG x [36, 284], y [0, domain] -> SVG y [132, 24]
  const mapX = (x: number) => 160 + (x / domain) * 124;
  const mapY = (y: number) => 132 - (y / domain) * 108;
  const ptX = mapX(xVal);
  const ptY = mapY(yVal);

  return (
    <section className="space-y-6" aria-label="Step 4: ReLU activation">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-border pb-4">
        <div>
          <p className="flex items-center gap-2 text-xs font-mono text-cyan"><Activity className="size-4" />STEP 4 · RELU NON-LINEARITY</p>
          <h2 className="mt-1 text-xl font-semibold">Rectified Linear Unit · ReLU(x) = max(0, x)</h2>
          <p className="mt-1 text-sm text-muted-foreground">Every negative activation is clamped to zero while positive responses pass through unchanged, introducing non-linearity.</p>
        </div>
        <div className="w-full sm:w-48">
          <label className="mb-1.5 block text-xs text-muted-foreground">Feature map source</label>
          <Select value={source} onValueChange={setSource}>
            <SelectTrigger aria-label="ReLU feature map source"><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="active">Active lab kernel</SelectItem>
              {KERNEL_PRESETS.map(k => <SelectItem key={k.id} value={k.id}>{k.name}</SelectItem>)}
            </SelectContent>
          </Select>
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-[340px_minmax(0,1fr)]">
        <div className="min-w-0 rounded-lg border border-border bg-card p-4">
          <div className="flex items-center justify-between text-xs font-mono">
            <span className="text-muted-foreground">Transfer curve</span>
            <span className="text-cyan">domain ±{numberLabel(domain)}</span>
          </div>
          <svg viewBox="0 0 320 170" className="mt-3 w-full" role="img" aria-label={`ReLU curve with selected input ${numberLabel(xVal)} mapped to ${numberLabel(yVal)}`}>
            <rect x="36" y="24" width="124" height="108" fill="var(--negative)" fillOpacity="0.08" />
            <rect x="160" y="24" width="124" height="108" fill="var(--cyan)" fillOpacity="0.06" />
            <line x1="36" y1="132" x2="288" y2="132" stroke="var(--border)" strokeWidth="1" />
            <line x1="160" y1="18" x2="160" y2="144" stroke="var(--border)" strokeWidth="1" />
            <polyline points="36,132 160,132" fill="none" stroke="var(--negative)" strokeWidth="2.5" />
            <polyline points="160,132 284,24" fill="none" stroke="var(--cyan)" strokeWidth="2.5" />
            <line x1={ptX} y1="132" x2={ptX} y2={ptY} stroke="var(--warning)" strokeDasharray="3 3" strokeWidth="1.2" />
            <line x1="160" y1={ptY} x2={ptX} y2={ptY} stroke="var(--warning)" strokeDasharray="3 3" strokeWidth="1.2" />
            <circle cx={ptX} cy={ptY} r="5" fill="var(--warning)" stroke="var(--background)" strokeWidth="2" />
            <text x="40" y="150" fill="var(--negative)" fontSize="10" fontFamily="var(--font-mono)">x &lt; 0 → 0</text>
            <text x="218" y="150" fill="var(--cyan)" fontSize="10" fontFamily="var(--font-mono)">x ≥ 0 → x</text>
            <text x="165" y="22" fill="var(--muted-foreground)" fontSize="10" fontFamily="var(--font-mono)">ReLU(x)</text>
            <text x="155" y="162" fill="var(--muted-foreground)" fontSize="10" fontFamily="var(--font-mono)">0</text>
          </svg>
          <div className="mt-3 rounded border border-border bg-background p-3 font-mono text-xs" data-testid="relu-cell-equation">
            <div className="flex justify-between text-muted-foreground">
              <span>Selected cell ({row}, {col})</span>
              <span className={xVal < 0 ? 'text-negative' : 'text-positive'}>{xVal < 0 ? 'Zeroed' : xVal > 0 ? 'Retained' : 'Already zero'}</span>
            </div>
            <p className="mt-1.5 text-sm text-foreground">
              max(0, <span className={xVal < 0 ? 'text-negative' : 'text-cyan'}>{numberLabel(xVal)}</span>) = <strong className="text-cyan">{numberLabel(yVal)}</strong>
            </p>
          </div>
          <dl className="mt-3 grid grid-cols-3 gap-2 border-t border-border pt-3 text-xs font-mono">
            <div><dt className="text-muted-foreground">zeroed</dt><dd className="text-negative" data-testid="relu-zeroed-count">{zeroedCount} ({zeroedPct}%)</dd></div>
            <div><dt className="text-muted-foreground">positive</dt><dd className="text-cyan">{positiveCount}</dd></div>
            <div><dt className="text-muted-foreground">total</dt><dd>{totalCount}</dd></div>
          </dl>
        </div>

        <div className="min-w-0 space-y-3">
          <div className="flex flex-wrap items-center gap-4 text-xs font-mono text-muted-foreground">
            <span className="flex items-center gap-2"><span className="size-3 rounded-sm border border-negative bg-negative/25" />outlined zero in output = originally negative</span>
            <span>click any cell on either side to compare</span>
          </div>
          <div className="grid gap-4 sm:grid-cols-2">
            <MatrixView title="Pre-ReLU (signed)" matrix={preRelu} selected={{ row, col }} onSelect={(r, c) => setSelected({ row: r, col: c })} />
            <MatrixView title="Post-ReLU (non-negative)" matrix={postRelu} highlightNegativeMask={preRelu} selected={{ row, col }} onSelect={(r, c) => setSelected({ row: r, col: c })} />
          </div>
        </div>
      </div>
    </section>
  );
}