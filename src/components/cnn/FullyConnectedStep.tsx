import { useEffect, useMemo, useState } from 'react';
import { AlertTriangle, Network, Pause, Play, RotateCcw } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { runIllustrativeNetwork } from '@/lib/cnn/math/fc';
import { numberLabel } from './MatrixView';

interface Props {
  flattenedVector: readonly number[];
}

type SelectedNode = { layer: 'input' | 'hidden' | 'output'; index: number };

export function FullyConnectedStep({ flattenedVector }: Props) {
  const [stage, setStage] = useState<0 | 1 | 2 | 3>(3);
  const [playing, setPlaying] = useState(false);
  const [selected, setSelected] = useState<SelectedNode>({ layer: 'output', index: 0 });

  const net = useMemo(() => runIllustrativeNetwork(flattenedVector), [flattenedVector]);

  useEffect(() => {
    if (!playing) return;
    const reduced = typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced) { setStage(3); setPlaying(false); return; }
    const id = window.setInterval(() => {
      setStage(prev => {
        if (prev >= 3) { setPlaying(false); return 3; }
        return (prev + 1) as 0 | 1 | 2 | 3;
      });
    }, 750);
    return () => window.clearInterval(id);
  }, [playing]);

  function replay() { setStage(0); setPlaying(true); }

  const inX = 95, hidX = 320, outX = 545;
  const yPos = (idx: number, count: number) => 40 + (idx * 240) / Math.max(1, count - 1);

  const selectedDetail = useMemo(() => {
    if (selected.layer === 'input') {
      return {
        title: `Input ${selected.index + 1} (${net.inputLabels[selected.index] ?? ''})`,
        subtitle: 'Grouped mean of your flattened feature vector (normalized to [-1, 1])',
        value: net.inputs[selected.index] ?? 0,
        trace: null,
      };
    }
    if (selected.layer === 'hidden') {
      const n = net.hidden[selected.index];
      return {
        title: `Hidden ${n?.label ?? ''} (ReLU)`,
        subtitle: 'z = Σ(wᵢ · xᵢ) + b, then max(0, z)',
        value: n?.activation ?? 0,
        trace: n ?? null,
      };
    }
    const n = net.outputs[selected.index];
    return {
      title: `Illustrative Output · ${n?.label ?? ''}`,
      subtitle: 'Normalized illustrative activation via softmax(z) — NOT a real class score',
      value: n?.activation ?? 0,
      trace: n ?? null,
    };
  }, [net, selected]);

  return (
    <section className="space-y-6" aria-label="Step 6: Fully connected layer">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-border pb-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <p className="flex items-center gap-2 text-xs font-mono text-cyan"><Network className="size-4" />STEP 6 · FULLY CONNECTED LAYER</p>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-warning/40 bg-warning/10 px-2.5 py-0.5 text-xs font-mono text-warning" data-testid="illustrative-badge">
              <AlertTriangle className="size-3.5" />Illustrative weights · Not a trained model
            </span>
          </div>
          <h2 className="mt-1.5 text-xl font-semibold">Dense Forward Propagation (8 → 6 → 3)</h2>
          <p className="mt-1 text-sm text-muted-foreground">
            Your flattened vector ({net.sourceVectorLength} values) is grouped into 8 inputs and passed through fixed, seeded weights to demonstrate dense matrix multiplication and softmax normalization.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button size="sm" variant="outline" onClick={() => (playing ? setPlaying(false) : replay())}>
            {playing ? <><Pause className="size-4" />Pause</> : <><Play className="size-4" />Animate pass</>}
          </Button>
          <Button size="icon" variant="ghost" aria-label="Replay forward propagation" onClick={replay}><RotateCcw className="size-4" /></Button>
        </div>
      </div>

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_320px]">
        <div className="min-w-0 rounded-lg border border-border bg-card p-4">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs font-mono text-muted-foreground">
            <span>Click or focus any neuron to inspect its weights & equation</span>
            <span>Stage: {['Ready', 'Input active', 'Hidden ReLU', 'Illustrative outputs'][stage]}</span>
          </div>
          <div className="overflow-x-auto">
          <svg viewBox="0 0 660 320" className="h-auto w-full min-w-[440px] sm:min-w-0" role="img" aria-label="Illustrative 8-6-3 fully connected neural network">
            <text x={inX} y="18" textAnchor="middle" fill="var(--muted-foreground)" fontSize="11" fontFamily="var(--font-mono)">Grouped Inputs (8)</text>
            <text x={hidX} y="18" textAnchor="middle" fill="var(--muted-foreground)" fontSize="11" fontFamily="var(--font-mono)">Hidden ReLU (6)</text>
            <text x={outX} y="18" textAnchor="middle" fill="var(--warning)" fontSize="11" fontFamily="var(--font-mono)">Illustrative Outputs (3)</text>

            {net.hidden.map((h, hi) =>
              h.weights.map((w, ii) => {
                const activeEdge = (selected.layer === 'hidden' && selected.index === hi) || (selected.layer === 'input' && selected.index === ii);
                const visible = stage >= 2;
                return (
                  <line key={`ih-${hi}-${ii}`} x1={inX + 16} y1={yPos(ii, net.inputs.length)} x2={hidX - 16} y2={yPos(hi, net.hidden.length)}
                    stroke={w >= 0 ? 'var(--cyan)' : 'var(--negative)'}
                    strokeWidth={activeEdge ? 1.2 + Math.abs(w) * 2.2 : 0.7}
                    strokeOpacity={visible ? (activeEdge ? 0.9 : 0.16) : 0.05} />
                );
              })
            )}
            {net.outputs.map((o, oi) =>
              o.weights.map((w, hi) => {
                const activeEdge = (selected.layer === 'output' && selected.index === oi) || (selected.layer === 'hidden' && selected.index === hi);
                const visible = stage >= 3;
                return (
                  <line key={`ho-${oi}-${hi}`} x1={hidX + 16} y1={yPos(hi, net.hidden.length)} x2={outX - 16} y2={yPos(oi, net.outputs.length)}
                    stroke={w >= 0 ? 'var(--cyan)' : 'var(--negative)'}
                    strokeWidth={activeEdge ? 1.2 + Math.abs(w) * 2.2 : 0.75}
                    strokeOpacity={visible ? (activeEdge ? 0.95 : 0.2) : 0.05} />
                );
              })
            )}

            {net.inputs.map((val, i) => {
              const cy = yPos(i, net.inputs.length);
              const isSel = selected.layer === 'input' && selected.index === i;
              return (
                <g key={`in-${i}`} className="cursor-pointer outline-none" tabIndex={0} role="button" aria-label={`Input neuron ${i + 1}, value ${numberLabel(val)}`}
                  onClick={() => setSelected({ layer: 'input', index: i })}
                  onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); setSelected({ layer: 'input', index: i }); } }}>
                  <circle cx={inX} cy={cy} r={14} fill="var(--background)" stroke={isSel ? 'var(--warning)' : stage >= 1 ? 'var(--primary)' : 'var(--border)'} strokeWidth={isSel ? 2.5 : 1.5} />
                  <text x={inX} y={cy + 3.5} textAnchor="middle" fill="var(--foreground)" fontSize="9.5" fontFamily="var(--font-mono)">{val.toFixed(2)}</text>
                </g>
              );
            })}

            {net.hidden.map((h, i) => {
              const cy = yPos(i, net.hidden.length);
              const isSel = selected.layer === 'hidden' && selected.index === i;
              return (
                <g key={`hid-${i}`} className="cursor-pointer outline-none" tabIndex={0} role="button" aria-label={`Hidden neuron ${h.label}, activation ${numberLabel(h.activation)}`}
                  onClick={() => setSelected({ layer: 'hidden', index: i })}
                  onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); setSelected({ layer: 'hidden', index: i }); } }}>
                  <circle cx={hidX} cy={cy} r={16} fill={h.activation > 0 && stage >= 2 ? 'var(--cyan)' : 'var(--background)'} fillOpacity={h.activation > 0 && stage >= 2 ? 0.2 : 1} stroke={isSel ? 'var(--warning)' : stage >= 2 ? 'var(--cyan)' : 'var(--border)'} strokeWidth={isSel ? 2.5 : 1.5} />
                  <text x={hidX} y={cy + 3.5} textAnchor="middle" fill="var(--foreground)" fontSize="9.5" fontFamily="var(--font-mono)">{stage >= 2 ? h.activation.toFixed(2) : h.label}</text>
                </g>
              );
            })}

            {net.outputs.map((o, i) => {
              const cy = yPos(i, net.outputs.length);
              const isSel = selected.layer === 'output' && selected.index === i;
              return (
                <g key={`out-${i}`} className="cursor-pointer outline-none" tabIndex={0} role="button" aria-label={`Illustrative output ${o.label}, activation ${numberLabel(o.activation)}`}
                  onClick={() => setSelected({ layer: 'output', index: i })}
                  onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); setSelected({ layer: 'output', index: i }); } }}>
                  <rect x={outX - 20} y={cy - 20} width={96} height={40} rx={8} fill="transparent" />
                  <circle cx={outX} cy={cy} r={18} fill={stage >= 3 ? 'var(--warning)' : 'var(--background)'} fillOpacity={stage >= 3 ? 0.16 : 1} stroke={isSel ? 'var(--warning)' : stage >= 3 ? 'var(--cyan)' : 'var(--border)'} strokeWidth={isSel ? 2.5 : 1.5} />
                  <text x={outX} y={cy + 3.5} textAnchor="middle" fill="var(--foreground)" fontSize="10" fontFamily="var(--font-mono)">{stage >= 3 ? o.activation.toFixed(2) : '—'}</text>
                  <text x={outX + 26} y={cy + 3.5} fill="var(--muted-foreground)" fontSize="10.5" fontFamily="var(--font-mono)">{o.label}</text>
                </g>
              );
            })}
          </svg>
          </div>
        </div>

        <div className="min-w-0 space-y-4">
          <div className="rounded-lg border border-border bg-card p-4" data-testid="fc-neuron-inspector">
            <h3 className="text-sm font-semibold text-cyan">{selectedDetail.title}</h3>
            <p className="mt-1 text-xs text-muted-foreground">{selectedDetail.subtitle}</p>
            <div className="mt-3 rounded border border-border bg-background p-3 font-mono text-xs space-y-1">
              {selectedDetail.trace ? (
                <>
                  <p>bias b = <span className="text-foreground">{numberLabel(selectedDetail.trace.bias)}</span></p>
                  <p>pre-activation z = <span className="text-foreground">{numberLabel(selectedDetail.trace.preActivation)}</span></p>
                  <p>output activation = <strong className="text-cyan">{numberLabel(selectedDetail.trace.activation)}</strong></p>
                </>
              ) : (
                <p>input value = <strong className="text-cyan">{numberLabel(selectedDetail.value)}</strong></p>
              )}
            </div>
            {selectedDetail.trace && (
              <div className="mt-3 max-h-40 overflow-y-auto font-mono text-xs">
                <p className="mb-1.5 text-muted-foreground">Incoming fixed weights (wᵢ · xᵢ):</p>
                <ul className="space-y-1">
                  {selectedDetail.trace.weights.map((w, i) => (
                    <li key={i} className="flex justify-between border-t border-border/60 pt-1">
                      <span className="text-muted-foreground">w[{i}] = <span className={w < 0 ? 'text-negative' : 'text-cyan'}>{numberLabel(w)}</span></span>
                      <span>contrib: {numberLabel(selectedDetail.trace?.contributions[i] ?? 0)}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          <div className="rounded-lg border border-warning/30 bg-warning/5 p-4 text-xs space-y-2" data-testid="fc-comparison-explainer">
            <h3 className="font-semibold text-warning">Educational Network vs. Trained PyTorch Classifier</h3>
            <dl className="space-y-1.5 text-muted-foreground">
              <div><dt className="font-mono text-foreground inline">Weights: </dt><dd className="inline">Fixed seeded demo numbers here vs. ResNet-18 weights trained on Open Images V7.</dd></div>
              <div><dt className="font-mono text-foreground inline">Scale: </dt><dd className="inline">8→6→3 (~75 params) in browser vs. ~11.2M parameters on the Python server.</dd></div>
              <div><dt className="font-mono text-foreground inline">Outputs: </dt><dd className="inline">Illustrative activations (Node A/B/C) only — never Rocket/Airplane/Car predictions.</dd></div>
            </dl>
          </div>
        </div>
      </div>
    </section>
  );
}