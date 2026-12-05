import { useMemo, useRef, useState } from 'react';
import { Link } from '@tanstack/react-router';
import { AnimatePresence, motion } from 'framer-motion';
import { ArrowLeft, ArrowRight, ChevronLeft, ChevronRight, RotateCcw, Upload, Cpu, ImageIcon } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Switch } from '@/components/ui/switch';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip';
import { KERNEL_PRESETS } from '@/lib/cnn/kernels';
import { convolutionLayout, crossCorrelate, flatten, inspectCell, maxPool, MatrixError, relu, tensorStatistics } from '@/lib/cnn/math';
import { loadImage, sampleMatrix } from '@/lib/cnn/image';
import type { LoadedImage } from '@/lib/cnn/image';
import type { Operation, Padding } from '@/lib/cnn/types';
import { MatrixView, numberLabel } from './MatrixView';
import { FeatureMapsStep } from './FeatureMapsStep';
import { ReluStep } from './ReluStep';
import { MaxPoolingStep } from './MaxPoolingStep';
import { FullyConnectedStep } from './FullyConnectedStep';
import { ClassificationStep } from './ClassificationStep';

const INITIAL_KERNEL = [['-1', '0', '1'], ['-2', '0', '2'], ['-1', '0', '1']];
type LabStepId = 'conv' | 'features' | 'relu' | 'pool' | 'fc' | 'classify';
const LAB_STEPS: readonly { id: LabStepId; short: string; label: string }[] = [
  { id: 'conv', short: '1–2', label: 'Input & Convolution' },
  { id: 'features', short: '3', label: 'Feature Maps' },
  { id: 'relu', short: '4', label: 'ReLU' },
  { id: 'pool', short: '5', label: 'Max Pooling' },
  { id: 'fc', short: '6', label: 'Fully Connected' },
  { id: 'classify', short: '7', label: 'Classification' },
];
function Picker({ label, value, options, change }: { label: string; value: string; options: readonly { value: string; label: string }[]; change: (value: string) => void }) {
  return <div className="min-w-0"><label className="mb-2 block text-xs text-muted-foreground">{label}</label><Select value={value} onValueChange={change}><SelectTrigger aria-label={label}><SelectValue /></SelectTrigger><SelectContent>{options.map(o => <SelectItem value={o.value} key={o.value}>{o.label}</SelectItem>)}</SelectContent></Select></div>;
}
const numericOptions = (values: number[]) => values.map(v => ({ value: String(v), label: String(v) }));
export function CnnLab() {
  const [activeStep, setActiveStep] = useState<LabStepId>('conv');
  const [image, setImage] = useState<LoadedImage>(() => ({ matrix: sampleMatrix(), name: 'Calibration square', original: { rows: 16, cols: 16 }, source: null }));
  const [kernelText, setKernelText] = useState(INITIAL_KERNEL);
  const [preset, setPreset] = useState('sobel-x');
  const [padding, setPadding] = useState<Padding>('valid');
  const [stride, setStride] = useState(1);
  const [operation, setOperation] = useState<Operation>('cross-correlation');
  const [useRelu, setUseRelu] = useState(true), [usePool, setUsePool] = useState(true);
  const [poolWindow, setPoolWindow] = useState(2), [poolStride, setPoolStride] = useState(2);
  const [selected, setSelected] = useState({ row: 0, col: 0 });
  const [step, setStep] = useState(0);
  const [loading, setLoading] = useState(false), [imageError, setImageError] = useState('');
  const inputRef = useRef<HTMLInputElement>(null), uploadVersion = useRef(0);
  const result = useMemo(() => {
    try {
      const kernel = kernelText.map(row => row.map(value => {
        if (!value.trim()) throw new MatrixError('Every kernel cell needs a finite numeric value.');
        return Number(value);
      }));
      const options = { padding, stride, operation };
      const layout = convolutionLayout(image.matrix, kernel, options);
      const output = crossCorrelate(image.matrix, kernel, options), activated = relu(output);
      tensorStatistics(output); tensorStatistics(activated);
      const poolInput = useRelu ? activated : output;
      let pooled = null, poolError = '';
      if (usePool) { try { pooled = maxPool(poolInput, poolWindow, poolStride); tensorStatistics(pooled); } catch (error) { poolError = error instanceof Error ? error.message : 'Invalid pooling settings.'; } }
      const vector = flatten(pooled ?? poolInput);
      return { kernel, options, layout, output, activated, poolInput, pooled, poolError, vector, error: '' };
    } catch (error) { return { error: error instanceof Error ? error.message : 'Invalid mathematical inputs.' }; }
  }, [image, kernelText, padding, stride, operation, useRelu, usePool, poolWindow, poolStride]);
  const row = Math.min(selected.row, (result.layout?.output.rows ?? 1) - 1), col = Math.min(selected.col, (result.layout?.output.cols ?? 1) - 1);
  const calculation = result.kernel && result.options ? inspectCell(image.matrix, result.kernel, row, col, result.options) : null;
  const currentStep = Math.min(step, (calculation?.terms.length ?? 1) - 1);
  const term = calculation?.terms[currentStep];
  function selectCell(r: number, c: number) { setSelected({ row: r, col: c }); setStep(0); }
  async function upload(file: File) {
    const version = ++uploadVersion.current;
    setLoading(true); setImageError('');
    try { const loaded = await loadImage(file); if (version === uploadVersion.current) { setImage(loaded); selectCell(0, 0); } }
    catch (error) { if (version === uploadVersion.current) setImageError(error instanceof Error ? error.message : 'Image could not be loaded.'); }
    finally { if (version === uploadVersion.current) setLoading(false); }
  }
  function reset() {
    uploadVersion.current++; setLoading(false); setImageError('');
    setImage({ matrix: sampleMatrix(), name: 'Calibration square', original: { rows: 16, cols: 16 }, source: null });
    setKernelText(INITIAL_KERNEL); setPreset('sobel-x'); setPadding('valid'); setStride(1); setOperation('cross-correlation');
    setUseRelu(true); setUsePool(true); setPoolWindow(2); setPoolStride(2); selectCell(0, 0);
    setActiveStep('conv');
    if (inputRef.current) inputRef.current.value = '';
  }
  const stepIndex = LAB_STEPS.findIndex(s => s.id === activeStep);
  const prevStep = stepIndex > 0 ? LAB_STEPS[stepIndex - 1] : undefined;
  const nextStep = stepIndex < LAB_STEPS.length - 1 ? LAB_STEPS[stepIndex + 1] : undefined;
  return (
    <div className="mx-auto max-w-7xl px-4 py-7 sm:px-6 sm:py-10">
      <Button variant="link" asChild className="h-auto p-0 text-muted-foreground"><Link to="/labs"><ArrowLeft />Learning Labs</Link></Button>
      <header className="mt-5 flex flex-wrap items-end justify-between gap-4 border-b border-border pb-6">
        <div><p className="flex items-center gap-2 text-xs font-mono text-cyan"><Cpu className="size-4" />CNN · LOCAL MATHEMATICS</p><h1 className="mt-2 text-3xl font-semibold tracking-normal">CNN Mathematical Lab</h1><p className="mt-2 text-sm text-muted-foreground">Pixels → cross-correlation → feature maps → ReLU → pooling → dense layer</p></div>
        <div className="flex gap-2"><Button variant="outline" onClick={() => inputRef.current?.click()} disabled={loading}><Upload />{loading ? 'Decoding…' : 'Load image'}</Button><Tooltip><TooltipTrigger asChild><Button size="icon" variant="outline" aria-label="Reset lab" onClick={reset}><RotateCcw /></Button></TooltipTrigger><TooltipContent>Reset lab</TooltipContent></Tooltip></div>
        <input ref={inputRef} type="file" accept="image/png,image/jpeg,image/webp" aria-label="Image file" className="hidden" onChange={event => { const file = event.target.files?.[0]; if (file) void upload(file); event.target.value = ''; }} />
      </header>
      {imageError && <p role="alert" className="mt-4 border-l-2 border-negative bg-negative/10 p-3 text-sm text-negative">{imageError} Previous image retained.</p>}
      <div className="my-5 flex flex-wrap items-center gap-x-4 gap-y-2 text-xs font-mono text-muted-foreground">
        <span className="flex min-w-0 max-w-full items-center gap-2"><ImageIcon className="size-4 shrink-0" /><span className="truncate">{image.name}</span></span><span>original {image.original.rows}×{image.original.cols}</span><span>working {image.matrix.length}×{image.matrix[0]?.length}</span><span className={activeStep === 'classify' ? 'text-cyan' : 'text-positive'}>{activeStep === 'classify' ? 'External PyTorch API · Contract v1' : 'Local math · deterministic'}</span>
      </div>
      <nav aria-label="CNN pipeline steps" className="mb-6 flex snap-x gap-2 overflow-x-auto pb-2">
        {LAB_STEPS.map(s => {
          const isActive = s.id === activeStep;
          return (
            <button key={s.id} type="button" onClick={() => setActiveStep(s.id)} aria-current={isActive ? 'step' : undefined}
              className={`flex shrink-0 snap-start items-center gap-2 rounded-lg border px-3 py-2 text-xs font-mono transition-colors ${isActive ? 'border-cyan bg-cyan/10 text-cyan' : 'border-border bg-card text-muted-foreground hover:border-primary/50 hover:text-foreground'}`}>
              <span className={`rounded px-1.5 py-0.5 text-[10px] ${isActive ? 'bg-cyan/20 text-cyan' : 'bg-muted text-muted-foreground'}`}>{s.short}</span>
              <span>{s.label}</span>
            </button>
          );
        })}
      </nav>
      {activeStep !== 'classify' && (
        <section className="grid gap-4 border-b border-border pb-5 sm:grid-cols-2 lg:grid-cols-4" aria-label="Operation settings">
        <Picker label="Kernel preset" value={preset} options={[...KERNEL_PRESETS.map(p => ({ value: p.id, label: p.name })), { value: 'custom', label: 'Custom kernel' }]} change={value => {
          setPreset(value); const p = KERNEL_PRESETS.find(k => k.id === value); if (p) setKernelText(p.matrix.map(r => r.map(String)));
        }} />
        <Picker label="Operation" value={operation} options={[{ value: 'cross-correlation', label: 'CNN cross-correlation' }, { value: 'convolution', label: 'True convolution · flip' }]} change={value => { if (value === 'cross-correlation' || value === 'convolution') setOperation(value); }} />
        <Picker label="Padding" value={padding} options={[{ value: 'valid', label: 'Valid · no padding' }, { value: 'same', label: 'Same · zero padding' }]} change={value => { if (value === 'valid' || value === 'same') setPadding(value); }} />
        <Picker label="Stride" value={String(stride)} options={numericOptions([1, 2])} change={value => setStride(Number(value))} />
        </section>
      )}
      <AnimatePresence mode="wait">
      <motion.div key={activeStep} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -4 }} transition={{ duration: 0.16 }}>
      {activeStep === 'conv' && (
        <>
      <div className="mt-5 flex flex-wrap items-center gap-4 text-xs font-mono text-muted-foreground" aria-label="Intensity legend">
        <span className="flex items-center gap-2"><span className="size-3 bg-negative rounded-sm" />negative</span><span className="flex items-center gap-2"><span className="size-3 bg-muted border border-border rounded-sm" />zero</span><span className="flex items-center gap-2"><span className="size-3 bg-cyan rounded-sm" />positive</span><span>brightness = |value| / map maximum</span><span>input: luminance [0, 1]</span>
      </div>
      <div className="mt-4 grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_220px_minmax(0,1fr)]">
        <MatrixView title="Input grayscale" matrix={image.matrix} grayscale {...(result.layout ? { region: { row: row * stride - result.layout.padding.top, col: col * stride - result.layout.padding.left, rows: 3, cols: 3 } } : {})} {...(term && !term.padded ? { activePixel: { row: term.inputRow, col: term.inputCol } } : {})} />
        <section className="py-3" aria-label="Kernel editor">
          <div className="flex items-center justify-between"><h2 className="text-sm font-semibold">Kernel weights</h2><span className="text-xs font-mono text-cyan">3 × 3</span></div>
          <div className="mt-4 grid grid-cols-3 gap-2">{kernelText.map((r, ri) => r.map((v, ci) => <Input key={`${ri}-${ci}`} type="number" step="any" value={v} aria-label={`Kernel row ${ri} column ${ci}`} className="h-12 px-1 text-center font-mono text-xs" onChange={e => { setPreset('custom'); setKernelText(old => old.map((rr, rj) => rr.map((vv, cj) => rj === ri && cj === ci ? e.target.value : vv))); }} />))}</div>
          <p className="mt-4 text-xs leading-relaxed text-muted-foreground">{operation === 'cross-correlation' ? 'CNN cross-correlation uses the kernel as written. No flipping.' : 'Mathematical convolution rotates this kernel 180° before each dot product.'}</p>
          <div className="mt-5 border-t border-border pt-4 text-xs font-mono leading-6 text-muted-foreground">
            <p>O = floor((I + Pbefore + Pafter − K) / S) + 1</p>
            <p className="mt-2">Symmetric: floor((I + 2P − K) / S) + 1</p>
            {result.layout && <div className="mt-2 text-cyan" data-testid="output-formula"><p>H: floor(({result.layout.input.rows} + {result.layout.padding.top} + {result.layout.padding.bottom} − 3) / {stride}) + 1 = {result.layout.output.rows}</p><p>W: floor(({result.layout.input.cols} + {result.layout.padding.left} + {result.layout.padding.right} − 3) / {stride}) + 1 = {result.layout.output.cols}</p><p className="mt-2 text-muted-foreground">Padding T/B/L/R: {Object.values(result.layout.padding).join('/')}</p></div>}
            {padding === 'same' && <p className="mt-2">Same: O = ceil(I / S). Extra padding goes bottom/right.</p>}
          </div>
        </section>
        {result.output ? <MatrixView title="Output feature map" matrix={result.output} selected={{ row, col }} onSelect={selectCell} /> : <div role="alert" className="border border-negative/40 rounded-lg p-5 text-sm text-negative">{result.error}</div>}
      </div>
      <div className="mt-6 grid items-start gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <section className="min-w-0 border-t border-border pt-5" aria-label="Cell calculation">
          <div className="flex flex-wrap items-center justify-between gap-3"><h2 className="text-lg font-semibold">Cell calculation <span className="text-cyan font-mono text-sm">({row}, {col})</span></h2><div className="flex gap-1"><Button size="icon" variant="outline" aria-label="Previous product" disabled={!calculation || currentStep === 0} onClick={() => setStep(currentStep - 1)}><ChevronLeft /></Button><Button size="icon" variant="outline" aria-label="Next product" disabled={!calculation || currentStep === calculation.terms.length - 1} onClick={() => setStep(currentStep + 1)}><ChevronRight /></Button></div></div>
          {calculation ? <>
            <div className="mt-3 flex flex-wrap justify-between gap-2 font-mono text-sm"><span className="text-muted-foreground">Σ(input × effective kernel)</span><strong className="text-cyan" data-testid="cell-sum">{numberLabel(calculation.sum)}</strong></div>
            <div className="mt-4 overflow-x-auto"><table className="w-full text-left text-xs font-mono tabular-nums"><thead className="text-muted-foreground"><tr><th className="py-2">input (r,c)</th><th>pixel</th><th>weight</th><th>product</th><th>Σ so far</th></tr></thead><tbody>{calculation.terms.map((t, index) => <tr key={index} className={index === currentStep ? 'bg-primary/15 text-cyan' : 'border-t border-border text-muted-foreground'}><td className="py-2">{t.padded ? `pad (${t.inputRow},${t.inputCol})` : `(${t.inputRow},${t.inputCol})`}</td><td>{numberLabel(t.input)}</td><td>{numberLabel(t.weight)}</td><td>{numberLabel(t.product)}</td><td>{numberLabel(t.runningSum)}</td></tr>)}</tbody></table></div>
            {term && <p className="mt-3 font-mono text-xs text-warning">Term {currentStep + 1}/{calculation.terms.length}: {numberLabel(term.input)} × {numberLabel(term.weight)} = {numberLabel(term.product)}{term.padded ? ' · zero padding' : ''}</p>}
          </> : <p className="mt-4 text-sm text-muted-foreground">Calculation unavailable until all kernel values are valid.</p>}
        </section>
        <section className="min-w-0 border-t border-border pt-5" aria-label="Activation and pooling">
          <div className="flex flex-wrap items-center justify-between gap-4"><h2 className="text-lg font-semibold">Activation & reduction</h2><div className="flex items-center gap-2"><Switch id="relu" checked={useRelu} onCheckedChange={setUseRelu} /><label htmlFor="relu" className="text-sm">ReLU</label><ArrowRight className="size-3 text-muted-foreground" /><Switch id="pool" checked={usePool} onCheckedChange={setUsePool} /><label htmlFor="pool" className="text-sm">Pool</label></div></div>
          <div className="mt-4 grid grid-cols-2 gap-3"><Picker label="Pool window" value={String(poolWindow)} options={numericOptions([2, 3, 4])} change={v => setPoolWindow(Number(v))} /><Picker label="Pool stride" value={String(poolStride)} options={numericOptions([1, 2, 3, 4])} change={v => setPoolStride(Number(v))} /></div>
          <p className="my-3 text-xs font-mono text-muted-foreground">{useRelu ? 'ReLU(x) = max(0, x)' : 'ReLU bypassed · signed output retained'} · pool uses valid windows, trailing partial windows discarded</p>
          <div className="grid gap-3 sm:grid-cols-2">{useRelu && result.activated && <MatrixView title="ReLU result" matrix={result.activated} />}{usePool && result.pooled && <MatrixView title="Pooling result" matrix={result.pooled} />}</div>
          {!useRelu && !usePool && result.output && <p className="mt-2 text-xs font-mono text-muted-foreground">ReLU and pooling bypassed · flattening raw output feature map.</p>}
          {result.poolError && <p role="alert" className="mt-3 text-sm text-negative">Pooling unavailable: {result.poolError}</p>}
          {result.vector && !result.poolError && <div className="mt-3 border-t border-border pt-3 text-xs font-mono text-muted-foreground">Flatten · row-major [{result.vector.length}]<p className="mt-1 break-words text-foreground">[{result.vector.slice(0, 8).map(numberLabel).join(', ')}{result.vector.length > 8 ? ', …' : ''}]</p></div>}
        </section>
      </div>
        </>
      )}
      {activeStep === 'features' && (
        <div className="mt-6">
          {result.options ? <FeatureMapsStep input={image.matrix} options={result.options} /> : <div role="alert" className="border border-negative/40 rounded-lg p-5 text-sm text-negative">{result.error}</div>}
        </div>
      )}
      {activeStep === 'relu' && (
        <div className="mt-6">
          {result.kernel && result.options ? <ReluStep input={image.matrix} activeKernel={result.kernel} options={result.options} /> : <div role="alert" className="border border-negative/40 rounded-lg p-5 text-sm text-negative">{result.error}</div>}
        </div>
      )}
      {activeStep === 'pool' && (
        <div className="mt-6">
          {result.output && result.activated ? (
            <MaxPoolingStep rawOutput={result.output} activatedOutput={result.activated} useRelu={useRelu} onUseReluChange={setUseRelu} poolWindow={poolWindow} onPoolWindowChange={setPoolWindow} poolStride={poolStride} onPoolStrideChange={setPoolStride} />
          ) : <div role="alert" className="border border-negative/40 rounded-lg p-5 text-sm text-negative">{result.error}</div>}
        </div>
      )}
      {activeStep === 'fc' && (
        <div className="mt-6">
          {result.vector ? <FullyConnectedStep flattenedVector={result.vector} /> : <div role="alert" className="border border-negative/40 rounded-lg p-5 text-sm text-negative">{result.error}</div>}
        </div>
      )}
      {activeStep === 'classify' && (
        <ClassificationStep image={image} onChooseImage={() => inputRef.current?.click()} />
      )}
      </motion.div>
      </AnimatePresence>
      <footer className="mt-8 flex flex-wrap items-center justify-between gap-3 border-t border-border pt-5">
        <div className="min-w-0">{prevStep && <Button variant="outline" size="sm" className="max-w-full" onClick={() => setActiveStep(prevStep.id)}><ChevronLeft /><span className="truncate">{prevStep.short}. {prevStep.label}</span></Button>}</div>
        <span className="order-last w-full text-center text-xs font-mono text-muted-foreground sm:order-none sm:w-auto">Stage {stepIndex + 1} / {LAB_STEPS.length}</span>
        <div className="ml-auto min-w-0 sm:ml-0">{nextStep && <Button variant="outline" size="sm" className="max-w-full" onClick={() => setActiveStep(nextStep.id)}><span className="truncate">{nextStep.short}. {nextStep.label}</span><ChevronRight /></Button>}</div>
      </footer>
    </div>
  );
}
