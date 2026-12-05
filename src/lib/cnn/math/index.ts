import type { Matrix, Shape, ConvOptions, ConvLayout, CellCalculation, ProductTerm, PoolCellInspection, PoolWindowCell } from '../types';

export class MatrixError extends Error {
  constructor(message: string) { super(message); this.name = 'MatrixError'; }
}
function integer(value: number, name: string, minimum = 1): void {
  if (!Number.isSafeInteger(value) || value < minimum) throw new MatrixError(`${name} must be an integer ≥ ${minimum}.`);
}
function finite(value: number): number {
  if (!Number.isFinite(value)) throw new MatrixError('Calculation produced a non-finite value. Reduce the input magnitudes.');
  return value === 0 ? 0 : value;
}
export function tensorShape(matrix: Matrix): Shape {
  if (!Array.isArray(matrix) || matrix.length === 0) throw new MatrixError('Matrix must have at least one row.');
  const first = matrix[0];
  if (!Array.isArray(first) || first.length === 0) throw new MatrixError('Matrix must have at least one column.');
  for (const row of matrix) {
    if (!Array.isArray(row) || row.length !== first.length) throw new MatrixError('Matrix rows must have equal, nonzero length.');
    for (const value of row) if (typeof value !== 'number' || !Number.isFinite(value)) throw new MatrixError('Matrix values must be finite numbers.');
  }
  return { rows: matrix.length, cols: first.length };
}
function at(matrix: Matrix, row: number, col: number): number {
  const value = matrix[row]?.[col];
  if (value === undefined) throw new MatrixError('Matrix index out of bounds.');
  return value;
}
/** Symmetric padding is the default; same padding may need unequal before/after padding. */
export function outputDimension(input: number, kernel: number, stride = 1, before = 0, after = before): number {
  integer(input, 'Input size'); integer(kernel, 'Kernel size'); integer(stride, 'Stride');
  integer(before, 'Padding', 0); integer(after, 'Padding', 0);
  const size = Math.floor((input + before + after - kernel) / stride) + 1;
  if (!Number.isSafeInteger(size) || size < 1) throw new MatrixError('Kernel/window does not fit the input. Choose same padding or a smaller window.');
  return size;
}
export function convolutionLayout(input: Matrix, kernel: Matrix, options: ConvOptions = {}): ConvLayout {
  const i = tensorShape(input), k = tensorShape(kernel);
  const stride = options.stride ?? 1, mode = options.padding ?? 'valid';
  integer(stride, 'Stride');
  if (mode !== 'valid' && mode !== 'same') throw new MatrixError('Padding must be valid or same.');
  if (options.operation !== undefined && options.operation !== 'convolution' && options.operation !== 'cross-correlation') throw new MatrixError('Unknown convolution operation.');
  const paddingFor = (size: number, filter: number): [number, number] => {
    const total = mode === 'same' ? Math.max(0, (Math.ceil(size / stride) - 1) * stride + filter - size) : 0;
    return [Math.floor(total / 2), Math.ceil(total / 2)];
  };
  const [top, bottom] = paddingFor(i.rows, k.rows), [left, right] = paddingFor(i.cols, k.cols);
  return { input: i, kernel: k, stride, padding: { top, bottom, left, right }, output: {
    rows: outputDimension(i.rows, k.rows, stride, top, bottom),
    cols: outputDimension(i.cols, k.cols, stride, left, right),
  } };
}
export function flipKernel(kernel: Matrix): Matrix {
  tensorShape(kernel);
  return kernel.slice().reverse().map(row => row.slice().reverse());
}
export function padMatrix(input: Matrix, top: number, bottom = top, left = top, right = left): Matrix {
  const shape = tensorShape(input);
  for (const v of [top, bottom, left, right]) integer(v, 'Padding', 0);
  return Array.from({ length: shape.rows + top + bottom }, (_, r) =>
    Array.from({ length: shape.cols + left + right }, (_, c) =>
      r < top || r >= shape.rows + top || c < left || c >= shape.cols + left ? 0 : at(input, r - top, c - left)));
}
/** Single numerical implementation shared by full maps and per-cell inspection. */
function evaluate(input: Matrix, kernel: Matrix, layout: ConvLayout, row: number, col: number, collect: boolean): CellCalculation {
  let sum = 0;
  const terms: ProductTerm[] = [];
  for (let kr = 0; kr < layout.kernel.rows; kr++) for (let kc = 0; kc < layout.kernel.cols; kc++) {
    const ir = row * layout.stride - layout.padding.top + kr;
    const ic = col * layout.stride - layout.padding.left + kc;
    const padded = ir < 0 || ic < 0 || ir >= layout.input.rows || ic >= layout.input.cols;
    const pixel = padded ? 0 : at(input, ir, ic), weight = at(kernel, kr, kc);
    const product = finite(pixel * weight);
    sum = finite(sum + product);
    if (collect) terms.push({ kernelRow: kr, kernelCol: kc, inputRow: ir, inputCol: ic, padded, input: pixel, weight, product, runningSum: sum });
  }
  return { row, col, terms, sum };
}
export function crossCorrelate(input: Matrix, kernel: Matrix, options: ConvOptions = {}): Matrix {
  const layout = convolutionLayout(input, kernel, options);
  const effective = options.operation === 'convolution' ? flipKernel(kernel) : kernel;
  return Array.from({ length: layout.output.rows }, (_, r) =>
    Array.from({ length: layout.output.cols }, (_, c) => evaluate(input, effective, layout, r, c, false).sum));
}
export function convolve(input: Matrix, kernel: Matrix, options: ConvOptions = {}): Matrix {
  return crossCorrelate(input, kernel, { ...options, operation: 'convolution' });
}
export function inspectCell(input: Matrix, kernel: Matrix, row: number, col: number, options: ConvOptions = {}): CellCalculation {
  const layout = convolutionLayout(input, kernel, options);
  integer(row, 'Row', 0); integer(col, 'Column', 0);
  if (row >= layout.output.rows || col >= layout.output.cols) throw new MatrixError('Selected output cell is out of bounds.');
  return evaluate(input, options.operation === 'convolution' ? flipKernel(kernel) : kernel, layout, row, col, true);
}
export function relu(input: Matrix): Matrix {
  tensorShape(input); return input.map(row => row.map(value => Math.max(0, value)));
}
export function maxPool(input: Matrix, window = 2, stride = window): Matrix {
  const shape = tensorShape(input);
  integer(window, 'Pooling window'); integer(stride, 'Pooling stride');
  const rows = outputDimension(shape.rows, window, stride), cols = outputDimension(shape.cols, window, stride);
  return Array.from({ length: rows }, (_, r) => Array.from({ length: cols }, (_, c) => {
    let max = -Infinity;
    for (let wr = 0; wr < window; wr++) for (let wc = 0; wc < window; wc++) max = Math.max(max, at(input, r * stride + wr, c * stride + wc));
    return max;
  }));
}
/** Shared window inspection for a single max-pooling output cell. */
export function inspectMaxPoolCell(input: Matrix, outRow: number, outCol: number, window = 2, stride = window): PoolCellInspection {
  const shape = tensorShape(input);
  integer(window, 'Pooling window'); integer(stride, 'Pooling stride');
  const rows = outputDimension(shape.rows, window, stride), cols = outputDimension(shape.cols, window, stride);
  integer(outRow, 'Pool row', 0); integer(outCol, 'Pool column', 0);
  if (outRow >= rows || outCol >= cols) throw new MatrixError('Selected pooled cell is out of bounds.');
  let maxValue = -Infinity, winnerRow = outRow * stride, winnerCol = outCol * stride;
  const raw: { inputRow: number; inputCol: number; value: number }[] = [];
  for (let wr = 0; wr < window; wr++) for (let wc = 0; wc < window; wc++) {
    const ir = outRow * stride + wr, ic = outCol * stride + wc;
    const value = at(input, ir, ic);
    raw.push({ inputRow: ir, inputCol: ic, value });
    if (value > maxValue) { maxValue = value; winnerRow = ir; winnerCol = ic; }
  }
  const cells: PoolWindowCell[] = raw.map(c => ({ ...c, isMax: c.inputRow === winnerRow && c.inputCol === winnerCol }));
  return { outRow, outCol, window, stride, maxValue, winnerRow, winnerCol, cells };
}
export function denseForward(inputs: readonly number[], weights: Matrix, bias: readonly number[]): number[] {
  if (!Array.isArray(inputs) || inputs.length === 0) throw new MatrixError('Dense input vector must be non-empty.');
  for (const v of inputs) if (typeof v !== 'number' || !Number.isFinite(v)) throw new MatrixError('Dense input values must be finite numbers.');
  const wShape = tensorShape(weights);
  if (wShape.cols !== inputs.length) throw new MatrixError('Weight columns must match dense input length.');
  if (!Array.isArray(bias) || bias.length !== wShape.rows) throw new MatrixError('Bias length must match dense output size.');
  for (const b of bias) if (typeof b !== 'number' || !Number.isFinite(b)) throw new MatrixError('Bias values must be finite numbers.');
  return weights.map((row, outIdx) => {
    const b = bias[outIdx];
    if (b === undefined) throw new MatrixError('Bias index out of bounds.');
    let sum = b;
    for (let i = 0; i < inputs.length; i++) {
      const x = inputs[i], w = row[i];
      if (x === undefined || w === undefined) throw new MatrixError('Dense index out of bounds.');
      sum = finite(sum + finite(x * w));
    }
    return sum;
  });
}
export function softmax(logits: readonly number[]): number[] {
  if (!Array.isArray(logits) || logits.length === 0) throw new MatrixError('Softmax input vector must be non-empty.');
  let max = -Infinity;
  for (const v of logits) {
    if (typeof v !== 'number' || !Number.isFinite(v)) throw new MatrixError('Softmax inputs must be finite numbers.');
    if (v > max) max = v;
  }
  const exps = logits.map(v => Math.exp(v - max));
  let total = 0;
  for (const e of exps) total = finite(total + e);
  if (total <= 0) throw new MatrixError('Softmax normalization underflowed.');
  return exps.map(e => finite(e / total));
}
export function flatten(input: Matrix): number[] { tensorShape(input); return input.flat(); }
export function tensorStatistics(input: Matrix) {
  const shape = tensorShape(input), values = input.flat();
  let min = Infinity, max = -Infinity, sum = 0, nonzero = 0;
  for (const value of values) { min = Math.min(min, value); max = Math.max(max, value); sum = finite(sum + value); if (value !== 0) nonzero++; }
  return { shape, count: values.length, min, max, sum, mean: sum / values.length, nonzero };
}
