/** Immutable, rectangular, finite matrices. Public operations validate at runtime. */
export type Matrix = readonly (readonly number[])[];
export interface Shape { rows: number; cols: number }
export type Padding = 'valid' | 'same';
export type Operation = 'cross-correlation' | 'convolution';
export interface ConvOptions { padding?: Padding; stride?: number; operation?: Operation }
export interface ConvLayout {
  input: Shape; kernel: Shape; output: Shape; stride: number;
  padding: { top: number; bottom: number; left: number; right: number };
}
export interface ProductTerm {
  kernelRow: number; kernelCol: number; inputRow: number; inputCol: number;
  padded: boolean; input: number; weight: number; product: number; runningSum: number;
}
export interface CellCalculation { row: number; col: number; terms: ProductTerm[]; sum: number }
export interface PoolWindowCell {
  inputRow: number; inputCol: number; value: number; isMax: boolean;
}
export interface PoolCellInspection {
  outRow: number; outCol: number; window: number; stride: number;
  maxValue: number; winnerRow: number; winnerCol: number;
  cells: PoolWindowCell[];
}
export interface DenseNeuronTrace {
  index: number;
  label: string;
  preActivation: number;
  activation: number;
  bias: number;
  weights: readonly number[];
  contributions: readonly number[];
}
export interface IllustrativeNetworkResult {
  sourceVectorLength: number;
  inputs: readonly number[];
  inputLabels: readonly string[];
  hidden: readonly DenseNeuronTrace[];
  outputs: readonly DenseNeuronTrace[];
  normalizedOutputs: readonly number[];
}
