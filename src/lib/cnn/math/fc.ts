import type { DenseNeuronTrace, IllustrativeNetworkResult, Matrix } from '../types';
import { MatrixError, denseForward, softmax } from './index';

/**
 * Fixed, seeded illustrative weights for the educational Step 6 network.
 * These are deterministic pedagogical weights — NEVER a trained classifier.
 */
export const ILLUSTRATIVE_INPUT_SIZE = 8;
export const ILLUSTRATIVE_HIDDEN_SIZE = 6;
export const ILLUSTRATIVE_OUTPUT_SIZE = 3;
export const ILLUSTRATIVE_OUTPUT_LABELS = ['Node A', 'Node B', 'Node C'] as const;

function seededMatrix(rows: number, cols: number, seed: number): Matrix {
  let state = seed >>> 0;
  const next = () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return (state / 0xffffffff) * 2 - 1;
  };
  return Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => Number((next() * 0.85).toFixed(3)))
  );
}

export const ILLUSTRATIVE_W1: Matrix = seededMatrix(ILLUSTRATIVE_HIDDEN_SIZE, ILLUSTRATIVE_INPUT_SIZE, 20260301);
export const ILLUSTRATIVE_B1: readonly number[] = [0.08, -0.05, 0.12, -0.04, 0.06, -0.09];
export const ILLUSTRATIVE_W2: Matrix = seededMatrix(ILLUSTRATIVE_OUTPUT_SIZE, ILLUSTRATIVE_HIDDEN_SIZE, 20260302);
export const ILLUSTRATIVE_B2: readonly number[] = [0.04, -0.02, 0.05];

/** Deterministically groups any flattened feature vector into fixed-width illustrative inputs. */
export function groupFeatureVector(flattened: readonly number[], buckets = ILLUSTRATIVE_INPUT_SIZE): { values: number[]; labels: string[] } {
  if (!Array.isArray(flattened) || flattened.length === 0) throw new MatrixError('Flattened feature vector must be non-empty.');
  for (const v of flattened) if (typeof v !== 'number' || !Number.isFinite(v)) throw new MatrixError('Flattened vector values must be finite numbers.');
  if (!Number.isSafeInteger(buckets) || buckets < 1) throw new MatrixError('Bucket count must be a positive integer.');
  const values: number[] = [];
  const labels: string[] = [];
  const maxAbs = flattened.reduce((acc, v) => Math.max(acc, Math.abs(v)), 0) || 1;
  for (let b = 0; b < buckets; b++) {
    const start = Math.floor((b * flattened.length) / buckets);
    const end = Math.max(start + 1, Math.floor(((b + 1) * flattened.length) / buckets));
    let sum = 0;
    let count = 0;
    for (let i = start; i < Math.min(end, flattened.length); i++) {
      const v = flattened[i];
      if (v !== undefined) { sum += v; count++; }
    }
    const mean = count > 0 ? sum / count : 0;
    values.push(Number((mean / maxAbs).toFixed(4)));
    labels.push(start === end - 1 ? `f[${start}]` : `f[${start}..${Math.min(end, flattened.length) - 1}]`);
  }
  return { values, labels };
}

/** Computes exact forward pass through the fixed illustrative 8 -> 6 -> 3 network. */
export function runIllustrativeNetwork(flattened: readonly number[]): IllustrativeNetworkResult {
  const grouped = groupFeatureVector(flattened, ILLUSTRATIVE_INPUT_SIZE);
  const z1 = denseForward(grouped.values, ILLUSTRATIVE_W1, ILLUSTRATIVE_B1);
  const a1 = z1.map(v => Math.max(0, v));
  const hidden: DenseNeuronTrace[] = z1.map((pre, idx) => {
    const wRow = ILLUSTRATIVE_W1[idx] ?? [];
    const bias = ILLUSTRATIVE_B1[idx] ?? 0;
    return {
      index: idx,
      label: `H${idx + 1}`,
      preActivation: pre,
      activation: a1[idx] ?? 0,
      bias,
      weights: wRow,
      contributions: wRow.map((w, i) => w * (grouped.values[i] ?? 0)),
    };
  });
  const z2 = denseForward(a1, ILLUSTRATIVE_W2, ILLUSTRATIVE_B2);
  const normalized = softmax(z2);
  const outputs: DenseNeuronTrace[] = z2.map((pre, idx) => {
    const wRow = ILLUSTRATIVE_W2[idx] ?? [];
    const bias = ILLUSTRATIVE_B2[idx] ?? 0;
    return {
      index: idx,
      label: ILLUSTRATIVE_OUTPUT_LABELS[idx] ?? `Node ${idx + 1}`,
      preActivation: pre,
      activation: normalized[idx] ?? 0,
      bias,
      weights: wRow,
      contributions: wRow.map((w, i) => w * (a1[i] ?? 0)),
    };
  });
  return {
    sourceVectorLength: flattened.length,
    inputs: grouped.values,
    inputLabels: grouped.labels,
    hidden,
    outputs,
    normalizedOutputs: normalized,
  };
}