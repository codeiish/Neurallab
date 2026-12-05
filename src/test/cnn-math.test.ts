import { describe, expect, it } from "vitest";
import {
  MatrixError,
  convolutionLayout,
  convolve,
  crossCorrelate,
  flatten,
  flipKernel,
  inspectCell,
  inspectMaxPoolCell,
  denseForward,
  maxPool,
  outputDimension,
  padMatrix,
  relu,
  softmax,
  tensorShape,
  tensorStatistics,
} from "@/lib/cnn/math";
import { ILLUSTRATIVE_OUTPUT_LABELS, groupFeatureVector, runIllustrativeNetwork } from "@/lib/cnn/math/fc";
import type { Matrix } from "@/lib/cnn/types";

describe("CNN mathematical engine", () => {
  it("computes exact 2D cross-correlation without flipping the kernel", () => {
    const input: Matrix = [
      [1, 2, 3, 0],
      [0, 1, 2, 3],
      [3, 0, 1, 2],
      [2, 3, 0, 1],
    ];
    const kernel: Matrix = [
      [2, 0, 1],
      [0, 1, 2],
      [1, 0, 2],
    ];

    // Top-left: 1*2 + 2*0 + 3*1 + 0*0 + 1*1 + 2*2 + 3*1 + 0*0 + 1*2 = 15
    // Top-right: 2*2 + 3*0 + 0*1 + 1*0 + 2*1 + 3*2 + 0*1 + 1*0 + 2*2 = 16
    // Bottom-left: 0*2 + 1*0 + 2*1 + 3*0 + 0*1 + 1*2 + 2*1 + 3*0 + 0*2 = 6
    // Bottom-right: 1*2 + 2*0 + 3*1 + 0*0 + 1*1 + 2*2 + 3*1 + 0*0 + 1*2 = 15
    expect(crossCorrelate(input, kernel)).toEqual([
      [15, 16],
      [6, 15],
    ]);
  });

  it("distinguishes true mathematical convolution (180-degree kernel flip) from cross-correlation", () => {
    const input: Matrix = [
      [1, 2, 3],
      [4, 5, 6],
      [7, 8, 9],
    ];
    const asymmetricKernel: Matrix = [
      [1, 0, 0],
      [0, 0, 0],
      [0, 0, -1],
    ];

    expect(flipKernel(asymmetricKernel)).toEqual([
      [-1, 0, 0],
      [0, 0, 0],
      [0, 0, 1],
    ]);
    // Cross-correlation: 1*1 + 9*(-1) = -8
    expect(crossCorrelate(input, asymmetricKernel)).toEqual([[-8]]);
    // True convolution flips kernel: 1*(-1) + 9*1 = +8
    expect(convolve(input, asymmetricKernel)).toEqual([[8]]);
    expect(crossCorrelate(input, asymmetricKernel, { operation: "convolution" })).toEqual([[8]]);
  });

  it("implements output dimension formula floor((I + 2P - K) / S) + 1 and asymmetric padding", () => {
    expect(outputDimension(16, 3, 1, 0)).toBe(14);
    expect(outputDimension(16, 3, 1, 1)).toBe(16);
    expect(outputDimension(16, 3, 2, 0)).toBe(7);
    expect(outputDimension(7, 3, 2, 1)).toBe(4);
    expect(outputDimension(16, 3, 2, 0, 1)).toBe(8);
    expect(outputDimension(5, 2, 2, 0)).toBe(2);
  });

  it("computes valid and same padding with stride 1 and stride 2 accurately", () => {
    const input: Matrix = [
      [1, 2, 3, 4],
      [5, 6, 7, 8],
      [9, 10, 11, 12],
      [13, 14, 15, 16],
    ];
    const identity: Matrix = [
      [0, 0, 0],
      [0, 1, 0],
      [0, 0, 0],
    ];

    const sameS1 = convolutionLayout(input, identity, { padding: "same", stride: 1 });
    expect(sameS1.padding).toEqual({ top: 1, bottom: 1, left: 1, right: 1 });
    expect(sameS1.output).toEqual({ rows: 4, cols: 4 });
    expect(crossCorrelate(input, identity, { padding: "same", stride: 1 })).toEqual(input);

    // Even size 4 with 3x3 kernel and stride 2: ceil(4/2)=2, total pad=(2-1)*2+3-4=1 -> top=0,bottom=1,left=0,right=1
    const sameS2 = convolutionLayout(input, identity, { padding: "same", stride: 2 });
    expect(sameS2.padding).toEqual({ top: 0, bottom: 1, left: 0, right: 1 });
    expect(sameS2.output).toEqual({ rows: 2, cols: 2 });
    expect(crossCorrelate(input, identity, { padding: "same", stride: 2 })).toEqual([
      [6, 8],
      [14, 16],
    ]);

    const validS2 = convolutionLayout(input, identity, { padding: "valid", stride: 2 });
    expect(validS2.output).toEqual({ rows: 1, cols: 1 });
    expect(crossCorrelate(input, identity, { padding: "valid", stride: 2 })).toEqual([[6]]);
  });

  it("zero-pads matrices accurately with symmetric and asymmetric widths", () => {
    expect(padMatrix([[5, 6]], 1, 0, 1, 2)).toEqual([
      [0, 0, 0, 0, 0],
      [0, 5, 6, 0, 0],
    ]);
  });

  it("matches full output map values in inspectCell with exact per-term products and running sums", () => {
    const input: Matrix = [
      [0.2, 0.4, 0.8, 1.0],
      [0.1, 0.3, 0.7, 0.9],
      [0.0, 0.5, 0.6, 0.8],
    ];
    const sobelX: Matrix = [
      [-1, 0, 1],
      [-2, 0, 2],
      [-1, 0, 1],
    ];

    const outSame = crossCorrelate(input, sobelX, { padding: "same", stride: 1 });
    const cell00 = inspectCell(input, sobelX, 0, 0, { padding: "same", stride: 1 });

    expect(cell00.terms).toHaveLength(9);
    expect(cell00.terms.filter((t) => t.padded)).toHaveLength(5);
    expect(cell00.sum).toBeCloseTo(outSame[0]?.[0] ?? NaN, 12);
    // At (0,0) with pad top=1, left=1: non-padded neighbors are (0,0)=0.2*0, (0,1)=0.4*2, (1,0)=0.1*0, (1,1)=0.3*1 => 0.8 + 0.3 = 1.1
    expect(cell00.sum).toBeCloseTo(1.1, 12);
    expect(cell00.terms[8]?.runningSum).toBeCloseTo(1.1, 12);

    // Check true convolution flips sobelX so sign inverts
    const convCell = inspectCell(input, sobelX, 0, 0, { padding: "same", stride: 1, operation: "convolution" });
    expect(convCell.sum).toBeCloseTo(-1.1, 12);
  });

  it("computes ReLU, configurable Max Pooling, Flatten, and tensorStatistics accurately", () => {
    const map: Matrix = [
      [-3.5, 0, 2.5, -1],
      [4, -2, 1.5, 7],
      [-0.5, 6, -4, 3],
    ];

    const activated = relu(map);
    expect(activated).toEqual([
      [0, 0, 2.5, 0],
      [4, 0, 1.5, 7],
      [0, 6, 0, 3],
    ]);

    // 3x4 input, 2x2 window stride 2 -> floor((3-2)/2)+1 = 1 row, floor((4-2)/2)+1 = 2 cols (trailing row discarded)
    expect(maxPool(activated, 2, 2)).toEqual([[4, 7]]);
    // 2x2 window stride 1 -> 2x3 output
    expect(maxPool(activated, 2, 1)).toEqual([
      [4, 2.5, 7],
      [6, 6, 7],
    ]);
    // 3x3 window stride 1 -> 1x2 output
    expect(maxPool(map, 3, 1)).toEqual([[6, 7]]);

    expect(flatten(activated)).toEqual([0, 0, 2.5, 0, 4, 0, 1.5, 7, 0, 6, 0, 3]);

    const stats = tensorStatistics(activated);
    expect(stats.shape).toEqual({ rows: 3, cols: 4 });
    expect(stats.count).toBe(12);
    expect(stats.min).toBe(0);
    expect(stats.max).toBe(7);
    expect(stats.sum).toBe(24);
    expect(stats.mean).toBe(2);
    expect(stats.nonzero).toBe(6);
  });

  it("handles edge cases: 1x1 matrices, rectangular inputs, negative-only pooling, and -0 normalization", () => {
    expect(crossCorrelate([[5]], [[-2]])).toEqual([[-10]]);
    expect(crossCorrelate([[0]], [[-1]])).toEqual([[0]]);
    expect(Object.is(crossCorrelate([[0]], [[-1]])[0]?.[0], 0)).toBe(true);
    expect(maxPool([[-9, -4], [-7, -2]], 2, 2)).toEqual([[-2]]);
    expect(tensorShape([[1, 2, 3]])).toEqual({ rows: 1, cols: 3 });
  });

  it("rejects invalid dimensions, non-finite inputs, ragged matrices, overflow, and out-of-bounds indices", () => {
    const valid3x3: Matrix = [
      [1, 2, 3],
      [4, 5, 6],
      [7, 8, 9],
    ];
    const kernel3x3: Matrix = [
      [1, 0, -1],
      [1, 0, -1],
      [1, 0, -1],
    ];

    // Empty / ragged
    expect(() => tensorShape([])).toThrow(MatrixError);
    expect(() => tensorShape([[]])).toThrow(MatrixError);
    expect(() => tensorShape([[1, 2], [3]])).toThrow(MatrixError);

    // NaN / Infinity
    expect(() => crossCorrelate([[Number.NaN]], [[1]])).toThrow(MatrixError);
    expect(() => crossCorrelate([[1]], [[Number.POSITIVE_INFINITY]])).toThrow(MatrixError);
    expect(() => relu([[Number.NEGATIVE_INFINITY]])).toThrow(MatrixError);

    // Numerical overflow during multiplication / summation
    expect(() => crossCorrelate([[1e308]], [[10]])).toThrow(MatrixError);

    // Kernel larger than input with valid padding
    expect(() => crossCorrelate([[1, 2], [3, 4]], kernel3x3, { padding: "valid" })).toThrow(MatrixError);
    expect(() => maxPool([[1, 2], [3, 4]], 3, 1)).toThrow(MatrixError);

    // Invalid stride / window / padding
    expect(() => convolutionLayout(valid3x3, kernel3x3, { stride: 0 })).toThrow(MatrixError);
    expect(() => convolutionLayout(valid3x3, kernel3x3, { stride: 1.5 })).toThrow(MatrixError);
    expect(() => convolutionLayout(valid3x3, kernel3x3, { stride: -1 })).toThrow(MatrixError);
    expect(() => maxPool(valid3x3, 0, 1)).toThrow(MatrixError);
    expect(() => maxPool(valid3x3, 2, 0)).toThrow(MatrixError);
    expect(() => padMatrix(valid3x3, -1)).toThrow(MatrixError);
    expect(() => outputDimension(2, 3, 1, 0)).toThrow(MatrixError);

    // Out-of-bounds cell inspection
    expect(() => inspectCell(valid3x3, kernel3x3, 1, 0)).toThrow(MatrixError);
    expect(() => inspectCell(valid3x3, kernel3x3, -1, 0)).toThrow(MatrixError);
  });

  it("inspects exact max-pooling windows including odd-dimension floor rule and negative-only patches", () => {
    // 5x5 matrix with 2x2 stride 2 -> 2x2 pooled output (row 4 and col 4 discarded)
    const odd5x5: Matrix = [
      [1, 3, 2, 4, 99],
      [5, 2, 8, 1, 99],
      [-9, -4, 0, 6, 99],
      [-7, -2, 3, 5, 99],
      [99, 99, 99, 99, 99],
    ];
    const pooled = maxPool(odd5x5, 2, 2);
    expect(pooled).toEqual([
      [5, 8],
      [-2, 6],
    ]);

    const topLeft = inspectMaxPoolCell(odd5x5, 0, 0, 2, 2);
    expect(topLeft.maxValue).toBe(5);
    expect(topLeft.winnerRow).toBe(1);
    expect(topLeft.winnerCol).toBe(0);
    expect(topLeft.cells).toHaveLength(4);
    expect(topLeft.cells.filter((c) => c.isMax)).toHaveLength(1);

    const bottomLeft = inspectMaxPoolCell(odd5x5, 1, 0, 2, 2);
    expect(bottomLeft.maxValue).toBe(-2);
    expect(bottomLeft.winnerRow).toBe(3);
    expect(bottomLeft.winnerCol).toBe(1);

    expect(() => inspectMaxPoolCell(odd5x5, 2, 0, 2, 2)).toThrow(MatrixError);
  });

  it("computes denseForward and numerically stable softmax with strict input validation", () => {
    const out = denseForward([2, -1], [[0.5, 2], [-1, 3]], [0.25, -0.5]);
    // [2*0.5 + (-1)*2 + 0.25, 2*(-1) + (-1)*3 - 0.5] = [-0.75, -5.5]
    expect(out[0]).toBeCloseTo(-0.75, 12);
    expect(out[1]).toBeCloseTo(-5.5, 12);

    const probs = softmax([1000, 1001, 1002]);
    const sum = probs.reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1, 12);
    expect((probs[2] ?? 0) > (probs[1] ?? 0) && (probs[1] ?? 0) > (probs[0] ?? 0)).toBe(true);

    expect(() => denseForward([], [[1]], [0])).toThrow(MatrixError);
    expect(() => denseForward([1, 2], [[1]], [0])).toThrow(MatrixError);
    expect(() => denseForward([Number.NaN], [[1]], [0])).toThrow(MatrixError);
    expect(() => denseForward([1], [[1]], [0, 1])).toThrow(MatrixError);
    expect(() => softmax([])).toThrow(MatrixError);
    expect(() => softmax([1, Number.POSITIVE_INFINITY])).toThrow(MatrixError);
  });

  it("runs deterministic illustrative 8-6-3 fully connected network without real class labels", () => {
    const vec = Array.from({ length: 24 }, (_, i) => (i - 8) * 0.25);
    const first = runIllustrativeNetwork(vec);
    const second = runIllustrativeNetwork(vec);

    expect(first).toEqual(second);
    expect(first.inputs).toHaveLength(8);
    expect(first.hidden).toHaveLength(6);
    expect(first.outputs).toHaveLength(3);
    expect(first.normalizedOutputs.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    expect(first.outputs.map((o) => o.label)).toEqual([...ILLUSTRATIVE_OUTPUT_LABELS]);
    expect(first.outputs.map((o) => o.label.toLowerCase())).not.toContain("rocket");
    expect(first.outputs.map((o) => o.label.toLowerCase())).not.toContain("airplane");
    expect(first.outputs.map((o) => o.label.toLowerCase())).not.toContain("car");
    for (const h of first.hidden) {
      expect(h.activation).toBe(Math.max(0, h.preActivation));
    }
    expect(() => groupFeatureVector([])).toThrow(MatrixError);
    expect(() => groupFeatureVector([1, Number.NaN])).toThrow(MatrixError);
  });
});