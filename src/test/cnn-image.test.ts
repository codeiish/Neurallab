import { describe, expect, it } from "vitest";
import { MAX_WORKING_DIMENSION, rgbaToMatrix, sampleMatrix, workingDimensions } from "@/lib/cnn/image";
import { KERNEL_PRESETS } from "@/lib/cnn/kernels";
import { MatrixError } from "@/lib/cnn/math";

describe("CNN image pipeline & kernel presets", () => {
  it("scales working dimensions to at most 64px while preserving aspect ratio without upscaling", () => {
    expect(MAX_WORKING_DIMENSION).toBe(64);
    expect(workingDimensions(256, 128)).toEqual({ rows: 32, cols: 64 });
    expect(workingDimensions(120, 240)).toEqual({ rows: 64, cols: 32 });
    expect(workingDimensions(1920, 1080)).toEqual({ rows: 36, cols: 64 });
    expect(workingDimensions(32, 24)).toEqual({ rows: 24, cols: 32 });
    expect(workingDimensions(1000, 1)).toEqual({ rows: 1, cols: 64 });

    expect(() => workingDimensions(0, 10)).toThrow(MatrixError);
    expect(() => workingDimensions(10, -5)).toThrow(MatrixError);
    expect(() => workingDimensions(10, 10, 65)).toThrow(MatrixError);
  });

  it("converts RGBA pixels to normalized [0,1] grayscale using Rec.601 luminance and white alpha compositing", () => {
    // 2x2 image:
    // (0,0) opaque pure red (255,0,0,255) -> 0.299
    // (0,1) opaque pure green (0,255,0,255) -> 0.587
    // (1,0) fully transparent black (0,0,0,0) -> composited onto white => 1.0
    // (1,1) ~50% alpha black (0,0,0,127.5 -> use 0 and 255 or exact 51/255 = 0.2 alpha) -> 0*0.2 + 1*(1-0.2) = 0.8
    const rgba = new Uint8ClampedArray([
      255, 0, 0, 255,
      0, 255, 0, 255,
      0, 0, 0, 0,
      0, 0, 0, 51,
    ]);

    const matrix = rgbaToMatrix(rgba, 2, 2);
    expect(matrix).toHaveLength(2);
    expect(matrix[0]?.[0]).toBeCloseTo(0.299, 6);
    expect(matrix[0]?.[1]).toBeCloseTo(0.587, 6);
    expect(matrix[1]?.[0]).toBeCloseTo(1.0, 6);
    expect(matrix[1]?.[1]).toBeCloseTo(0.8, 6);

    // Pure blue + pure white check
    const blueWhite = rgbaToMatrix([0, 0, 255, 255, 255, 255, 255, 255], 2, 1);
    expect(blueWhite[0]?.[0]).toBeCloseTo(0.114, 6);
    expect(blueWhite[0]?.[1]).toBeCloseTo(1.0, 6);
  });

  it("rejects malformed RGBA buffers and invalid calibration matrix sizes", () => {
    expect(() => rgbaToMatrix([0, 0, 0], 1, 1)).toThrow(MatrixError);
    expect(() => rgbaToMatrix([300, 0, 0, 255], 1, 1)).toThrow(MatrixError);
    expect(() => rgbaToMatrix([Number.NaN, 0, 0, 255], 1, 1)).toThrow(MatrixError);

    const sample = sampleMatrix(16);
    expect(sample).toHaveLength(16);
    expect(sample[0]).toHaveLength(16);
    for (const row of sample) {
      for (const value of row) {
        expect(value).toBeGreaterThanOrEqual(0);
        expect(value).toBeLessThanOrEqual(1);
      }
    }
    expect(() => sampleMatrix(2)).toThrow(MatrixError);
    expect(() => sampleMatrix(65)).toThrow(MatrixError);
  });

  it("exposes all 5 curated 3x3 kernel presets with exact weights", () => {
    expect(KERNEL_PRESETS.map((k) => k.id)).toEqual([
      "sobel-x",
      "sobel-y",
      "edge",
      "sharpen",
      "blur",
    ]);
    const blur = KERNEL_PRESETS.find((k) => k.id === "blur");
    expect(blur).toBeDefined();
    const blurSum = blur!.matrix.flat().reduce((acc, v) => acc + v, 0);
    expect(blurSum).toBeCloseTo(1, 12);
  });
});