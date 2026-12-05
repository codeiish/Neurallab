import { describe, expect, it } from "vitest";

import { arrayBufferToBase64, modelGeometry } from "@/lib/api/preprocess";
import { MatrixError } from "@/lib/cnn/math";

describe("classification preprocessing contract v1", () => {
  it("resizes the shortest side to 256 and center-crops 224 for landscape images", () => {
    expect(modelGeometry(1920, 1080)).toEqual({
      resizedWidth: 455,
      resizedHeight: 256,
      cropX: 115,
      cropY: 16,
    });
  });

  it("uses the same geometry for portrait and square images", () => {
    expect(modelGeometry(1080, 1920)).toEqual({
      resizedWidth: 256,
      resizedHeight: 455,
      cropX: 16,
      cropY: 115,
    });
    expect(modelGeometry(640, 640)).toEqual({
      resizedWidth: 256,
      resizedHeight: 256,
      cropX: 16,
      cropY: 16,
    });
  });

  it("rejects invalid dimensions and unsafe extreme aspect ratios", () => {
    expect(() => modelGeometry(0, 100)).toThrow(MatrixError);
    expect(() => modelGeometry(100.5, 100)).toThrow(MatrixError);
    expect(() => modelGeometry(100_000, 1)).toThrow(MatrixError);
  });

  it("encodes bytes as base64 without a data URL prefix", () => {
    const bytes = new TextEncoder().encode("hello");
    expect(arrayBufferToBase64(bytes.buffer)).toBe("aGVsbG8=");
  });
});
