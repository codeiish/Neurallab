import type { Matrix, Shape } from "../types";
import { MatrixError } from "../math";
export const MAX_WORKING_DIMENSION = 64;
export const IMAGE_TYPES = ["image/png", "image/jpeg", "image/webp"] as const;
export function workingDimensions(
  width: number,
  height: number,
  maximum = MAX_WORKING_DIMENSION,
): Shape {
  if (
    ![width, height, maximum].every((v) => Number.isSafeInteger(v) && v > 0) ||
    maximum > MAX_WORKING_DIMENSION
  )
    throw new MatrixError(
      "Image dimensions must be positive integers; working size cannot exceed 64.",
    );
  const scale = Math.min(1, maximum / Math.max(width, height));
  return {
    rows: Math.max(1, Math.round(height * scale)),
    cols: Math.max(1, Math.round(width * scale)),
  };
}
/** Rec.601 luminance; alpha is composited against white before normalization. */
export function rgbaToMatrix(pixels: ArrayLike<number>, width: number, height: number): Matrix {
  if (
    ![width, height].every((v) => Number.isSafeInteger(v) && v > 0) ||
    pixels.length !== width * height * 4
  )
    throw new MatrixError("RGBA pixel count does not match image dimensions.");
  for (let i = 0; i < pixels.length; i++) {
    const v = pixels[i];
    if (v === undefined || !Number.isFinite(v) || v < 0 || v > 255)
      throw new MatrixError("RGBA channels must be finite values in [0,255].");
  }
  return Array.from({ length: height }, (_, r) =>
    Array.from({ length: width }, (_, c) => {
      const i = (r * width + c) * 4;
      const red = pixels[i],
        green = pixels[i + 1],
        blue = pixels[i + 2],
        alpha = pixels[i + 3];
      if (red === undefined || green === undefined || blue === undefined || alpha === undefined)
        throw new MatrixError("Incomplete RGBA pixel.");
      const a = alpha / 255;
      return Math.min(
        1,
        Math.max(0, ((0.299 * red + 0.587 * green + 0.114 * blue) / 255) * a + 1 - a),
      );
    }),
  );
}
export interface LoadedImage {
  matrix: Matrix;
  original: Shape;
  name: string;
  source: Blob | null;
}
export async function loadImage(file: File): Promise<LoadedImage> {
  if (!IMAGE_TYPES.some((type) => type === file.type))
    throw new MatrixError("Choose a PNG, JPEG or WebP image.");
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    await new Promise<void>((resolve, reject) => {
      image.onload = () => resolve();
      image.onerror = () => reject(new MatrixError("This image could not be decoded."));
      image.src = url;
    });
    const size = workingDimensions(image.naturalWidth, image.naturalHeight);
    const canvas = document.createElement("canvas");
    canvas.width = size.cols;
    canvas.height = size.rows;
    const context = canvas.getContext("2d");
    if (!context) throw new MatrixError("Canvas image processing is unavailable in this browser.");
    // Composite before resizing so transparent RGB cannot bleed into visible pixels.
    context.fillStyle = "white";
    context.fillRect(0, 0, size.cols, size.rows);
    context.imageSmoothingEnabled = true;
    context.imageSmoothingQuality = "high";
    context.drawImage(image, 0, 0, size.cols, size.rows);
    return {
      matrix: rgbaToMatrix(
        context.getImageData(0, 0, size.cols, size.rows).data,
        size.cols,
        size.rows,
      ),
      original: { rows: image.naturalHeight, cols: image.naturalWidth },
      name: file.name,
      source: file,
    };
  } finally {
    URL.revokeObjectURL(url);
  }
}
/** Geometric calibration image, not a trained-model input or prediction. */
export function sampleMatrix(size = 16): Matrix {
  if (!Number.isSafeInteger(size) || size < 3 || size > 64)
    throw new MatrixError("Calibration size must be 3–64.");
  return Array.from({ length: size }, (_, r) =>
    Array.from({ length: size }, (_, c) => {
      const inside = r >= size / 4 && r < (size * 3) / 4 && c >= size / 4 && c < (size * 3) / 4;
      return inside ? 0.9 : 0.1 + (0.15 * c) / (size - 1);
    }),
  );
}
