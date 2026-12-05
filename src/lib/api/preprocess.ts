import { MatrixError } from "@/lib/cnn/math";

export const MODEL_IMAGE_SIZE = 224;
export const MODEL_RESIZE_SHORTEST_SIDE = 256;
export const MAX_MODEL_IMAGE_BYTES = 5 * 1024 * 1024;

export interface ModelGeometry {
  resizedWidth: number;
  resizedHeight: number;
  cropX: number;
  cropY: number;
}

export function modelGeometry(width: number, height: number): ModelGeometry {
  if (![width, height].every((value) => Number.isSafeInteger(value) && value > 0)) {
    throw new MatrixError("Image dimensions must be positive integers.");
  }
  const scale = MODEL_RESIZE_SHORTEST_SIDE / Math.min(width, height);
  const resizedWidth = Math.max(MODEL_RESIZE_SHORTEST_SIDE, Math.round(width * scale));
  const resizedHeight = Math.max(MODEL_RESIZE_SHORTEST_SIDE, Math.round(height * scale));
  if (Math.max(resizedWidth, resizedHeight) > 16_384 || resizedWidth * resizedHeight > 40_000_000) {
    throw new MatrixError("Image aspect ratio is too extreme for safe model preprocessing.");
  }
  return {
    resizedWidth,
    resizedHeight,
    cropX: Math.floor((resizedWidth - MODEL_IMAGE_SIZE) / 2),
    cropY: Math.floor((resizedHeight - MODEL_IMAGE_SIZE) / 2),
  };
}

export function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  const chunkSize = 0x8000;
  for (let offset = 0; offset < bytes.length; offset += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + chunkSize));
  }
  return btoa(binary);
}

function decodeImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () =>
      reject(new MatrixError("This image could not be decoded for classification."));
    image.src = url;
  });
}

function canvasBlob(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new MatrixError("The 224×224 RGB PNG could not be encoded."));
    }, "image/png");
  });
}

/** Contract v1: white alpha composite, bilinear shortest-side 256 resize, center crop 224, RGB PNG. */
export async function prepareModelImage(file: Blob): Promise<{ image: string; bytes: number }> {
  const url = URL.createObjectURL(file);
  try {
    const source = await decodeImage(url);
    const geometry = modelGeometry(source.naturalWidth, source.naturalHeight);
    const resized = document.createElement("canvas");
    resized.width = geometry.resizedWidth;
    resized.height = geometry.resizedHeight;
    const resizedContext = resized.getContext("2d");
    if (!resizedContext)
      throw new MatrixError("Canvas image processing is unavailable in this browser.");
    resizedContext.fillStyle = "white";
    resizedContext.fillRect(0, 0, resized.width, resized.height);
    resizedContext.imageSmoothingEnabled = true;
    resizedContext.imageSmoothingQuality = "low";
    resizedContext.drawImage(source, 0, 0, resized.width, resized.height);

    const cropped = document.createElement("canvas");
    cropped.width = MODEL_IMAGE_SIZE;
    cropped.height = MODEL_IMAGE_SIZE;
    const croppedContext = cropped.getContext("2d");
    if (!croppedContext)
      throw new MatrixError("Canvas image processing is unavailable in this browser.");
    croppedContext.fillStyle = "white";
    croppedContext.fillRect(0, 0, cropped.width, cropped.height);
    croppedContext.drawImage(
      resized,
      geometry.cropX,
      geometry.cropY,
      MODEL_IMAGE_SIZE,
      MODEL_IMAGE_SIZE,
      0,
      0,
      MODEL_IMAGE_SIZE,
      MODEL_IMAGE_SIZE,
    );

    const png = await canvasBlob(cropped);
    if (png.size > MAX_MODEL_IMAGE_BYTES)
      throw new MatrixError("Encoded model image exceeds 5 MB.");
    return { image: arrayBufferToBase64(await png.arrayBuffer()), bytes: png.size };
  } finally {
    URL.revokeObjectURL(url);
  }
}
