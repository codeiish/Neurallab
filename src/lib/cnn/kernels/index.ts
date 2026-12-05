import type { Matrix } from '../types';
export interface KernelPreset { id: string; name: string; matrix: Matrix }
export const KERNEL_PRESETS: readonly KernelPreset[] = [
  { id: 'sobel-x', name: 'Sobel X', matrix: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]] },
  { id: 'sobel-y', name: 'Sobel Y', matrix: [[-1, -2, -1], [0, 0, 0], [1, 2, 1]] },
  { id: 'edge', name: 'Edge Detection', matrix: [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]] },
  { id: 'sharpen', name: 'Sharpen', matrix: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]] },
  { id: 'blur', name: 'Blur', matrix: [[1/9, 1/9, 1/9], [1/9, 1/9, 1/9], [1/9, 1/9, 1/9]] },
];
