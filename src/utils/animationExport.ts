import {
  formatResolutionLabel,
  type TextureResolution,
  type TextureStyle,
} from '../engine/schema';
import { isConstrainedGpuDevice } from '../engine/webglGrassEngine';
import { encodeStreamingRgbaToFormat, transformRgbaBufferInPlace } from './exportFormats';

export type AnimationExportFormat = 'sequence' | 'flipbook' | 'both';

export const ANIM_PLAYBACK_FPS_OPTIONS = [8, 12, 16, 24, 30] as const;

export interface AnimationExportOptions {
  enabled: boolean;
  frameCount: number;
  fps: number;
  format: AnimationExportFormat;
}

export const ANIMATION_FRAME_PRESETS = [4, 8, 12, 16, 24, 32] as const;

export const ANIMATION_FPS_PRESETS = [8, 12, 16, 24] as const;

export const MAX_FLIPBOOK_SHEET_DIM = isConstrainedGpuDevice() ? 4096 : 8192;

export interface FlipbookGrid {
  cols: number;
  rows: number;
}

export function computeFlipbookGrid(frameCount: number): FlipbookGrid {
  const n = Math.max(1, Math.round(frameCount));
  switch (n) {
    case 4:
      return { cols: 2, rows: 2 };
    case 8:
      return { cols: 4, rows: 2 };
    case 12:
      return { cols: 4, rows: 3 };
    case 16:
      return { cols: 4, rows: 4 };
    case 24:
      return { cols: 6, rows: 4 };
    case 32:
      return { cols: 8, rows: 4 };
    default: {
      const cols = Math.ceil(Math.sqrt(n));
      const rows = Math.ceil(n / cols);
      return { cols, rows };
    }
  }
}

export interface FlipbookLayout {
  cols: number;
  rows: number;
  frameSize: number;
  sheetWidth: number;
  sheetHeight: number;
  downscaled: boolean;
}

export function computeSafeFlipbookLayout(
  targetRes: number,
  frameCount: number,
  maxSheetDim = MAX_FLIPBOOK_SHEET_DIM
): FlipbookLayout {
  const { cols, rows } = computeFlipbookGrid(frameCount);
  const maxAllowedFrame = Math.max(
    16,
    Math.floor(Math.min(maxSheetDim / cols, maxSheetDim / rows))
  );
  // Keep exact targetRes if it fits cleanly; otherwise snap down to a clean power-of-2 / multiple of 16
  let frameSize = targetRes;
  let downscaled = false;
  if (frameSize > maxAllowedFrame) {
    downscaled = true;
    const pow2 = Math.pow(2, Math.floor(Math.log2(maxAllowedFrame)));
    frameSize = Math.max(16, pow2);
  }
  return {
    cols,
    rows,
    frameSize,
    sheetWidth: cols * frameSize,
    sheetHeight: rows * frameSize,
    downscaled,
  };
}

export function formatExportFolderName(
  tierIndex: number,
  style: TextureStyle,
  resolution: TextureResolution
): string {
  const resTag = formatResolutionLabel(resolution);
  return `LOD${tierIndex}_${style}_${resTag}`;
}

/**
 * Convert a normalized loop phase into a frame index.
 * The epsilon absorbs float error: (2 / 24) * 24 evaluates just below 2, and a bare Math.floor
 * then reported the previous frame, which left frame stepping stuck on 12- and 24-frame loops.
 */
export function phaseToFrameIndex(phase: number, frameCount: number): number {
  const count = Math.max(1, Math.round(frameCount));
  const wrapped = ((phase % 1) + 1) % 1;
  return Math.floor(wrapped * count + 1e-6) % count;
}

export function formatFrameIndex(frameIndexZeroBased: number, totalFrames: number): string {
  const digits = Math.max(2, String(totalFrames).length);
  return String(frameIndexZeroBased + 1).padStart(digits, '0');
}

export function formatSequenceFramePath(opts: {
  tierFolder: string;
  assetPrefix?: string;
  channel: string;
  includeChannelSubfolder: boolean;
  frameIndex: number;
  totalFrames: number;
  ext?: string;
}): string {
  const prefix = opts.assetPrefix ?? 'texture';
  const ext = opts.ext ?? 'png';
  const f = formatFrameIndex(opts.frameIndex, opts.totalFrames);
  if (opts.includeChannelSubfolder) {
    return `${opts.tierFolder}/${opts.channel}/${prefix}_${opts.channel}_frame_${f}.${ext}`;
  }
  const chTag = opts.channel === 'albedo' ? '' : `_${opts.channel}`;
  return `${opts.tierFolder}/${prefix}${chTag}_frame_${f}.${ext}`;
}

export function formatFlipbookPath(opts: {
  tierFolder: string;
  assetPrefix?: string;
  channel: string;
  includeChannelSuffix: boolean;
  cols: number;
  rows: number;
  ext?: string;
}): string {
  const prefix = opts.assetPrefix ?? 'texture';
  const ext = opts.ext ?? 'png';
  const chTag = opts.includeChannelSuffix ? `_${opts.channel}` : '';
  return `${opts.tierFolder}/${prefix}_flipbook_${opts.cols}x${opts.rows}${chTag}.${ext}`;
}

/**
 * Helper for assembling a single flipbook sprite sheet canvas frame-by-frame
 * without holding all full-resolution frame bitmaps in memory at once.
 *
 * The sheet canvas is always opaque. A 2D canvas stores premultiplied pixels, so drawing a Unity
 * MaskMap (smoothness in alpha) through it would crush the AO channel. MaskMap sheets are instead
 * assembled from opaque ORM frames and remapped losslessly while encoding.
 */
export class FlipbookSheetAssembler {
  public readonly layout: FlipbookLayout;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;

  constructor(
    targetRes: number,
    frameCount: number,
    pixelated: boolean,
    private readonly remapOrmToUnityMask = false
  ) {
    this.layout = computeSafeFlipbookLayout(targetRes, frameCount);
    this.canvas = document.createElement('canvas');
    this.canvas.width = this.layout.sheetWidth;
    this.canvas.height = this.layout.sheetHeight;
    const ctx = this.canvas.getContext('2d', { alpha: false });
    if (!ctx) {
      throw new Error('Could not initialize 2D canvas for flipbook sprite sheet.');
    }
    ctx.imageSmoothingEnabled = !pixelated;
    ctx.imageSmoothingQuality = 'high';
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    this.ctx = ctx;
  }

  public async drawFrameBlob(frameIndex: number, blob: Blob): Promise<void> {
    const { cols, frameSize } = this.layout;
    const dx = (frameIndex % cols) * frameSize;
    const dy = Math.floor(frameIndex / cols) * frameSize;
    const bitmap = await createImageBitmap(blob);
    try {
      this.ctx.drawImage(bitmap, dx, dy, frameSize, frameSize);
    } finally {
      bitmap.close();
    }
  }

  public async toBlob(mime = 'image/png', quality?: number): Promise<Blob | null> {
    if (this.remapOrmToUnityMask) {
      const { width, height } = this.canvas;
      return encodeStreamingRgbaToFormat({
        width,
        height,
        format: 'png8',
        quality: 1,
        hasAlpha: true,
        isGrayscale: false,
        produceTopDownRgbaStrip: (topRowY, rows) => {
          const { data } = this.ctx.getImageData(0, topRowY, width, rows);
          const rgba = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
          transformRgbaBufferInPlace(rgba, 'orm_to_unity_mask');
          return rgba;
        },
      });
    }
    return new Promise<Blob | null>((resolve) => {
      this.canvas.toBlob((b) => resolve(b), mime, quality);
    });
  }

  public dispose(): void {
    this.canvas.width = 0;
    this.canvas.height = 0;
  }
}
