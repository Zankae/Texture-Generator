import {
  formatResolutionLabel,
  type TextureResolution,
  type TextureStyle,
} from '../engine/schema';
import { isConstrainedGpuDevice } from '../engine/webglGrassEngine';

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
 */
export class FlipbookSheetAssembler {
  public readonly canvas: HTMLCanvasElement;
  public readonly ctx: CanvasRenderingContext2D;
  public readonly layout: FlipbookLayout;
  private readonly pixelated: boolean;

  constructor(targetRes: number, frameCount: number, pixelated: boolean, hasAlpha = false) {
    this.layout = computeSafeFlipbookLayout(targetRes, frameCount);
    this.pixelated = pixelated;
    this.canvas = document.createElement('canvas');
    this.canvas.width = this.layout.sheetWidth;
    this.canvas.height = this.layout.sheetHeight;
    const ctx = this.canvas.getContext('2d', { alpha: hasAlpha });
    if (!ctx) {
      throw new Error('Could not initialize 2D canvas for flipbook sprite sheet.');
    }
    ctx.imageSmoothingEnabled = !pixelated;
    if (!hasAlpha) {
      ctx.fillStyle = '#0a1206';
      ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    }
    this.ctx = ctx;
  }

  public async drawFrameBlob(frameIndex: number, blob: Blob): Promise<void> {
    const col = frameIndex % this.layout.cols;
    const row = Math.floor(frameIndex / this.layout.cols);
    const dx = col * this.layout.frameSize;
    const dy = row * this.layout.frameSize;

    this.ctx.imageSmoothingEnabled = !this.pixelated;

    if (typeof createImageBitmap === 'function') {
      const bmp = await createImageBitmap(blob);
      try {
        this.ctx.drawImage(bmp, dx, dy, this.layout.frameSize, this.layout.frameSize);
      } finally {
        bmp.close();
      }
      return;
    }

    const url = URL.createObjectURL(blob);
    try {
      const img = await new Promise<HTMLImageElement>((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = () => reject(new Error('Failed to decode frame PNG'));
        el.src = url;
      });
      this.ctx.drawImage(img, dx, dy, this.layout.frameSize, this.layout.frameSize);
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  public async toPngBlob(): Promise<Blob | null> {
    return new Promise<Blob | null>((resolve) => {
      if (this.canvas.toBlob) {
        this.canvas.toBlob((b) => resolve(b), 'image/png');
      } else {
        resolve(null);
      }
    });
  }

  public dispose(): void {
    this.canvas.width = 0;
    this.canvas.height = 0;
  }
}
