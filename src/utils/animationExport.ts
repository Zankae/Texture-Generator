import {
  formatResolutionLabel,
  type DetailLevel,
  type PbrMapChannel,
  type TextureResolution,
} from '../engine/schema';

export type AnimationExportFormat = 'sequence' | 'flipbook' | 'both';

export type AnimPreviewQuality = 'draft' | 'balanced' | 'high' | 'full';

export interface AnimPreviewQualityOption {
  id: AnimPreviewQuality;
  label: string;
  shortLabel: string;
  maxRes: number;
  description: string;
}

export const ANIM_PREVIEW_QUALITY_OPTIONS: readonly AnimPreviewQualityOption[] = [
  {
    id: 'draft',
    label: 'Draft (256px)',
    shortLabel: '256',
    maxRes: 256,
    description: 'Fastest bake — ideal for iPad, mobile & rapid motion tuning',
  },
  {
    id: 'balanced',
    label: 'Balanced (512px)',
    shortLabel: '512',
    maxRes: 512,
    description: 'Crisp & fast baked viewport preview',
  },
  {
    id: 'high',
    label: 'High (1K)',
    shortLabel: '1K',
    maxRes: 1024,
    description: 'Sharp desktop viewport preview',
  },
  {
    id: 'full',
    label: 'Full',
    shortLabel: 'Full',
    maxRes: 2048,
    description: 'Matches workspace up to safe GPU memory limit (export always uses full resolution)',
  },
];

export const ANIM_PLAYBACK_FPS_OPTIONS = [8, 12, 16, 24, 30] as const;

export function getDefaultAnimPreviewQuality(): AnimPreviewQuality {
  if (typeof window !== 'undefined' && typeof window.matchMedia === 'function') {
    if (window.matchMedia('(pointer: coarse)').matches) {
      return 'draft';
    }
  }
  return 'balanced';
}

/**
 * Compute a safe GPU texture resolution for baking an animation loop into VRAM.
 * Automatically stays within a conservative 160 MB RGBA8 frame-cache budget so
 * desktop browsers and iPad Pro / mobile GPUs never hit OOM or context loss.
 * Note: PNG Flipbook and ZIP exports ignore preview quality and always render full resolution.
 */
export function computeAnimBakeResolution(opts: {
  quality: AnimPreviewQuality;
  detailLevel: DetailLevel;
  workspaceRes: TextureResolution;
  frameCount: number;
  maxGpuRes: number;
  pixelSize?: number;
}): number {
  const qualityOpt =
    ANIM_PREVIEW_QUALITY_OPTIONS.find((o) => o.id === opts.quality) ??
    ANIM_PREVIEW_QUALITY_OPTIONS[1];

  const baseTarget =
    opts.detailLevel === 'low'
      ? Math.max(16, Math.round(opts.workspaceRes / Math.max(1, Math.round(opts.pixelSize ?? 1))))
      : opts.workspaceRes;

  let res = Math.min(baseTarget, qualityOpt.maxRes, opts.maxGpuRes);

  // Enforce a safe 160 MB VRAM budget across all cached RGBA8 frames
  const maxBytes = 160 * 1024 * 1024;
  const frames = Math.max(1, opts.frameCount);
  while (res > 128 && frames * res * res * 4 > maxBytes) {
    res = Math.max(128, Math.floor(res / 2));
  }
  return Math.max(16, res);
}

export interface AnimationExportOptions {
  enabled: boolean;
  frameCount: number;
  fps: number;
  format: AnimationExportFormat;
}

export const ANIMATION_FRAME_PRESETS = [4, 8, 12, 16, 24, 32] as const;

export const ANIMATION_FPS_PRESETS = [8, 12, 16, 24] as const;

export const MAX_FLIPBOOK_SHEET_DIM = 8192;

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

export function formatLodFolderName(
  lodIndex: number,
  detailLevel: DetailLevel,
  resolution: TextureResolution
): string {
  const resTag = formatResolutionLabel(resolution);
  return `LOD${lodIndex}_${detailLevel}_${resTag}`;
}

export function formatFrameIndex(frameIndexZeroBased: number, totalFrames: number): string {
  const digits = Math.max(2, String(totalFrames).length);
  return String(frameIndexZeroBased + 1).padStart(digits, '0');
}

export function formatSequenceFramePath(opts: {
  lodFolder: string;
  channel: PbrMapChannel;
  includeChannelSubfolder: boolean;
  frameIndex: number;
  totalFrames: number;
}): string {
  const f = formatFrameIndex(opts.frameIndex, opts.totalFrames);
  if (opts.includeChannelSubfolder) {
    return `${opts.lodFolder}/${opts.channel}/grass_${opts.channel}_frame_${f}.png`;
  }
  const chTag = opts.channel === 'albedo' ? '' : `_${opts.channel}`;
  return `${opts.lodFolder}/grass${chTag}_frame_${f}.png`;
}

export function formatFlipbookPath(opts: {
  lodFolder: string;
  channel: PbrMapChannel;
  includeChannelSuffix: boolean;
  cols: number;
  rows: number;
}): string {
  const chTag = opts.includeChannelSuffix ? `_${opts.channel}` : '';
  return `${opts.lodFolder}/grass_flipbook_${opts.cols}x${opts.rows}${chTag}.png`;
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

  constructor(targetRes: number, frameCount: number, pixelated: boolean) {
    this.layout = computeSafeFlipbookLayout(targetRes, frameCount);
    this.pixelated = pixelated;
    this.canvas = document.createElement('canvas');
    this.canvas.width = this.layout.sheetWidth;
    this.canvas.height = this.layout.sheetHeight;
    const ctx = this.canvas.getContext('2d', { alpha: false });
    if (!ctx) {
      throw new Error('Could not initialize 2D canvas for flipbook sprite sheet.');
    }
    ctx.imageSmoothingEnabled = !pixelated;
    ctx.fillStyle = '#0a1206';
    ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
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
