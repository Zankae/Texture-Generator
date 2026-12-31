import {
  encodeStreamingPng,
  packRgbaStripToPngScanlines,
  type PngBitDepth,
  type PngColorType,
} from './streamingPngEncoder';
import { nextFrame } from './frameScheduler';

export type ExportImageFormat = 'png8' | 'png16' | 'webp' | 'jpeg' | 'tga';
export type NormalConvention = 'opengl' | 'directx';
export type ChannelPackMode = 'none' | 'orm' | 'unity_mask' | 'godot_orm';

export interface ExportFormatOptions {
  format: ExportImageFormat;
  /** 0.6..1.0 used for WebP & JPEG */
  quality: number;
  normalConvention: NormalConvention;
  channelPack: ChannelPackMode;
}

export const DEFAULT_EXPORT_FORMAT_OPTIONS: ExportFormatOptions = {
  format: 'png8',
  quality: 0.92,
  normalConvention: 'opengl',
  channelPack: 'none',
};

export interface ExportFormatInfo {
  id: ExportImageFormat;
  label: string;
  shortLabel: string;
  ext: string;
  mime: string;
  hasQuality: boolean;
  supportsAlpha: boolean;
  description: string;
}

export const EXPORT_FORMAT_LIST: ExportFormatInfo[] = [
  {
    id: 'png8',
    label: 'PNG (8-bit)',
    shortLabel: 'PNG 8',
    ext: 'png',
    mime: 'image/png',
    hasQuality: false,
    supportsAlpha: true,
    description: 'Lossless 8-bit PNG (universal game & web standard)',
  },
  {
    id: 'png16',
    label: 'PNG (16-bit)',
    shortLabel: 'PNG 16',
    ext: 'png',
    mime: 'image/png',
    hasQuality: false,
    supportsAlpha: true,
    description: 'True 16-bit PNG (65,536-level Height maps + 16-bit PBR)',
  },
  {
    id: 'webp',
    label: 'WebP',
    shortLabel: 'WebP',
    ext: 'webp',
    mime: 'image/webp',
    hasQuality: true,
    supportsAlpha: false,
    description: 'Compact WebP (Unity MaskMap auto-saves as PNG)',
  },
  {
    id: 'jpeg',
    label: 'JPEG',
    shortLabel: 'JPG',
    ext: 'jpg',
    mime: 'image/jpeg',
    hasQuality: true,
    supportsAlpha: false,
    description: 'Compact JPEG (no alpha; Unity MaskMap auto-saves as PNG)',
  },
  {
    id: 'tga',
    label: 'TGA',
    shortLabel: 'TGA',
    ext: 'tga',
    mime: 'image/x-tga',
    hasQuality: false,
    supportsAlpha: true,
    description: 'Uncompressed Truevision TGA (24-bit RGB / 32-bit RGBA)',
  },
];

export const EXPORT_FORMAT_BY_ID: Record<ExportImageFormat, ExportFormatInfo> = {
  png8: EXPORT_FORMAT_LIST[0],
  png16: EXPORT_FORMAT_LIST[1],
  webp: EXPORT_FORMAT_LIST[2],
  jpeg: EXPORT_FORMAT_LIST[3],
  tga: EXPORT_FORMAT_LIST[4],
};

export interface ChannelPackInfo {
  id: ChannelPackMode;
  label: string;
  shortLabel: string;
  fileSuffix: string;
  needsAlpha: boolean;
  channelsSummary: string;
}

export const CHANNEL_PACK_LIST: ChannelPackInfo[] = [
  {
    id: 'none',
    label: 'None',
    shortLabel: 'None',
    fileSuffix: '',
    needsAlpha: false,
    channelsSummary: 'Export individual maps only',
  },
  {
    id: 'orm',
    label: 'Unreal ORM',
    shortLabel: 'ORM',
    fileSuffix: 'ORM',
    needsAlpha: false,
    channelsSummary: 'R: AO · G: Roughness · B: Metallic (0)',
  },
  {
    id: 'unity_mask',
    label: 'Unity MaskMap',
    shortLabel: 'MaskMap',
    fileSuffix: 'MaskMap',
    needsAlpha: true,
    channelsSummary: 'R: Metallic (0) · G: AO · B: Detail (0) · A: Smoothness',
  },
  {
    id: 'godot_orm',
    label: 'Godot ORM',
    shortLabel: 'Godot ORM',
    fileSuffix: 'GodotORM',
    needsAlpha: false,
    channelsSummary: 'R: AO · G: Roughness · B: Metallic (0)',
  },
];

export const CHANNEL_PACK_BY_ID: Record<ChannelPackMode, ChannelPackInfo> = {
  none: CHANNEL_PACK_LIST[0],
  orm: CHANNEL_PACK_LIST[1],
  unity_mask: CHANNEL_PACK_LIST[2],
  godot_orm: CHANNEL_PACK_LIST[3],
};

/**
 * Resolve the effective file format. Unity MaskMap stores smoothness in alpha, which JPEG drops and
 * canvas-encoded WebP corrupts (premultiplied alpha crushes the AO channel), so both become PNG.
 */
export function resolveExportFormatForTarget(
  format: ExportImageFormat,
  needsAlpha: boolean
): ExportImageFormat {
  if (needsAlpha && !EXPORT_FORMAT_BY_ID[format].supportsAlpha) return 'png8';
  return format;
}

let webpEncodeSupport: boolean | null = null;

/** Safari silently returns PNG bytes for `toBlob('image/webp')`, so feature-detect the encoder. */
export function canEncodeWebp(): boolean {
  if (webpEncodeSupport === null) {
    const probe = document.createElement('canvas');
    probe.width = 1;
    probe.height = 1;
    webpEncodeSupport = probe.toDataURL('image/webp').startsWith('data:image/webp');
  }
  return webpEncodeSupport;
}

export function getExportExtension(format: ExportImageFormat, needsAlpha = false): string {
  return EXPORT_FORMAT_BY_ID[resolveExportFormatForTarget(format, needsAlpha)].ext;
}

/**
 * In-place pixel transform for DirectX normal map (-Y: invert G)
 * or Unity MaskMap remapping from GPU ORM buffer `(R=AO, G=Rough, B=0)` -> `(R=0, G=AO, B=0, A=255-Rough)`.
 */
export function transformRgbaBufferInPlace(
  rgba: Uint8Array,
  mode: 'none' | 'invert_g' | 'orm_to_unity_mask'
): void {
  if (mode === 'none') return;
  const len = rgba.byteLength;
  if (mode === 'invert_g') {
    for (let i = 1; i < len; i += 4) {
      rgba[i] = 255 - rgba[i];
    }
  } else if (mode === 'orm_to_unity_mask') {
    for (let i = 0; i < len; i += 4) {
      const ao = rgba[i];
      const rough = rgba[i + 1];
      rgba[i] = 0; // Metallic = 0 for foliage/grass
      rgba[i + 1] = ao; // G = Ambient Occlusion
      rgba[i + 2] = 0; // B = Detail Mask = 0
      rgba[i + 3] = 255 - rough; // A = Smoothness (1 - Roughness)
    }
  }
}

/**
 * Create an 18-byte uncompressed Truevision TGA header (top-left origin so rows can be
 * streamed top-to-bottom without buffering the entire image in RAM!).
 */
export function makeTgaHeader(width: number, height: number, hasAlpha: boolean): Uint8Array<ArrayBuffer> {
  const header = new Uint8Array(18);
  header[2] = 2; // Uncompressed Truecolor image
  header[12] = width & 0xff;
  header[13] = (width >>> 8) & 0xff;
  header[14] = height & 0xff;
  header[15] = (height >>> 8) & 0xff;
  header[16] = hasAlpha ? 32 : 24; // bits per pixel
  // Bit 5 (0x20) = top-to-bottom origin; bits 0..3 = alpha depth (8 or 0)
  header[17] = 0x20 | (hasAlpha ? 8 : 0);
  return header;
}

/** Convert an RGBA strip (with optional vertical flip from WebGL readPixels) into BGR or BGRA bytes */
export function packRgbaStripToTgaPixels(
  rgba: Uint8Array,
  width: number,
  stripHeight: number,
  flipY: boolean,
  hasAlpha: boolean
): Uint8Array<ArrayBuffer> {
  const bpp = hasAlpha ? 4 : 3;
  const out = new Uint8Array(width * stripHeight * bpp);
  const rowStrideIn = width * 4;
  let dst = 0;
  for (let y = 0; y < stripHeight; y++) {
    const srcRow = flipY ? stripHeight - 1 - y : y;
    let src = srcRow * rowStrideIn;
    if (hasAlpha) {
      for (let x = 0; x < width; x++) {
        out[dst++] = rgba[src + 2]; // B
        out[dst++] = rgba[src + 1]; // G
        out[dst++] = rgba[src]; // R
        out[dst++] = rgba[src + 3]; // A
        src += 4;
      }
    } else {
      for (let x = 0; x < width; x++) {
        out[dst++] = rgba[src + 2]; // B
        out[dst++] = rgba[src + 1]; // G
        out[dst++] = rgba[src]; // R
        src += 4;
      }
    }
  }
  return out;
}

export interface StreamingRgbaExportOptions {
  width: number;
  height: number;
  format: ExportImageFormat;
  quality: number;
  hasAlpha: boolean;
  isGrayscale: boolean;
  rg16HeightSource?: boolean;
  stripHeight?: number;
  /**
   * Produces a top-to-bottom RGBA strip of size `width * rows * 4` for rows `[topRowY, topRowY + rows)`.
   * Already transformed (DirectX G-flip / Unity MaskMap remap applied if needed).
   */
  produceTopDownRgbaStrip: (topRowY: number, rows: number) => Uint8Array | null;
  onProgress?: (fraction: number) => void;
  isCancelled?: () => boolean;
}

/**
 * Unified streaming exporter supporting PNG 8-bit, PNG 16-bit, TGA (24/32-bit), WebP, and JPEG.
 * Streams strips directly to PNG/TGA with tiny RAM footprint (safe up to 8K!).
 * For WebP/JPEG uses a single 2D canvas (up to browser limits, gracefully handles 8K).
 */
export async function encodeStreamingRgbaToFormat(
  options: StreamingRgbaExportOptions
): Promise<Blob | null> {
  const {
    width,
    height,
    quality,
    hasAlpha,
    isGrayscale,
    rg16HeightSource = false,
    produceTopDownRgbaStrip,
    onProgress,
    isCancelled,
  } = options;
  const effFormat = resolveExportFormatForTarget(options.format, hasAlpha);
  const stripHeight = Math.max(16, Math.min(height, options.stripHeight ?? 128));

  if (effFormat === 'png8' || effFormat === 'png16') {
    const bitDepth: PngBitDepth = effFormat === 'png16' ? 16 : 8;
    const colorType: PngColorType = hasAlpha ? 6 : isGrayscale ? 0 : 2;
    const channels = colorType === 0 ? 1 : colorType === 2 ? 3 : 4;
    const rowBytes = 1 + width * channels * (bitDepth === 16 ? 2 : 1);
    const scratch = new Uint8Array(rowBytes * stripHeight);

    return encodeStreamingPng({
      width,
      height,
      bitDepth,
      colorType,
      stripHeight,
      onProgress,
      isCancelled,
      produceScanlineStrip: (topY, rows) => {
        const rgba = produceTopDownRgbaStrip(topY, rows);
        if (!rgba) return null;
        return packRgbaStripToPngScanlines(
          rgba,
          width,
          rows,
          false,
          bitDepth,
          colorType,
          scratch,
          rg16HeightSource
        );
      },
    });
  }

  if (effFormat === 'tga') {
    const parts: BlobPart[] = [makeTgaHeader(width, height, hasAlpha)];
    let stripIdx = 0;
    for (let topY = 0; topY < height; topY += stripHeight) {
      if (isCancelled?.()) return null;
      const rows = Math.min(stripHeight, height - topY);
      const rgba = produceTopDownRgbaStrip(topY, rows);
      if (!rgba) return null;
      parts.push(packRgbaStripToTgaPixels(rgba, width, rows, false, hasAlpha));
      stripIdx++;
      onProgress?.(Math.min(0.98, (topY + rows) / height));
      if (stripIdx % 4 === 0) {
        await nextFrame();
      }
    }
    onProgress?.(1);
    return new Blob(parts, { type: 'image/x-tga' });
  }

  // WebP or JPEG via 2D Canvas encoding
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { alpha: false });
  if (!ctx) {
    canvas.width = 0;
    canvas.height = 0;
    return null;
  }

  try {
    let stripIdx = 0;
    for (let topY = 0; topY < height; topY += stripHeight) {
      if (isCancelled?.()) return null;
      const rows = Math.min(stripHeight, height - topY);
      const rgba = produceTopDownRgbaStrip(topY, rows);
      if (!rgba) return null;
      const clamped = new Uint8ClampedArray(width * rows * 4);
      clamped.set(rgba.subarray(0, width * rows * 4));
      ctx.putImageData(new ImageData(clamped, width, rows), 0, topY);
      stripIdx++;
      onProgress?.(Math.min(0.85, ((topY + rows) / height) * 0.85));
      if (stripIdx % 4 === 0) {
        await nextFrame();
      }
    }

    if (isCancelled?.()) return null;
    const mime = effFormat === 'webp' ? 'image/webp' : 'image/jpeg';
    const q = Math.max(0.5, Math.min(1, quality));
    const blob = await new Promise<Blob | null>((resolve) => {
      canvas.toBlob((b) => resolve(b), mime, q);
    });
    onProgress?.(1);
    return isCancelled?.() ? null : blob;
  } finally {
    canvas.width = 0;
    canvas.height = 0;
  }
}
