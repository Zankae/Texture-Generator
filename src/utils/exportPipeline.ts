import {
  formatResolutionLabel,
  TEXTURE_STYLE_BY_KEY,
  type PbrMapChannel,
  type TextureResolution,
  type TextureStyle,
} from '../engine/schema';
import type { AnimationRenderState, ExportMapKey } from '../engine/webglGrassEngine';
import { APP_VERSION } from '../version';
import {
  computeFlipbookGrid,
  FlipbookSheetAssembler,
  formatExportFolderName,
  formatFlipbookPath,
  formatSequenceFramePath,
  type AnimationExportOptions,
} from './animationExport';
import {
  CHANNEL_PACK_BY_ID,
  EXPORT_FORMAT_BY_ID,
  getExportExtension,
  type ExportFormatOptions,
} from './exportFormats';
import { createZipBlob, createZipEntry, createZipTextEntry, type ZipEntry } from './zipBuilder';

export type ExportedMaps = Partial<Record<ExportMapKey, Blob>>;

export interface ExportFrameRequest {
  resolution: TextureResolution;
  keys: ExportMapKey[];
  formatOptions: ExportFormatOptions;
  anim?: AnimationRenderState;
  /** 'frame': same loop, next phase. 'encode': identical pixels, different file format. */
  reuse?: 'frame' | 'encode';
  onProgress?: (pct: number) => void;
}

/** Engine-specific renderer that both the Grass and Dirt export pipelines plug into. */
export type ExportFrameRenderer = (request: ExportFrameRequest) => Promise<ExportedMaps>;

interface ExportJob {
  assetPrefix: string;
  style: TextureStyle;
  seed: number;
  tile: boolean;
  formatOptions: ExportFormatOptions;
  renderFrame: ExportFrameRenderer;
  isCancelled: () => boolean;
  onProgress: (label: string, pct: number) => void;
}

export function getExportKeyTag(key: ExportMapKey, formatOptions: ExportFormatOptions): string {
  if (key === 'packed') return CHANNEL_PACK_BY_ID[formatOptions.channelPack].fileSuffix || 'ORM';
  if (key === 'normal' && formatOptions.normalConvention === 'directx') return 'normal_dx';
  return key;
}

function keyNeedsAlpha(key: ExportMapKey, formatOptions: ExportFormatOptions): boolean {
  return key === 'packed' && CHANNEL_PACK_BY_ID[formatOptions.channelPack].needsAlpha;
}

export function getExportKeyExtension(
  key: ExportMapKey,
  formatOptions: ExportFormatOptions
): string {
  return getExportExtension(formatOptions.format, keyNeedsAlpha(key, formatOptions));
}

/** Never let a failed map disappear silently from a finished download. */
function assertAllMapsRendered(
  maps: ExportedMaps,
  keys: ExportMapKey[],
  resolution: TextureResolution
): void {
  const missing = keys.filter((key) => !maps[key]);
  if (missing.length > 0) {
    throw new Error(
      `Export failed at ${formatResolutionLabel(resolution)} (${missing.join(', ')}). ` +
        'Try PNG/TGA or a lower resolution if device memory is constrained.'
    );
  }
}

/** Flipbook frames are always lossless and opaque; the assembler applies the MaskMap remap. */
function toFlipbookFrameOptions(formatOptions: ExportFormatOptions): ExportFormatOptions {
  return {
    ...formatOptions,
    format: 'png8',
    channelPack: formatOptions.channelPack === 'unity_mask' ? 'orm' : formatOptions.channelPack,
  };
}

export interface FlipbookExportResult {
  blob: Blob;
  ext: string;
  cols: number;
  rows: number;
}

/** Render one looping map into a single sprite sheet. Resolves to null when cancelled. */
export async function exportFlipbookSheet(
  job: ExportJob & { resolution: TextureResolution; channel: PbrMapChannel; frameCount: number }
): Promise<FlipbookExportResult | null> {
  const { resolution, channel, formatOptions, renderFrame, isCancelled, onProgress } = job;
  const totalFrames = Math.max(2, Math.round(job.frameCount));
  const styleLabel = TEXTURE_STYLE_BY_KEY[job.style].shortLabel;
  const frameOptions = toFlipbookFrameOptions(formatOptions);
  const assembler = new FlipbookSheetAssembler(resolution, totalFrames, resolution <= 256);

  try {
    const { cols, rows } = assembler.layout;
    for (let f = 0; f < totalFrames; f++) {
      const label = `Flipbook ${f + 1}/${totalFrames} · ${styleLabel} ${formatResolutionLabel(resolution)}`;
      onProgress(label, Math.round((f / totalFrames) * 95));
      const maps = await renderFrame({
        resolution,
        keys: [channel],
        formatOptions: frameOptions,
        anim: { active: true, phase: f / totalFrames },
        reuse: f > 0 ? 'frame' : undefined,
        onProgress: (pct) =>
          onProgress(label, Math.min(96, Math.round(((f + pct / 100) / totalFrames) * 95))),
      });
      if (isCancelled()) return null;
      assertAllMapsRendered(maps, [channel], resolution);
      await assembler.drawFrameBlob(f, maps[channel]!);
    }

    onProgress(`Encoding ${cols}×${rows} flipbook…`, 98);
    const useCanvasFormat = formatOptions.format === 'webp' || formatOptions.format === 'jpeg';
    const sheetFormat = EXPORT_FORMAT_BY_ID[useCanvasFormat ? formatOptions.format : 'png8'];
    const blob = await assembler.toBlob(
      sheetFormat.mime,
      useCanvasFormat ? formatOptions.quality : undefined
    );
    if (isCancelled()) return null;
    if (!blob) {
      throw new Error(
        'Flipbook sheet exceeded browser canvas limits. Try fewer frames or a lower resolution.'
      );
    }
    return { blob, ext: sheetFormat.ext, cols, rows };
  } finally {
    assembler.dispose();
  }
}

interface ManifestTier {
  folder: string;
  style: TextureStyle;
  resolution: TextureResolution;
  frameCount: number;
  flipbook?: {
    cols: number;
    rows: number;
    frameSize: number;
    sheetWidth: number;
    sheetHeight: number;
    files: Record<string, string>;
  };
  sequence?: Record<string, string[]>;
}

export interface ZipPackResult {
  blob: Blob;
  imageCount: number;
  keys: ExportMapKey[];
}

type ZipJob = ExportJob & {
  resolutions: TextureResolution[];
  channels: PbrMapChannel[];
  animation: AnimationExportOptions;
  /** File path (without extension) of one still map inside the archive */
  formatStillPath: (info: {
    tierIndex: number;
    resolution: TextureResolution;
    key: ExportMapKey;
    tag: string;
    keyCount: number;
  }) => string;
  /** Extra manifest fields. When present, still packs also receive a manifest.json. */
  manifestExtras?: Record<string, unknown>;
  includeStillManifest?: boolean;
};

/** Build a multi-resolution still or animated ZIP pack. Resolves to null when cancelled. */
export async function exportZipPack(job: ZipJob): Promise<ZipPackResult | null> {
  const { formatOptions, isCancelled, onProgress } = job;
  const keys: ExportMapKey[] = [...job.channels];
  if (formatOptions.channelPack !== 'none') keys.push('packed');
  if (keys.length === 0) keys.push('albedo');

  const entries = job.animation.enabled
    ? await renderAnimatedEntries(job, keys)
    : await renderStillEntries(job, keys);
  if (!entries || isCancelled()) return null;

  const imageCount = entries.images.length;
  onProgress(`Packing ${imageCount} files…`, 99);
  const blob = createZipBlob([...entries.meta, ...entries.images]);
  return { blob, imageCount, keys };
}

interface PackEntries {
  meta: ZipEntry[];
  images: ZipEntry[];
}

function buildManifestBase(job: ZipJob, keys: ExportMapKey[]): Record<string, unknown> {
  const { formatOptions } = job;
  return {
    generator: 'Texture Generator',
    version: APP_VERSION,
    material: job.assetPrefix,
    style: job.style,
    tileable: job.tile,
    seed: job.seed,
    imageFormat: formatOptions.format,
    normalConvention: formatOptions.normalConvention,
    channelPack: formatOptions.channelPack,
    pbrMaps: keys.map((key) => getExportKeyTag(key, formatOptions)),
    ...job.manifestExtras,
  };
}

function toManifestEntry(manifest: Record<string, unknown>): Promise<ZipEntry> {
  return createZipTextEntry('manifest.json', `${JSON.stringify(manifest, null, 2)}\n`);
}

async function renderStillEntries(job: ZipJob, keys: ExportMapKey[]): Promise<PackEntries | null> {
  const { resolutions, formatOptions, isCancelled, onProgress } = job;
  const styleLabel = TEXTURE_STYLE_BY_KEY[job.style].shortLabel;
  const images: ZipEntry[] = [];

  for (let i = 0; i < resolutions.length; i++) {
    const resolution = resolutions[i];
    const mapNote = keys.length > 1 ? ` (${keys.length} maps)` : '';
    const label = `ZIP ${i + 1}/${resolutions.length} · ${styleLabel} ${formatResolutionLabel(resolution)}${mapNote}`;
    onProgress(label, Math.round((i / resolutions.length) * 100));
    const maps = await job.renderFrame({
      resolution,
      keys,
      formatOptions,
      onProgress: (pct) =>
        onProgress(label, Math.min(99, Math.round(((i + pct / 100) / resolutions.length) * 100))),
    });
    if (isCancelled()) return null;
    assertAllMapsRendered(maps, keys, resolution);

    for (const key of keys) {
      const path = job.formatStillPath({
        tierIndex: i,
        resolution,
        key,
        tag: getExportKeyTag(key, formatOptions),
        keyCount: keys.length,
      });
      images.push(
        await createZipEntry(`${path}.${getExportKeyExtension(key, formatOptions)}`, maps[key]!)
      );
    }
  }

  const meta = job.includeStillManifest
    ? [await toManifestEntry({ ...buildManifestBase(job, keys), resolutions })]
    : [];
  return { meta, images };
}

async function renderAnimatedEntries(
  job: ZipJob,
  keys: ExportMapKey[]
): Promise<PackEntries | null> {
  const { animation, resolutions, formatOptions, isCancelled, onProgress } = job;
  const totalFrames = Math.max(2, Math.round(animation.frameCount));
  const wantSequence = animation.format !== 'flipbook';
  const wantFlipbook = animation.format !== 'sequence';
  const styleLabel = TEXTURE_STYLE_BY_KEY[job.style].shortLabel;
  const flipbookOptions = toFlipbookFrameOptions(formatOptions);
  // Sequence files can feed the sheet directly only when they are lossless, decodable and opaque
  const sheetNeedsOwnFrames =
    wantSequence &&
    wantFlipbook &&
    ((formatOptions.format !== 'png8' && formatOptions.format !== 'png16') ||
      formatOptions.channelPack === 'unity_mask');
  const includeMapSuffix = keys.length > 1 || keys[0] !== 'albedo';

  const images: ZipEntry[] = [];
  const tiers: ManifestTier[] = [];
  const totalSteps = resolutions.length * totalFrames;
  let doneSteps = 0;

  for (let i = 0; i < resolutions.length; i++) {
    const resolution = resolutions[i];
    const folder = formatExportFolderName(i, job.style, resolution);
    const sheets = new Map<ExportMapKey, FlipbookSheetAssembler>();
    const sequence: Record<string, string[]> = {};

    try {
      for (const key of keys) {
        if (wantSequence) sequence[getExportKeyTag(key, formatOptions)] = [];
        if (wantFlipbook) {
          sheets.set(
            key,
            new FlipbookSheetAssembler(
              resolution,
              totalFrames,
              resolution <= 256,
              keyNeedsAlpha(key, formatOptions)
            )
          );
        }
      }

      for (let f = 0; f < totalFrames; f++) {
        const label = `Res ${i + 1}/${resolutions.length} (${styleLabel} ${formatResolutionLabel(resolution)}) · Frame ${f + 1}/${totalFrames}`;
        onProgress(label, Math.min(98, Math.round((doneSteps / totalSteps) * 97)));
        const anim: AnimationRenderState = { active: true, phase: f / totalFrames };
        const maps = await job.renderFrame({
          resolution,
          keys,
          formatOptions: wantSequence ? formatOptions : flipbookOptions,
          anim,
          reuse: f > 0 ? 'frame' : undefined,
          onProgress: (pct) =>
            onProgress(
              label,
              Math.min(98, Math.round(((doneSteps + pct / 100) / totalSteps) * 97))
            ),
        });
        if (isCancelled()) return null;
        assertAllMapsRendered(maps, keys, resolution);

        const sheetMaps = sheetNeedsOwnFrames
          ? await job.renderFrame({
              resolution,
              keys,
              formatOptions: flipbookOptions,
              anim,
              reuse: 'encode',
            })
          : maps;
        if (isCancelled()) return null;
        if (wantFlipbook) assertAllMapsRendered(sheetMaps, keys, resolution);

        for (const key of keys) {
          const tag = getExportKeyTag(key, formatOptions);
          if (wantSequence) {
            const path = formatSequenceFramePath({
              tierFolder: folder,
              assetPrefix: job.assetPrefix,
              channel: tag,
              includeChannelSubfolder: keys.length > 1,
              frameIndex: f,
              totalFrames,
              ext: getExportKeyExtension(key, formatOptions),
            });
            images.push(await createZipEntry(path, maps[key]!));
            sequence[tag].push(path);
          }
          await sheets.get(key)?.drawFrameBlob(f, sheetMaps[key]!);
        }
        doneSteps++;
      }

      const sheetFiles: Record<string, string> = {};
      for (const [key, sheet] of sheets) {
        const blob = await sheet.toBlob();
        if (!blob) {
          throw new Error(
            'Flipbook sheet exceeded browser canvas limits. Try fewer frames or a lower resolution.'
          );
        }
        const tag = getExportKeyTag(key, formatOptions);
        const path = formatFlipbookPath({
          tierFolder: folder,
          assetPrefix: job.assetPrefix,
          channel: tag,
          includeChannelSuffix: includeMapSuffix,
          cols: sheet.layout.cols,
          rows: sheet.layout.rows,
        });
        images.push(await createZipEntry(path, blob));
        sheetFiles[tag] = path;
      }

      const layout = sheets.values().next().value?.layout;
      tiers.push({
        folder,
        style: job.style,
        resolution,
        frameCount: totalFrames,
        ...(layout
          ? {
              flipbook: {
                cols: layout.cols,
                rows: layout.rows,
                frameSize: layout.frameSize,
                sheetWidth: layout.sheetWidth,
                sheetHeight: layout.sheetHeight,
                files: sheetFiles,
              },
            }
          : {}),
        ...(wantSequence ? { sequence } : {}),
      });
    } finally {
      for (const sheet of sheets.values()) sheet.dispose();
    }
  }

  const manifest = {
    type: `${job.assetPrefix}-animation`,
    ...buildManifestBase(job, keys),
    seamlessLoop: true,
    frames: totalFrames,
    fps: animation.fps,
    format: animation.format,
    grid: computeFlipbookGrid(totalFrames),
    resolutions: tiers,
  };
  return { meta: [await toManifestEntry(manifest)], images };
}
