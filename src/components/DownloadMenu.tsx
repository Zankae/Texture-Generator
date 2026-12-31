import React, { useEffect, useRef, useState } from 'react';
import {
  Check,
  ChevronDown,
  Download,
  Film,
  FolderArchive,
  Grid3X3,
  ImageDown,
  Layers,
  X,
} from 'lucide-react';
import {
  ALL_RESOLUTIONS,
  formatResolutionLabel,
  PBR_MAP_CHANNEL_BY_ID,
  PBR_MAP_CHANNELS,
  TEXTURE_STYLE_BY_KEY,
  type PbrMapChannel,
  type TextureResolution,
  type TextureStyle,
} from '../engine/schema';
import {
  ANIMATION_FPS_PRESETS,
  ANIMATION_FRAME_PRESETS,
  MAX_FLIPBOOK_SHEET_DIM,
  computeFlipbookGrid,
  computeSafeFlipbookLayout,
  formatExportFolderName,
  type AnimationExportFormat,
  type AnimationExportOptions,
} from '../utils/animationExport';
import {
  CHANNEL_PACK_BY_ID,
  CHANNEL_PACK_LIST,
  DEFAULT_EXPORT_FORMAT_OPTIONS,
  EXPORT_FORMAT_BY_ID,
  EXPORT_FORMAT_LIST,
  canEncodeWebp,
  getExportExtension,
  type ChannelPackMode,
  type ExportFormatOptions,
  type ExportImageFormat,
  type NormalConvention,
} from '../utils/exportFormats';

export interface BatchExportTarget {
  resolution: TextureResolution;
}

const DESCENDING_RESOLUTIONS: TextureResolution[] = [...ALL_RESOLUTIONS].reverse();

const QUICK_RESOLUTION_BUNDLES: { label: string; items: TextureResolution[] }[] = [
  {
    label: 'Game Set (8K→64px)',
    items: [8192, 4096, 2048, 1024, 512, 256, 64],
  },
  {
    label: 'HD Set (4K→256px)',
    items: [4096, 2048, 1024, 512, 256],
  },
  {
    label: 'Full Mips (4K→16px)',
    items: [4096, 2048, 1024, 512, 256, 128, 64, 32, 16],
  },
  {
    label: 'Low-Res (256→16px)',
    items: [256, 128, 64, 32, 16],
  },
];

const DEFAULT_SELECTION: TextureResolution[] = [4096, 2048, 1024, 512, 256, 64];

const ANIM_FORMAT_OPTIONS: { id: AnimationExportFormat; label: string; desc: string }[] = [
  { id: 'sequence', label: 'Frames', desc: 'Numbered image sequence inside each resolution folder' },
  { id: 'flipbook', label: 'Flipbook', desc: 'Single grid sprite sheet PNG per resolution' },
  { id: 'both', label: 'Both', desc: 'Both image sequence and flipbook sheet per resolution' },
];

interface DownloadMenuProps {
  assetPrefix?: string;
  activeStyle: TextureStyle;
  activeResolution: TextureResolution;
  activeMapChannel: PbrMapChannel;
  enabledMaps?: Record<PbrMapChannel, boolean>;
  animFrameCount: number;
  animFps: number;
  animActive: boolean;
  isExporting: boolean;
  onDownloadActive: (formatOptions: ExportFormatOptions) => void;
  onDownloadPacked: (formatOptions: ExportFormatOptions) => void;
  onDownloadFlipbook: (
    frameCount: number,
    fps: number,
    formatOptions: ExportFormatOptions
  ) => void;
  onDownloadZip: (
    targets: BatchExportTarget[],
    channels: PbrMapChannel[],
    animation: AnimationExportOptions,
    formatOptions: ExportFormatOptions
  ) => void;
  onCancelExport: () => void;
}

const ALL_ENABLED_MAPS: Record<PbrMapChannel, boolean> = {
  albedo: true,
  normal: true,
  height: true,
  roughness: true,
  ao: true,
};

export const DownloadMenu: React.FC<DownloadMenuProps> = React.memo(({
  assetPrefix = 'texture',
  activeStyle,
  activeResolution,
  activeMapChannel,
  enabledMaps = ALL_ENABLED_MAPS,
  animFrameCount,
  animFps,
  animActive,
  isExporting,
  onDownloadActive,
  onDownloadPacked,
  onDownloadFlipbook,
  onDownloadZip,
  onCancelExport,
}) => {
  const [open, setOpen] = useState(false);
  const [selected, setSelected] = useState<Set<TextureResolution>>(
    () => new Set(DEFAULT_SELECTION)
  );
  const [selectedMaps, setSelectedMaps] = useState<Set<PbrMapChannel>>(
    () => new Set<PbrMapChannel>(['albedo'])
  );
  const [exportFormat, setExportFormat] = useState<ExportImageFormat>(
    DEFAULT_EXPORT_FORMAT_OPTIONS.format
  );
  const [exportQuality, setExportQuality] = useState<number>(
    Math.round(DEFAULT_EXPORT_FORMAT_OPTIONS.quality * 100)
  );
  const [normalConvention, setNormalConvention] = useState<NormalConvention>(
    DEFAULT_EXPORT_FORMAT_OPTIONS.normalConvention
  );
  const [channelPack, setChannelPack] = useState<ChannelPackMode>(
    DEFAULT_EXPORT_FORMAT_OPTIONS.channelPack
  );
  const [includeAnimation, setIncludeAnimation] = useState<boolean>(false);
  const [zipFrames, setZipFrames] = useState<number>(animFrameCount);
  const [zipFps, setZipFps] = useState<number>(animFps);
  const [zipAnimFormat, setZipAnimFormat] = useState<AnimationExportFormat>('sequence');
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setZipFrames(animFrameCount);
  }, [animFrameCount]);

  useEffect(() => {
    setZipFps(animFps);
  }, [animFps]);

  const prevOpenRef = useRef(false);
  useEffect(() => {
    if (open && !prevOpenRef.current && animActive) {
      setIncludeAnimation(true);
    }
    prevOpenRef.current = open;
  }, [open, animActive]);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: PointerEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [open]);

  const currentFormatOptions: ExportFormatOptions = {
    format: exportFormat,
    quality: exportQuality / 100,
    normalConvention,
    channelPack,
  };

  const toggleResolution = (res: TextureResolution) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(res)) next.delete(res);
      else next.add(res);
      return next;
    });
  };

  // Sync ZIP map selection when maps are toggled off/on via the viewport power buttons
  useEffect(() => {
    setSelectedMaps((prev) => {
      let changed = false;
      const next = new Set<PbrMapChannel>();
      for (const ch of prev) {
        if (enabledMaps[ch]) {
          next.add(ch);
        } else {
          changed = true;
        }
      }
      if (next.size === 0 && channelPack === 'none') {
        const firstEnabled = PBR_MAP_CHANNELS.find((c) => enabledMaps[c.id])?.id;
        if (firstEnabled) {
          next.add(firstEnabled);
          changed = true;
        }
      }
      return changed ? next : prev;
    });
  }, [enabledMaps, channelPack]);

  const enabledMapIds = PBR_MAP_CHANNELS.map((c) => c.id).filter((id) => enabledMaps[id]);

  const toggleMapChannel = (ch: PbrMapChannel) => {
    if (!enabledMaps[ch]) return;
    setSelectedMaps((prev) => {
      const next = new Set(prev);
      if (next.has(ch)) {
        if (next.size > 1 || channelPack !== 'none') next.delete(ch);
      } else {
        next.add(ch);
      }
      return next;
    });
  };

  const toggleAllPbrMaps = () => {
    if (enabledMapIds.length === 0) return;
    setSelectedMaps((prev) => {
      const allEnabledChecked = enabledMapIds.every((id) => prev.has(id));
      if (allEnabledChecked) {
        return new Set<PbrMapChannel>([enabledMapIds[0]]);
      }
      return new Set<PbrMapChannel>(enabledMapIds);
    });
  };

  const applyQuickBundle = (items: TextureResolution[]) => {
    setSelected(new Set(items));
  };

  const orderedTargets: BatchExportTarget[] = Array.from(selected)
    .sort((a, b) => b - a)
    .map((resolution) => ({ resolution }));

  const selectedCount = orderedTargets.length;
  const packedActive = channelPack !== 'none';
  const packInfo = CHANNEL_PACK_BY_ID[channelPack];
  const formatInfo = EXPORT_FORMAT_BY_ID[exportFormat];
  const mapCount = selectedMaps.size + (packedActive ? 1 : 0);
  const perTierFiles = !includeAnimation
    ? mapCount
    : zipAnimFormat === 'sequence'
      ? zipFrames * mapCount
      : zipAnimFormat === 'flipbook'
        ? mapCount
        : (zipFrames + 1) * mapCount;
  const totalFiles = selectedCount * perTierFiles;
  const allPbrSelected =
    enabledMapIds.length > 0 && enabledMapIds.every((id) => selectedMaps.has(id));
  const activeMapDisabled = !enabledMaps[activeMapChannel];
  const activeStyleInfo = TEXTURE_STYLE_BY_KEY[activeStyle];
  const activeMapInfo = PBR_MAP_CHANNEL_BY_ID[activeMapChannel];
  const activeExt = getExportExtension(exportFormat, false).toUpperCase();
  const packedExt = getExportExtension(exportFormat, packInfo.needsAlpha).toUpperCase();

  const firstSelectedMap = enabledMapIds.find((id) => selectedMaps.has(id));
  const previewMapTag = firstSelectedMap
    ? PBR_MAP_CHANNEL_BY_ID[firstSelectedMap].fileSuffix
    : packInfo.fileSuffix;
  const activeFlipbookLayout = computeSafeFlipbookLayout(activeResolution, zipFrames);
  const zipGrid = computeFlipbookGrid(zipFrames);
  const firstTarget = orderedTargets[0];
  const previewFolder = firstTarget
    ? formatExportFolderName(0, activeStyle, firstTarget.resolution)
    : `LOD0_${activeStyle}_1K`;
  const flipbookCapLabel = formatResolutionLabel(MAX_FLIPBOOK_SHEET_DIM as TextureResolution);

  const handleTriggerZip = () => {
    if (selectedCount === 0 || mapCount === 0 || isExporting) return;
    const orderedChannels = PBR_MAP_CHANNELS.map((c) => c.id).filter((id) =>
      selectedMaps.has(id)
    );
    setOpen(false);
    onDownloadZip(
      orderedTargets,
      orderedChannels,
      {
        enabled: includeAnimation,
        frameCount: zipFrames,
        fps: zipFps,
        format: zipAnimFormat,
      },
      currentFormatOptions
    );
  };

  if (isExporting) {
    return (
      <button
        type="button"
        onClick={onCancelExport}
        className="inline-flex shrink-0 cursor-pointer items-center justify-center gap-1.5 rounded-[7px] border border-[#d95c5c]/50 bg-[#d95c5c]/18 px-2.5 py-1.5 text-xs font-medium text-[#f08a8a] transition hover:bg-[#d95c5c]/28 whitespace-nowrap"
        title="Cancel export"
        aria-label="Cancel export"
      >
        <X className="h-3.5 w-3.5" />
        <span className="hidden sm:inline">Cancel</span>
      </button>
    );
  }

  return (
    <div ref={containerRef} className="relative shrink-0">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className={[
          'inline-flex cursor-pointer items-center justify-center gap-1 rounded-[7px] border px-2 py-1 text-[11.5px] font-medium transition active:translate-y-px whitespace-nowrap sm:gap-1.5 sm:px-2.5 sm:py-1.5 sm:text-xs',
          open
            ? 'border-[#66b858]/50 bg-[#66b858]/15 text-[#82d474]'
            : 'border-[#1f2b24] bg-[#131917] text-[#e3ebe5] hover:border-[#2d3e34] hover:bg-[#19221e]',
        ].join(' ')}
        title="Export textures (PNG 8/16-bit, WebP, JPEG, TGA, DirectX/OpenGL Normals, ORM/MaskMap, ZIP)"
        aria-label="Download options"
        aria-expanded={open}
        aria-haspopup="menu"
      >
        <Download className="h-3.5 w-3.5" />
        <span className="hidden sm:inline">Export</span>
        <ChevronDown
          className={[
            'h-3 w-3 text-[#8a9b90] transition-transform duration-150',
            open ? 'rotate-180 text-[#82d474]' : '',
          ].join(' ')}
        />
      </button>

      {open && (
        <div
          role="menu"
          className="studio-scroll fixed top-[calc(env(safe-area-inset-top)+5.1rem)] right-2.5 z-50 max-h-[calc(100dvh-env(safe-area-inset-top)-5.75rem)] w-[min(392px,calc(100vw-20px))] overflow-y-auto rounded-xl border border-[#26352c] bg-[#0e1311]/98 shadow-[0_20px_50px_rgba(0,0,0,0.78)] backdrop-blur-xl sm:absolute sm:top-full sm:right-0 sm:mt-1.5 sm:max-h-[calc(100dvh-118px)]"
        >
          {/* Format, Normal Convention & Channel Packing Settings */}
          <div className="space-y-2 border-b border-[#1f2b24] bg-[#0b100e] p-2.5">
            {/* File Format & Bit Depth */}
            <div>
              <div className="mb-1 flex items-center justify-between gap-2">
                <span className="text-[11px] font-semibold text-[#9cb0a3]">Format</span>
                <span className="text-[10px] text-[#73867b]">{formatInfo.label}</span>
              </div>
              <div className="grid grid-cols-5 gap-1">
                {EXPORT_FORMAT_LIST.map((fmt) => {
                  const active = exportFormat === fmt.id;
                  const unsupported = fmt.id === 'webp' && !canEncodeWebp();
                  return (
                    <button
                      key={fmt.id}
                      type="button"
                      disabled={unsupported}
                      onClick={() => setExportFormat(fmt.id)}
                      title={unsupported ? 'This browser cannot write WebP files' : fmt.description}
                      className={[
                        'cursor-pointer disabled:cursor-not-allowed disabled:opacity-35 rounded-[5px] border px-1.5 py-1 text-center font-mono text-[10.5px] font-medium transition whitespace-nowrap',
                        active
                          ? 'border-[#66b858]/55 bg-[#66b858]/18 text-[#93e285]'
                          : 'border-[#202d25] bg-[#121815] text-[#83958a] hover:border-[#2f4237] hover:text-[#dce6df]',
                      ].join(' ')}
                    >
                      {fmt.shortLabel}
                    </button>
                  );
                })}
              </div>
              {formatInfo.hasQuality && (
                <div className="mt-1.5 flex items-center gap-2">
                  <span className="text-[10.5px] text-[#8a9b90]">Quality</span>
                  <input
                    type="range"
                    min={60}
                    max={100}
                    step={1}
                    value={exportQuality}
                    onChange={(e) => setExportQuality(Number(e.target.value))}
                    aria-label="Export compression quality"
                    className="studio-range flex-1"
                  />
                  <span className="min-w-[32px] text-right font-mono text-[10.5px] tabular-nums text-[#82d474]">
                    {exportQuality}%
                  </span>
                </div>
              )}
            </div>

            {/* Normal Map Convention: OpenGL (+Y) vs DirectX (-Y) */}
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold text-[#9cb0a3]">Normal Y</span>
              <div className="inline-flex items-center gap-0.5 rounded-[5px] border border-[#202d25] bg-[#121815] p-0.5">
                <button
                  type="button"
                  onClick={() => setNormalConvention('opengl')}
                  title="OpenGL (+Y Green Up) — Blender, Unity, Godot, Three.js"
                  className={[
                    'cursor-pointer rounded-[4px] px-2 py-0.5 text-[10.5px] font-medium transition whitespace-nowrap',
                    normalConvention === 'opengl'
                      ? 'bg-[#66b858]/22 text-[#93e285]'
                      : 'text-[#83958a] hover:text-[#dce6df]',
                  ].join(' ')}
                >
                  OpenGL (+Y)
                </button>
                <button
                  type="button"
                  onClick={() => setNormalConvention('directx')}
                  title="DirectX (-Y Green Inverted) — Unreal Engine, 3ds Max, Substance"
                  className={[
                    'cursor-pointer rounded-[4px] px-2 py-0.5 text-[10.5px] font-medium transition whitespace-nowrap',
                    normalConvention === 'directx'
                      ? 'bg-[#66b858]/22 text-[#93e285]'
                      : 'text-[#83958a] hover:text-[#dce6df]',
                  ].join(' ')}
                >
                  DirectX (-Y)
                </button>
              </div>
            </div>

            {/* Engine PBR Channel Packing */}
            <div>
              <div className="mb-1 flex items-center justify-between gap-2">
                <span className="text-[11px] font-semibold text-[#9cb0a3]">
                  Channel Packing
                </span>
                <span className="truncate font-mono text-[9.5px] text-[#73867b]">
                  {packInfo.channelsSummary}
                </span>
              </div>
              <div className="grid grid-cols-4 gap-1">
                {CHANNEL_PACK_LIST.map((pack) => {
                  const active = channelPack === pack.id;
                  return (
                    <button
                      key={pack.id}
                      type="button"
                      onClick={() => {
                        setChannelPack(pack.id);
                        if (pack.id === 'none') {
                          setSelectedMaps((prev) =>
                            prev.size === 0 && enabledMapIds.length > 0
                              ? new Set<PbrMapChannel>([enabledMapIds[0]])
                              : prev
                          );
                        }
                      }}
                      title={`${pack.label}: ${pack.channelsSummary}`}
                      className={[
                        'cursor-pointer rounded-[5px] border px-1.5 py-1 text-center text-[10.5px] font-medium transition whitespace-nowrap',
                        active
                          ? 'border-[#66b858]/55 bg-[#66b858]/18 text-[#93e285]'
                          : 'border-[#202d25] bg-[#121815] text-[#83958a] hover:border-[#2f4237] hover:text-[#dce6df]',
                      ].join(' ')}
                    >
                      {pack.shortLabel}
                    </button>
                  );
                })}
              </div>
              {channelPack === 'unity_mask' && (exportFormat === 'jpeg' || exportFormat === 'webp') && (
                <div className="mt-1 text-[10px] text-[#d8b765]">
                  MaskMap stores data in alpha, so it is saved as lossless PNG.
                </div>
              )}
            </div>
          </div>

          {/* Quick Single Exports: Active Map, Optional Packed Map, Flipbook Sheet */}
          <div className="space-y-1.5 p-2">
            <button
              type="button"
              disabled={activeMapDisabled}
              onClick={() => {
                if (activeMapDisabled) return;
                setOpen(false);
                onDownloadActive(currentFormatOptions);
              }}
              title={
                activeMapDisabled
                  ? `${activeMapInfo.label} map is disabled — enable it below the viewport tabs to export`
                  : undefined
              }
              className="flex w-full cursor-pointer items-center justify-between gap-2 rounded-lg border border-[#24332a] bg-[#141c19] px-3 py-2 text-left transition hover:border-[#66b858]/45 hover:bg-[#19241f] disabled:cursor-not-allowed disabled:opacity-45 disabled:hover:border-[#24332a] disabled:hover:bg-[#141c19]"
            >
              <div className="flex min-w-0 items-center gap-2.5">
                <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-[#66b858]/16 text-[#82d474]">
                  <ImageDown className="h-4 w-4" />
                </div>
                <div className="min-w-0">
                  <div className="text-xs font-semibold text-[#e3ebe5]">
                    Download Active {activeExt}
                  </div>
                  <div className="truncate text-[11px] text-[#8a9b90]">
                    {activeStyleInfo.label} ·{' '}
                    <span className="font-mono tabular-nums text-[#a9c4b0]">
                      {formatResolutionLabel(activeResolution)}
                    </span>{' '}
                    · <span className="text-[#c5d6cb]">{activeMapInfo.label}</span>
                    {activeMapChannel === 'normal' && normalConvention === 'directx'
                      ? ' (DX)'
                      : ''}
                  </div>
                </div>
              </div>
              <span
                className={[
                  'shrink-0 font-mono text-[10.5px] tabular-nums',
                  activeMapDisabled ? 'text-[#e07a7a]' : 'text-[#82d474]',
                ].join(' ')}
              >
                {activeMapDisabled ? 'Off' : formatInfo.shortLabel}
              </span>
            </button>

            {packedActive && (
              <button
                type="button"
                onClick={() => {
                  setOpen(false);
                  onDownloadPacked(currentFormatOptions);
                }}
                className="flex w-full cursor-pointer items-center justify-between gap-2 rounded-lg border border-[#66b858]/35 bg-[#131f18] px-3 py-2 text-left transition hover:border-[#66b858]/60 hover:bg-[#18271e]"
              >
                <div className="flex min-w-0 items-center gap-2.5">
                  <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-[#66b858]/22 text-[#93e285]">
                    <Layers className="h-4 w-4" />
                  </div>
                  <div className="min-w-0">
                    <div className="text-xs font-semibold text-[#e3ebe5]">
                      Download {packInfo.label}
                    </div>
                    <div className="truncate text-[11px] text-[#8a9b90]">
                      <span className="font-mono tabular-nums text-[#a9c4b0]">
                        {formatResolutionLabel(activeResolution)}
                      </span>{' '}
                      · _{packInfo.fileSuffix}.{packedExt.toLowerCase()}
                    </div>
                  </div>
                </div>
                <span className="shrink-0 font-mono text-[10.5px] tabular-nums text-[#93e285]">
                  Packed
                </span>
              </button>
            )}

            <button
              type="button"
              disabled={activeMapDisabled}
              onClick={() => {
                if (activeMapDisabled) return;
                setOpen(false);
                onDownloadFlipbook(zipFrames, zipFps, currentFormatOptions);
              }}
              title={
                activeMapDisabled
                  ? `${activeMapInfo.label} map is disabled — enable it below the viewport tabs to export`
                  : undefined
              }
              className="flex w-full cursor-pointer items-center justify-between gap-2 rounded-lg border border-[#24332a] bg-[#141c19] px-3 py-2 text-left transition hover:border-[#66b858]/45 hover:bg-[#19241f] disabled:cursor-not-allowed disabled:opacity-45 disabled:hover:border-[#24332a] disabled:hover:bg-[#141c19]"
            >
              <div className="flex min-w-0 items-center gap-2.5">
                <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-[#66b858]/16 text-[#82d474]">
                  <Grid3X3 className="h-4 w-4" />
                </div>
                <div className="min-w-0">
                  <div className="text-xs font-semibold text-[#e3ebe5]">
                    Download Flipbook Sprite Sheet
                  </div>
                  <div className="truncate text-[11px] text-[#8a9b90]">
                    <span className="font-mono tabular-nums text-[#a9c4b0]">
                      {activeFlipbookLayout.cols}×{activeFlipbookLayout.rows}
                    </span>{' '}
                    ({zipFrames}f) ·{' '}
                    <span className="font-mono tabular-nums text-[#a9c4b0]">
                      {activeFlipbookLayout.sheetWidth}×{activeFlipbookLayout.sheetHeight}
                    </span>
                    {activeFlipbookLayout.downscaled ? ` (${flipbookCapLabel} cap)` : ''}
                  </div>
                </div>
              </div>
              <span
                className={[
                  'shrink-0 font-mono text-[10.5px] tabular-nums',
                  activeMapDisabled ? 'text-[#e07a7a]' : 'text-[#82d474]',
                ].join(' ')}
              >
                {activeMapDisabled ? 'Off' : 'Sheet'}
              </span>
            </button>
          </div>

          <div className="border-t border-[#1f2b24]" />

          {/* Multi-Resolution · PBR · Animation ZIP Pack Builder */}
          <div className="flex flex-col p-2.5">
            <div className="mb-2 flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <FolderArchive className="h-3.5 w-3.5 text-[#82d474]" />
                <span className="text-xs font-semibold text-[#e3ebe5]">
                  Multi-Resolution ZIP ({activeStyleInfo.label})
                </span>
              </div>
              <div className="flex items-center gap-1.5">
                <span className="font-mono text-[10.5px] tabular-nums text-[#8a9b90]">
                  {selectedCount} Res · {totalFiles} {activeExt}
                </span>
                {selectedCount > 0 && (
                  <button
                    type="button"
                    onClick={() => setSelected(new Set())}
                    className="cursor-pointer rounded px-1.5 py-0.5 text-[10.5px] text-[#8a9b90] hover:bg-white/[0.06] hover:text-[#e3ebe5]"
                  >
                    Clear
                  </button>
                )}
              </div>
            </div>

            {/* Animation Set Toggle & Options */}
            <div className="mb-2.5 rounded-lg border border-[#1d2822] bg-[#121815] p-2">
              <div className="flex items-center justify-between gap-2">
                <label className="inline-flex cursor-pointer select-none items-center gap-2 text-xs font-medium text-[#dbe6de]">
                  <input
                    type="checkbox"
                    checked={includeAnimation}
                    onChange={(e) => setIncludeAnimation(e.target.checked)}
                    className="h-3.5 w-3.5 cursor-pointer accent-[#66b858]"
                  />
                  <Film className="h-3.5 w-3.5 text-[#82d474]" />
                  <span>Include Animation</span>
                </label>
                {includeAnimation && (
                  <span className="font-mono text-[10.5px] tabular-nums text-[#82d474]">
                    {zipFrames}f · {zipGrid.cols}×{zipGrid.rows}
                  </span>
                )}
              </div>

              {includeAnimation && (
                <div className="mt-2 space-y-2 border-t border-[#1e2a23] pt-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] text-[#8a9b90]">Frames</span>
                    <div className="inline-flex items-center gap-0.5 rounded-[5px] border border-[#202d25] bg-[#0d1110] p-0.5">
                      {ANIMATION_FRAME_PRESETS.map((cnt) => (
                        <button
                          key={cnt}
                          type="button"
                          onClick={() => setZipFrames(cnt)}
                          className={[
                            'cursor-pointer rounded-[4px] px-1.5 py-0.5 font-mono text-[10.5px] tabular-nums transition whitespace-nowrap',
                            zipFrames === cnt
                              ? 'bg-[#66b858]/22 text-[#93e285]'
                              : 'text-[#83958a] hover:text-[#dce6df]',
                          ].join(' ')}
                        >
                          {cnt}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] text-[#8a9b90]">Layout</span>
                    <div className="inline-flex items-center gap-0.5 rounded-[5px] border border-[#202d25] bg-[#0d1110] p-0.5">
                      {ANIM_FORMAT_OPTIONS.map((opt) => (
                        <button
                          key={opt.id}
                          type="button"
                          onClick={() => setZipAnimFormat(opt.id)}
                          title={opt.desc}
                          className={[
                            'cursor-pointer rounded-[4px] px-2 py-0.5 text-[10.5px] font-medium transition whitespace-nowrap',
                            zipAnimFormat === opt.id
                              ? 'bg-[#66b858]/22 text-[#93e285]'
                              : 'text-[#83958a] hover:text-[#dce6df]',
                          ].join(' ')}
                        >
                          {opt.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] text-[#8a9b90]">Loop FPS</span>
                    <div className="inline-flex items-center gap-0.5 rounded-[5px] border border-[#202d25] bg-[#0d1110] p-0.5">
                      {ANIMATION_FPS_PRESETS.map((fps) => (
                        <button
                          key={fps}
                          type="button"
                          onClick={() => setZipFps(fps)}
                          className={[
                            'cursor-pointer rounded-[4px] px-1.5 py-0.5 font-mono text-[10.5px] tabular-nums transition whitespace-nowrap',
                            zipFps === fps
                              ? 'bg-[#66b858]/22 text-[#93e285]'
                              : 'text-[#83958a] hover:text-[#dce6df]',
                          ].join(' ')}
                        >
                          {fps}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="rounded-md border border-[#1a241e] bg-[#0a0e0c] px-2 py-1.5 font-mono text-[10px] leading-relaxed text-[#8a9b90]">
                    <div className="truncate text-[#a9c4b0]">{previewFolder}/</div>
                    {(zipAnimFormat === 'sequence' || zipAnimFormat === 'both') && (
                      <div className="truncate pl-2.5">
                        {mapCount > 1
                          ? `${previewMapTag}/${assetPrefix}_${previewMapTag}_frame_01..${String(zipFrames).padStart(2, '0')}.${activeExt.toLowerCase()}`
                          : `${assetPrefix}_frame_01..${String(zipFrames).padStart(2, '0')}.${activeExt.toLowerCase()}`}
                      </div>
                    )}
                    {(zipAnimFormat === 'flipbook' || zipAnimFormat === 'both') && (
                      <div className="truncate pl-2.5">
                        {`${assetPrefix}_flipbook_${zipGrid.cols}x${zipGrid.rows}${mapCount > 1 ? `_${previewMapTag}` : ''}.png`}
                      </div>
                    )}
                    <div className="truncate text-[#6e8075]">
                      + manifest.json · 1 folder per resolution
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* PBR Texture Maps Selector */}
            <div className="mb-2.5 rounded-lg border border-[#1d2822] bg-[#121815] p-2">
              <div className="mb-1.5 flex items-center justify-between">
                <span className="text-[11px] font-semibold text-[#9cb0a3]">
                  PBR Maps Included
                </span>
                <button
                  type="button"
                  disabled={enabledMapIds.length === 0}
                  onClick={toggleAllPbrMaps}
                  className={[
                    'cursor-pointer rounded px-1.5 py-0.5 text-[10.5px] font-medium transition disabled:cursor-not-allowed disabled:opacity-40',
                    allPbrSelected
                      ? 'bg-[#66b858]/20 text-[#93e285]'
                      : 'text-[#82d474] hover:bg-white/[0.05]',
                  ].join(' ')}
                >
                  {allPbrSelected
                    ? 'Single Map'
                    : enabledMapIds.length === PBR_MAP_CHANNELS.length
                      ? 'Select All 5 PBR'
                      : `Select Enabled (${enabledMapIds.length})`}
                </button>
              </div>
              <div className="flex flex-wrap gap-1">
                {PBR_MAP_CHANNELS.map((ch) => {
                  const isMapEnabled = enabledMaps[ch.id];
                  const isOn = isMapEnabled && selectedMaps.has(ch.id);
                  return (
                    <button
                      key={ch.id}
                      type="button"
                      disabled={!isMapEnabled}
                      onClick={() => toggleMapChannel(ch.id)}
                      title={
                        isMapEnabled
                          ? ch.description
                          : `${ch.label} map is disabled — turn it on below the viewport map tabs`
                      }
                      className={[
                        'inline-flex cursor-pointer items-center gap-1 rounded-[5px] border px-2 py-0.5 text-[11px] font-medium transition disabled:cursor-not-allowed disabled:opacity-40',
                        isOn
                          ? 'border-[#66b858]/55 bg-[#66b858]/18 text-[#93e285]'
                          : 'border-[#202d25] bg-[#0d1110] text-[#83958a] hover:border-[#2f4237] hover:text-[#dce6df]',
                      ].join(' ')}
                    >
                      {isOn && <Check className="h-2.5 w-2.5 shrink-0" />}
                      <span className={!isMapEnabled ? 'line-through decoration-[#ef4444]/80' : ''}>
                        {ch.shortLabel}
                      </span>
                    </button>
                  );
                })}
                {packedActive && (
                  <span
                    title={`Automatically included: ${packInfo.label} (${packInfo.channelsSummary})`}
                    className="inline-flex items-center gap-1 rounded-[5px] border border-[#d8b765]/50 bg-[#d8b765]/15 px-2 py-0.5 text-[11px] font-medium text-[#e6c97a]"
                  >
                    <Check className="h-2.5 w-2.5 shrink-0" />
                    <span>+ {packInfo.shortLabel}</span>
                  </span>
                )}
              </div>
            </div>

            {/* Quick Resolution Presets */}
            <div className="mb-2 flex flex-wrap gap-1">
              {QUICK_RESOLUTION_BUNDLES.map((b) => (
                <button
                  key={b.label}
                  type="button"
                  onClick={() => applyQuickBundle(b.items)}
                  className="cursor-pointer rounded-[5px] border border-[#223028] bg-[#131a17] px-2 py-0.5 text-[10.5px] font-medium text-[#9cb0a3] transition hover:border-[#66b858]/40 hover:bg-[#1a241f] hover:text-[#e3ebe5]"
                >
                  {b.label}
                </button>
              ))}
            </div>

            {/* Unified 8K → 16px Resolution Matrix */}
            <div className="rounded-lg border border-[#1d2822] bg-[#121815] p-2">
              <div className="mb-1.5 flex items-center justify-between">
                <span className="text-[11px] font-semibold text-[#dbe6de]">
                  Resolutions (8K → 16px)
                </span>
                <span className="text-[10.5px] text-[#788a7f]">
                  {activeStyleInfo.label} Style
                </span>
              </div>

              <div className="flex flex-wrap gap-1">
                {DESCENDING_RESOLUTIONS.map((res) => {
                  const isChecked = selected.has(res);
                  return (
                    <button
                      key={res}
                      type="button"
                      onClick={() => toggleResolution(res)}
                      className={[
                        'inline-flex cursor-pointer items-center gap-1 rounded-[5px] border px-2 py-1 font-mono text-[11px] font-medium tabular-nums transition',
                        isChecked
                          ? 'border-[#66b858]/55 bg-[#66b858]/18 text-[#93e285]'
                          : 'border-[#202d25] bg-[#0d1110] text-[#83958a] hover:border-[#2f4237] hover:text-[#dce6df]',
                      ].join(' ')}
                    >
                      {isChecked && <Check className="h-2.5 w-2.5 shrink-0" />}
                      <span>{formatResolutionLabel(res)}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Download ZIP CTA */}
            <button
              type="button"
              disabled={selectedCount === 0 || mapCount === 0}
              onClick={handleTriggerZip}
              className="mt-2.5 flex w-full cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-[#82d474] bg-[#66b858] px-3 py-2 text-xs font-semibold text-[#081207] transition hover:bg-[#82d474] active:translate-y-px disabled:cursor-not-allowed disabled:border-[#243129] disabled:bg-[#17201b] disabled:text-[#5b6d62]"
            >
              <FolderArchive className="h-3.5 w-3.5" />
              <span>
                {selectedCount === 0
                  ? 'Select at least 1 resolution'
                  : mapCount === 0
                    ? 'Enable or select at least 1 map'
                    : includeAnimation
                      ? `Download Animated ZIP (${totalFiles} ${activeExt}s · ${selectedCount} ${selectedCount === 1 ? 'Res' : 'Sizes'})`
                      : mapCount > 1
                        ? `Download ZIP (${totalFiles} ${activeExt}s · ${mapCount} Maps)`
                        : `Download ZIP (${totalFiles} ${totalFiles === 1 ? 'image' : 'images'})`}
              </span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
});
