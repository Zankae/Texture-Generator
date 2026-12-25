import React, { useEffect, useRef, useState } from 'react';
import {
  Check,
  ChevronDown,
  Download,
  Film,
  FolderArchive,
  Grid3X3,
  ImageDown,
  X,
} from 'lucide-react';
import {
  DETAIL_LEVEL_BY_KEY,
  formatResolutionLabel,
  PBR_MAP_CHANNEL_BY_ID,
  PBR_MAP_CHANNELS,
  RESOLUTIONS_BY_LOD,
  type DetailLevel,
  type PbrMapChannel,
  type TextureResolution,
} from '../engine/schema';
import {
  ANIMATION_FPS_PRESETS,
  ANIMATION_FRAME_PRESETS,
  computeFlipbookGrid,
  computeSafeFlipbookLayout,
  formatLodFolderName,
  type AnimationExportFormat,
  type AnimationExportOptions,
} from '../utils/animationExport';

export interface BatchExportTarget {
  detailLevel: DetailLevel;
  resolution: TextureResolution;
}

const LOD_ORDER: DetailLevel[] = ['max', 'high', 'medium', 'low'];

function targetKey(lod: DetailLevel, res: TextureResolution): string {
  return `${lod}:${res}`;
}

function parseTargetKey(k: string): BatchExportTarget {
  const [lod, resStr] = k.split(':');
  return {
    detailLevel: lod as DetailLevel,
    resolution: Number(resStr) as TextureResolution,
  };
}

const QUICK_LOD_BUNDLES: { label: string; items: BatchExportTarget[] }[] = [
  {
    label: 'Game LOD (8K→128px)',
    items: [
      { detailLevel: 'max', resolution: 8192 },
      { detailLevel: 'high', resolution: 4096 },
      { detailLevel: 'medium', resolution: 2048 },
      { detailLevel: 'low', resolution: 512 },
      { detailLevel: 'low', resolution: 128 },
    ],
  },
  {
    label: 'Anim LOD (1K→128px)',
    items: [
      { detailLevel: 'high', resolution: 1024 },
      { detailLevel: 'medium', resolution: 1024 },
      { detailLevel: 'low', resolution: 256 },
      { detailLevel: 'low', resolution: 128 },
    ],
  },
  {
    label: '4K→64px Pack',
    items: [
      { detailLevel: 'max', resolution: 4096 },
      { detailLevel: 'high', resolution: 2048 },
      { detailLevel: 'medium', resolution: 1024 },
      { detailLevel: 'low', resolution: 256 },
      { detailLevel: 'low', resolution: 64 },
    ],
  },
  {
    label: 'Pixel Mips',
    items: [
      { detailLevel: 'low', resolution: 512 },
      { detailLevel: 'low', resolution: 256 },
      { detailLevel: 'low', resolution: 128 },
      { detailLevel: 'low', resolution: 64 },
      { detailLevel: 'low', resolution: 32 },
    ],
  },
];

const DEFAULT_SELECTION: BatchExportTarget[] = [
  { detailLevel: 'max', resolution: 8192 },
  { detailLevel: 'high', resolution: 4096 },
  { detailLevel: 'medium', resolution: 2048 },
  { detailLevel: 'low', resolution: 512 },
  { detailLevel: 'low', resolution: 128 },
];

const ANIM_FORMAT_OPTIONS: { id: AnimationExportFormat; label: string; desc: string }[] = [
  { id: 'sequence', label: 'Frames', desc: 'Numbered PNG sequence inside each LOD folder' },
  { id: 'flipbook', label: 'Flipbook', desc: 'Single grid sprite sheet PNG per LOD' },
  { id: 'both', label: 'Both', desc: 'Both PNG frame sequence and flipbook sheet per LOD' },
];

interface DownloadMenuProps {
  activeDetailLevel: DetailLevel;
  activeResolution: TextureResolution;
  activeMapChannel: PbrMapChannel;
  animFrameCount: number;
  animFps: number;
  animActive: boolean;
  isExporting: boolean;
  onDownloadActive: () => void;
  onDownloadFlipbook: (frameCount: number, fps: number) => void;
  onDownloadZip: (
    targets: BatchExportTarget[],
    channels: PbrMapChannel[],
    animation: AnimationExportOptions
  ) => void;
  onCancelExport: () => void;
}

export const DownloadMenu: React.FC<DownloadMenuProps> = ({
  activeDetailLevel,
  activeResolution,
  activeMapChannel,
  animFrameCount,
  animFps,
  animActive,
  isExporting,
  onDownloadActive,
  onDownloadFlipbook,
  onDownloadZip,
  onCancelExport,
}) => {
  const [open, setOpen] = useState(false);
  const [selected, setSelected] = useState<Set<string>>(
    () => new Set(DEFAULT_SELECTION.map((t) => targetKey(t.detailLevel, t.resolution)))
  );
  const [selectedMaps, setSelectedMaps] = useState<Set<PbrMapChannel>>(
    () => new Set<PbrMapChannel>(['albedo'])
  );
  const [includeAnimation, setIncludeAnimation] = useState<boolean>(false);
  const [zipFrames, setZipFrames] = useState<number>(animFrameCount);
  const [zipFps, setZipFps] = useState<number>(animFps);
  const [zipAnimFormat, setZipAnimFormat] = useState<AnimationExportFormat>('sequence');
  const containerRef = useRef<HTMLDivElement | null>(null);

  // Sync default ZIP frame count when user changes it in the Animation panel
  useEffect(() => {
    setZipFrames(animFrameCount);
  }, [animFrameCount]);

  useEffect(() => {
    setZipFps(animFps);
  }, [animFps]);

  // If the user currently has live animation active when opening Export, default ZIP animation on if untouched
  const prevOpenRef = useRef(false);
  useEffect(() => {
    if (open && !prevOpenRef.current && animActive) {
      setIncludeAnimation(true);
    }
    prevOpenRef.current = open;
  }, [open, animActive]);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    document.addEventListener('mousedown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [open]);

  const toggleItem = (lod: DetailLevel, res: TextureResolution) => {
    const k = targetKey(lod, res);
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(k)) next.delete(k);
      else next.add(k);
      return next;
    });
  };

  const toggleMapChannel = (ch: PbrMapChannel) => {
    setSelectedMaps((prev) => {
      const next = new Set(prev);
      if (next.has(ch)) {
        if (next.size > 1) next.delete(ch);
      } else {
        next.add(ch);
      }
      return next;
    });
  };

  const toggleAllPbrMaps = () => {
    setSelectedMaps((prev) => {
      if (prev.size === PBR_MAP_CHANNELS.length) {
        return new Set<PbrMapChannel>(['albedo']);
      }
      return new Set<PbrMapChannel>(PBR_MAP_CHANNELS.map((c) => c.id));
    });
  };

  const applyQuickBundle = (items: BatchExportTarget[]) => {
    setSelected(new Set(items.map((t) => targetKey(t.detailLevel, t.resolution))));
  };

  const orderedTargets = (() => {
    const targets = Array.from(selected).map(parseTargetKey);
    const lodRank: Record<DetailLevel, number> = { max: 3, high: 2, medium: 1, low: 0 };
    targets.sort((a, b) => {
      if (b.resolution !== a.resolution) return b.resolution - a.resolution;
      return lodRank[b.detailLevel] - lodRank[a.detailLevel];
    });
    return targets;
  })();

  const selectedCount = orderedTargets.length;
  const mapCount = selectedMaps.size;
  const perLodFiles = !includeAnimation
    ? mapCount
    : zipAnimFormat === 'sequence'
      ? zipFrames * mapCount
      : zipAnimFormat === 'flipbook'
        ? mapCount
        : (zipFrames + 1) * mapCount;
  const totalPngs = selectedCount * perLodFiles;
  const allPbrSelected = mapCount === PBR_MAP_CHANNELS.length;
  const activeLodInfo = DETAIL_LEVEL_BY_KEY[activeDetailLevel];
  const activeMapInfo = PBR_MAP_CHANNEL_BY_ID[activeMapChannel];

  const activeFlipbookLayout = computeSafeFlipbookLayout(activeResolution, zipFrames);
  const zipGrid = computeFlipbookGrid(zipFrames);
  const firstTarget = orderedTargets[0];
  const previewFolder = firstTarget
    ? formatLodFolderName(0, firstTarget.detailLevel, firstTarget.resolution)
    : 'LOD0_high_1K';

  const handleTriggerZip = () => {
    if (selectedCount === 0 || mapCount === 0 || isExporting) return;
    const orderedChannels = PBR_MAP_CHANNELS.map((c) => c.id).filter((id) =>
      selectedMaps.has(id)
    );
    setOpen(false);
    onDownloadZip(orderedTargets, orderedChannels, {
      enabled: includeAnimation,
      frameCount: zipFrames,
      fps: zipFps,
      format: zipAnimFormat,
    });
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
          'inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-[7px] border px-2.5 py-1.5 text-xs font-medium transition active:translate-y-px whitespace-nowrap',
          open
            ? 'border-[#66b858]/50 bg-[#66b858]/15 text-[#82d474]'
            : 'border-[#1f2b24] bg-[#131917] text-[#e3ebe5] hover:border-[#2d3e34] hover:bg-[#19221e]',
        ].join(' ')}
        title="Download PNG, Flipbook Sprite Sheet, or Multi-LOD ZIP Pack"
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
          className="studio-scroll fixed top-12 right-2.5 z-50 max-h-[calc(100dvh-64px)] w-[min(378px,calc(100vw-20px))] overflow-y-auto rounded-xl border border-[#26352c] bg-[#0e1311]/98 shadow-[0_20px_50px_rgba(0,0,0,0.78)] backdrop-blur-xl sm:absolute sm:top-full sm:right-0 sm:mt-1.5"
        >
          {/* Option 1 & 2: Single PNG + Single Flipbook Sprite Sheet */}
          <div className="space-y-1.5 p-2">
            <button
              type="button"
              onClick={() => {
                setOpen(false);
                onDownloadActive();
              }}
              className="flex w-full cursor-pointer items-center justify-between gap-2 rounded-lg border border-[#24332a] bg-[#141c19] px-3 py-2 text-left transition hover:border-[#66b858]/45 hover:bg-[#19241f]"
            >
              <div className="flex min-w-0 items-center gap-2.5">
                <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-[#66b858]/16 text-[#82d474]">
                  <ImageDown className="h-4 w-4" />
                </div>
                <div className="min-w-0">
                  <div className="text-xs font-semibold text-[#e3ebe5]">
                    Download Active PNG
                  </div>
                  <div className="truncate text-[11px] text-[#8a9b90]">
                    {activeLodInfo.label} ·{' '}
                    <span className="font-mono tabular-nums text-[#a9c4b0]">
                      {formatResolutionLabel(activeResolution)}
                    </span>{' '}
                    · <span className="text-[#c5d6cb]">{activeMapInfo.label}</span>
                  </div>
                </div>
              </div>
              <span className="shrink-0 font-mono text-[10.5px] tabular-nums text-[#82d474]">
                1 PNG
              </span>
            </button>

            <button
              type="button"
              onClick={() => {
                setOpen(false);
                onDownloadFlipbook(zipFrames, zipFps);
              }}
              className="flex w-full cursor-pointer items-center justify-between gap-2 rounded-lg border border-[#24332a] bg-[#141c19] px-3 py-2 text-left transition hover:border-[#66b858]/45 hover:bg-[#19241f]"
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
                    {activeFlipbookLayout.downscaled ? ' (8K cap)' : ''}
                  </div>
                </div>
              </div>
              <span className="shrink-0 font-mono text-[10.5px] tabular-nums text-[#82d474]">
                Sheet
              </span>
            </button>
          </div>

          <div className="border-t border-[#1f2b24]" />

          {/* Option 3: Multi-LOD · PBR · Animation ZIP Pack Builder */}
          <div className="flex flex-col p-2.5">
            <div className="mb-2 flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <FolderArchive className="h-3.5 w-3.5 text-[#82d474]" />
                <span className="text-xs font-semibold text-[#e3ebe5]">
                  Multi-LOD ZIP Pack
                </span>
              </div>
              <div className="flex items-center gap-1.5">
                <span className="font-mono text-[10.5px] tabular-nums text-[#8a9b90]">
                  {selectedCount} LOD · {totalPngs} PNG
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
                  <span>Include Wind Animation</span>
                </label>
                {includeAnimation && (
                  <span className="font-mono text-[10.5px] tabular-nums text-[#82d474]">
                    {zipFrames}f · {zipGrid.cols}×{zipGrid.rows}
                  </span>
                )}
              </div>

              {includeAnimation && (
                <div className="mt-2 space-y-2 border-t border-[#1e2a23] pt-2">
                  {/* Frame Count */}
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

                  {/* Format: Frames Sequence / Flipbook Sheet / Both */}
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] text-[#8a9b90]">Format</span>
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

                  {/* Target FPS Metadata */}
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

                  {/* Clean Readable ZIP Folder Layout Preview */}
                  <div className="rounded-md border border-[#1a241e] bg-[#0a0e0c] px-2 py-1.5 font-mono text-[10px] leading-relaxed text-[#8a9b90]">
                    <div className="truncate text-[#a9c4b0]">{previewFolder}/</div>
                    {(zipAnimFormat === 'sequence' || zipAnimFormat === 'both') && (
                      <div className="truncate pl-2.5">
                        {mapCount > 1
                          ? `albedo/grass_albedo_frame_01..${String(zipFrames).padStart(2, '0')}.png`
                          : `grass_frame_01..${String(zipFrames).padStart(2, '0')}.png`}
                      </div>
                    )}
                    {(zipAnimFormat === 'flipbook' || zipAnimFormat === 'both') && (
                      <div className="truncate pl-2.5">
                        {`grass_flipbook_${zipGrid.cols}x${zipGrid.rows}${mapCount > 1 ? '_albedo' : ''}.png`}
                      </div>
                    )}
                    <div className="truncate text-[#6e8075]">
                      + manifest.json · 1 folder per LOD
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
                  onClick={toggleAllPbrMaps}
                  className={[
                    'cursor-pointer rounded px-1.5 py-0.5 text-[10.5px] font-medium transition',
                    allPbrSelected
                      ? 'bg-[#66b858]/20 text-[#93e285]'
                      : 'text-[#82d474] hover:bg-white/[0.05]',
                  ].join(' ')}
                >
                  {allPbrSelected ? 'Color Only' : 'Select All 5 PBR'}
                </button>
              </div>
              <div className="flex flex-wrap gap-1">
                {PBR_MAP_CHANNELS.map((ch) => {
                  const isOn = selectedMaps.has(ch.id);
                  return (
                    <button
                      key={ch.id}
                      type="button"
                      onClick={() => toggleMapChannel(ch.id)}
                      title={ch.description}
                      className={[
                        'inline-flex cursor-pointer items-center gap-1 rounded-[5px] border px-2 py-0.5 text-[11px] font-medium transition',
                        isOn
                          ? 'border-[#66b858]/55 bg-[#66b858]/18 text-[#93e285]'
                          : 'border-[#202d25] bg-[#0d1110] text-[#83958a] hover:border-[#2f4237] hover:text-[#dce6df]',
                      ].join(' ')}
                    >
                      {isOn && <Check className="h-2.5 w-2.5 shrink-0" />}
                      <span>{ch.shortLabel}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Quick Game LOD Presets */}
            <div className="mb-2 flex flex-wrap gap-1">
              {QUICK_LOD_BUNDLES.map((b) => (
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

            {/* Per-LOD Resolution Matrix */}
            <div className="studio-scroll max-h-[28dvh] space-y-2 overflow-y-auto pr-0.5">
              {LOD_ORDER.map((lod) => {
                const info = DETAIL_LEVEL_BY_KEY[lod];
                const resOptions = RESOLUTIONS_BY_LOD[lod];

                return (
                  <div
                    key={lod}
                    className="rounded-lg border border-[#1d2822] bg-[#121815] p-2"
                  >
                    <div className="mb-1.5 flex items-center justify-between">
                      <div className="flex items-center gap-1.5">
                        <span className="text-[11.5px] font-semibold text-[#dbe6de]">
                          {info.label}
                        </span>
                        <span className="text-[10.5px] text-[#788a7f]">
                          · {info.subtitle}
                        </span>
                      </div>
                    </div>

                    <div className="flex flex-wrap gap-1">
                      {resOptions.map((opt) => {
                        const isChecked = selected.has(targetKey(lod, opt.value));
                        return (
                          <button
                            key={opt.value}
                            type="button"
                            onClick={() => toggleItem(lod, opt.value)}
                            className={[
                              'inline-flex cursor-pointer items-center gap-1 rounded-[5px] border px-2 py-1 font-mono text-[11px] font-medium tabular-nums transition',
                              isChecked
                                ? 'border-[#66b858]/55 bg-[#66b858]/18 text-[#93e285]'
                                : 'border-[#202d25] bg-[#0d1110] text-[#83958a] hover:border-[#2f4237] hover:text-[#dce6df]',
                            ].join(' ')}
                          >
                            {isChecked && <Check className="h-2.5 w-2.5 shrink-0" />}
                            <span>{opt.label}</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Download ZIP CTA */}
            <button
              type="button"
              disabled={selectedCount === 0}
              onClick={handleTriggerZip}
              className="mt-2.5 flex w-full cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-[#82d474] bg-[#66b858] px-3 py-2 text-xs font-semibold text-[#081207] transition hover:bg-[#82d474] active:translate-y-px disabled:cursor-not-allowed disabled:border-[#243129] disabled:bg-[#17201b] disabled:text-[#5b6d62]"
            >
              <FolderArchive className="h-3.5 w-3.5" />
              <span>
                {selectedCount === 0
                  ? 'Select at least 1 resolution'
                  : includeAnimation
                    ? `Download Animated ZIP (${totalPngs} PNGs · ${selectedCount} ${selectedCount === 1 ? 'LOD' : 'LODs'})`
                    : mapCount > 1
                      ? `Download ZIP (${totalPngs} PNGs · ${mapCount} PBR Maps)`
                      : `Download ZIP (${totalPngs} ${totalPngs === 1 ? 'image' : 'images'})`}
              </span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
