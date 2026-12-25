import React, { useEffect, useRef, useState } from 'react';
import {
  Check,
  ChevronDown,
  Download,
  FolderArchive,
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

interface DownloadMenuProps {
  activeDetailLevel: DetailLevel;
  activeResolution: TextureResolution;
  activeMapChannel: PbrMapChannel;
  isExporting: boolean;
  onDownloadActive: () => void;
  onDownloadZip: (targets: BatchExportTarget[], channels: PbrMapChannel[]) => void;
  onCancelExport: () => void;
}

export const DownloadMenu: React.FC<DownloadMenuProps> = ({
  activeDetailLevel,
  activeResolution,
  activeMapChannel,
  isExporting,
  onDownloadActive,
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
  const containerRef = useRef<HTMLDivElement | null>(null);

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

  const selectedCount = selected.size;
  const mapCount = selectedMaps.size;
  const totalPngs = selectedCount * mapCount;
  const allPbrSelected = mapCount === PBR_MAP_CHANNELS.length;
  const activeLodInfo = DETAIL_LEVEL_BY_KEY[activeDetailLevel];
  const activeMapInfo = PBR_MAP_CHANNEL_BY_ID[activeMapChannel];

  const handleTriggerZip = () => {
    if (selectedCount === 0 || mapCount === 0 || isExporting) return;
    const targets = Array.from(selected).map(parseTargetKey);
    const lodRank: Record<DetailLevel, number> = { max: 3, high: 2, medium: 1, low: 0 };
    targets.sort((a, b) => {
      if (b.resolution !== a.resolution) return b.resolution - a.resolution;
      return lodRank[b.detailLevel] - lodRank[a.detailLevel];
    });
    const orderedChannels = PBR_MAP_CHANNELS.map((c) => c.id).filter((id) =>
      selectedMaps.has(id)
    );
    setOpen(false);
    onDownloadZip(targets, orderedChannels);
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
        title="Download PNG or Multi-LOD PBR ZIP Bundle"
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
          className="fixed top-12 right-2.5 z-50 w-[min(360px,calc(100vw-20px))] overflow-hidden rounded-xl border border-[#26352c] bg-[#0e1311]/98 shadow-[0_20px_50px_rgba(0,0,0,0.78)] backdrop-blur-xl sm:absolute sm:top-full sm:right-0 sm:mt-1.5"
        >
          {/* Option 1: Single Active Image */}
          <div className="p-2">
            <button
              type="button"
              onClick={() => {
                setOpen(false);
                onDownloadActive();
              }}
              className="flex w-full cursor-pointer items-center justify-between gap-2 rounded-lg border border-[#24332a] bg-[#141c19] px-3 py-2.5 text-left transition hover:border-[#66b858]/45 hover:bg-[#19241f]"
            >
              <div className="flex items-center gap-2.5">
                <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-[#66b858]/16 text-[#82d474]">
                  <ImageDown className="h-4 w-4" />
                </div>
                <div>
                  <div className="text-xs font-semibold text-[#e3ebe5]">
                    Download Active PNG
                  </div>
                  <div className="text-[11px] text-[#8a9b90]">
                    {activeLodInfo.label} ·{' '}
                    <span className="font-mono text-[#a9c4b0]">
                      {formatResolutionLabel(activeResolution)}
                    </span>{' '}
                    · <span className="text-[#c5d6cb]">{activeMapInfo.label}</span>
                  </div>
                </div>
              </div>
              <span className="rounded bg-[#1e2a23] px-1.5 py-0.5 font-mono text-[10px] text-[#82d474]">
                1 PNG
              </span>
            </button>
          </div>

          <div className="border-t border-[#1f2b24]" />

          {/* Option 2: Multi-Image LOD + PBR ZIP Builder */}
          <div className="flex flex-col p-2.5">
            <div className="mb-2 flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <FolderArchive className="h-3.5 w-3.5 text-[#82d474]" />
                <span className="text-xs font-semibold text-[#e3ebe5]">
                  Multi-LOD PBR ZIP Pack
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

            {/* PBR Texture Maps Selector */}
            <div className="mb-2.5 rounded-lg border border-[#1d2822] bg-[#121815] p-2">
              <div className="mb-1.5 flex items-center justify-between">
                <span className="text-[10.5px] font-semibold uppercase tracking-wider text-[#8a9b90]">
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
            <div className="studio-scroll max-h-[36dvh] space-y-2 overflow-y-auto pr-0.5">
              {LOD_ORDER.map((lod) => {
                const info = DETAIL_LEVEL_BY_KEY[lod];
                const resOptions = RESOLUTIONS_BY_LOD[lod];
                const accentDot =
                  lod === 'max'
                    ? 'bg-[#82d474]'
                    : lod === 'high'
                      ? 'bg-[#66b858]'
                      : lod === 'medium'
                        ? 'bg-[#d4a858]'
                        : 'bg-[#58a8b8]';

                return (
                  <div
                    key={lod}
                    className="rounded-lg border border-[#1d2822] bg-[#121815] p-2"
                  >
                    <div className="mb-1.5 flex items-center justify-between">
                      <div className="flex items-center gap-1.5">
                        <span className={`h-1.5 w-1.5 rounded-full ${accentDot}`} />
                        <span className="text-[11.5px] font-semibold text-[#dbe6de]">
                          {info.label}
                        </span>
                        <span className="text-[10.5px] text-[#788a7f]">
                          {info.subtitle}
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
