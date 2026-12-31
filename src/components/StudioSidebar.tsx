import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Lock,
  LockOpen,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Square,
} from 'lucide-react';
import {
  DEFAULT_PARAMS,
  formatResolutionLabel,
  SLIDER_SECTIONS,
  type ParamKey,
  type TextureResolution,
  type TextureStyle,
} from '../engine/schema';
import { getTimeOfDayPhase } from '../engine/timeOfDay';
import type { UserPreset } from '../presets/presetStore';
import {
  ANIM_PLAYBACK_FPS_OPTIONS,
  formatFrameIndex,
} from '../utils/animationExport';
import { PresetDropdown } from './PresetDropdown';
import { StudioSlider } from './StudioSlider';

export interface SidebarAnimationControls {
  active: boolean;
  playing: boolean;
  baking: boolean;
  bakeProgress: { frame: number; totalFrames: number; pct: number } | null;
  bakedReady: boolean;
  bakeStale: boolean;
  bakedResolution: number;
  workspaceResolution: TextureResolution;
  phase: number;
  frameCount: number;
  playbackFps: number;
  onTogglePlay: () => void;
  onBakeLoop: () => void;
  onCancelBake: () => void;
  onScrubPhase: (phase: number) => void;
  onStepFrame: (delta: number) => void;
  onChangeFrameCount: (count: number) => void;
  onChangePlaybackFps: (fps: number) => void;
  onResetPose: () => void;
}

const SIDEBAR_FRAME_OPTIONS = [8, 12, 16, 24, 32] as const;

export interface GenericSliderDef<TKey extends string = string> {
  key: TKey;
  label: string;
  min: number;
  max: number;
  step: number;
  fineStep?: number;
  def: number;
  fmt: (v: number) => string;
  options?: string[];
  styles?: TextureStyle[];
}

export interface GenericSliderSection<TKey extends string = string> {
  id: string;
  title: string;
  defaultOpen: boolean;
  styles?: TextureStyle[];
  sliders: GenericSliderDef<TKey>[];
}

interface StudioSidebarProps<TKey extends string = ParamKey> {
  open: boolean;
  onClose: () => void;
  textureStyle: TextureStyle;
  params: Record<TKey, number>;
  sections?: GenericSliderSection<TKey>[];
  defaultParams?: Record<TKey, number>;
  presets: UserPreset<Record<TKey, number>>[];
  builtInPresets: UserPreset<Record<TKey, number>>[];
  activePresetId: string | null;
  lockedParams: ReadonlySet<TKey>;
  liveUpdate: boolean;
  animationControls?: SidebarAnimationControls;
  onToggleLiveUpdate: (checked: boolean) => void;
  onToggleLockParam: (key: TKey) => void;
  onUnlockAllParams: () => void;
  onSelectPreset: (preset: UserPreset<Record<TKey, number>>) => void;
  onToggleFavoritePreset: (id: string) => void;
  onDeletePreset: (id: string) => void;
  onRenamePreset: (id: string, nextName: string) => void;
  onOverwritePreset: (id: string, thumbnail: string) => void;
  onDuplicatePreset: (preset: UserPreset<Record<TKey, number>>) => void;
  onExportPresetsJson: () => void;
  onImportPresetsJson: (jsonText: string) => { importedCount: number; error?: string };
  onRequestThumbnail: () => string;
  onSavePreset: (name: string, favorite: boolean, thumbnail: string) => void;
  onChangeParam: (key: TKey, value: number) => void;
  onResetParam: (key: TKey) => void;
  onResetAll: () => void;
}

function StudioSidebarInner<TKey extends string = ParamKey>({
  open,
  onClose,
  textureStyle,
  params,
  sections,
  defaultParams,
  presets,
  builtInPresets,
  activePresetId,
  lockedParams,
  liveUpdate,
  animationControls,
  onToggleLiveUpdate,
  onToggleLockParam,
  onUnlockAllParams,
  onSelectPreset,
  onToggleFavoritePreset,
  onDeletePreset,
  onRenamePreset,
  onOverwritePreset,
  onDuplicatePreset,
  onExportPresetsJson,
  onImportPresetsJson,
  onRequestThumbnail,
  onSavePreset,
  onChangeParam,
  onResetParam,
  onResetAll,
}: StudioSidebarProps<TKey>) {
  const activeSections = (sections ?? (SLIDER_SECTIONS as unknown as GenericSliderSection<TKey>[])) as GenericSliderSection<TKey>[];
  const activeDefaults = (defaultParams ?? (DEFAULT_PARAMS as unknown as Record<TKey, number>)) as Record<TKey, number>;

  const onChangeParamRef = useRef(onChangeParam);
  onChangeParamRef.current = onChangeParam;

  const sliderChangeHandlers = useMemo(() => {
    const map = {} as Record<TKey, (nextVal: number) => void>;
    for (const sec of activeSections) {
      for (const s of sec.sliders) {
        const key = s.key;
        map[key] = (nextVal: number) => onChangeParamRef.current(key, nextVal);
      }
    }
    return map;
  }, [activeSections]);
  const [openSections, setOpenSections] = useState<Record<string, boolean>>(() =>
    activeSections.reduce<Record<string, boolean>>((acc, s) => {
      acc[s.id] = s.defaultOpen;
      return acc;
    }, {})
  );
  // Resizable bottom sheet height percentage on phone (< md)
  const [mobileHeightPct, setMobileHeightPct] = useState<number>(44);
  const [isDraggingSheet, setIsDraggingSheet] = useState<boolean>(false);
  const asideRef = useRef<HTMLElement | null>(null);
  const dragRef = useRef<{
    pointerId: number;
    startY: number;
    startPct: number;
    currentPct: number;
    parentHeight: number;
    moved: boolean;
    cleanup: () => void;
  } | null>(null);
  const lastTapTimeRef = useRef<number>(0);

  // Clean up any active window drag listeners if the sidebar closes or unmounts mid-drag
  useEffect(() => {
    if (!open && dragRef.current) {
      dragRef.current.cleanup();
      dragRef.current = null;
      setIsDraggingSheet(false);
    }
    return () => {
      dragRef.current?.cleanup();
      dragRef.current = null;
    };
  }, [open]);

  // Auto-open the dedicated style controls panel when user switches into Painterly or Stylized
  useEffect(() => {
    if (textureStyle === 'painterly') {
      setOpenSections((prev) => (prev.painterlyOil ? prev : { ...prev, painterlyOil: true }));
    } else if (textureStyle === 'stylized') {
      setOpenSections((prev) => (prev.stylizedArt ? prev : { ...prev, stylizedArt: true }));
    }
  }, [textureStyle]);

  const toggleSection = (id: string) => {
    setOpenSections((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const handleCycleSheetHeight = () => {
    setMobileHeightPct((cur) => (cur < 40 ? 44 : cur < 58 ? 64 : 30));
  };

  const handleSheetPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    if (dragRef.current) return;
    const aside = asideRef.current;
    const parent = aside?.parentElement;
    if (!aside || !parent) return;
    const parentHeight = parent.getBoundingClientRect().height;
    if (parentHeight <= 0) return;

    e.preventDefault();
    e.stopPropagation();

    const target = e.currentTarget;
    const pointerId = e.pointerId;
    try {
      target.setPointerCapture(pointerId);
    } catch {
      // Ignore if pointer capture is unavailable on this browser/input type
    }

    const onMove = (ev: PointerEvent) => {
      const d = dragRef.current;
      if (!d || ev.pointerId !== d.pointerId) return;
      if (Math.abs(ev.clientY - d.startY) > 4) {
        d.moved = true;
      }
      const deltaPct = ((d.startY - ev.clientY) / d.parentHeight) * 100;
      const nextPct = Math.max(12, Math.min(76, d.startPct + deltaPct));
      d.currentPct = nextPct;
      asideRef.current?.style.setProperty('--mobile-sheet-h', `${nextPct}%`);
    };

    const finishDrag = (ev: PointerEvent) => {
      const d = dragRef.current;
      if (!d || ev.pointerId !== d.pointerId) return;
      d.cleanup();
      dragRef.current = null;
      setIsDraggingSheet(false);

      if (!d.moved) {
        asideRef.current?.style.setProperty('--mobile-sheet-h', `${d.startPct}%`);
        const now = performance.now();
        if (now - lastTapTimeRef.current < 320) {
          lastTapTimeRef.current = 0;
          handleCycleSheetHeight();
        } else {
          lastTapTimeRef.current = now;
        }
        return;
      }

      lastTapTimeRef.current = 0;
      const finalPct = d.currentPct;
      if (finalPct < 17) {
        asideRef.current?.style.setProperty('--mobile-sheet-h', '44%');
        setMobileHeightPct(44);
        onClose();
      } else {
        const resolvedPct = finalPct < 24 ? 24 : finalPct;
        asideRef.current?.style.setProperty('--mobile-sheet-h', `${resolvedPct}%`);
        setMobileHeightPct(resolvedPct);
      }
    };

    const cleanup = () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', finishDrag);
      window.removeEventListener('pointercancel', finishDrag);
      try {
        if (target.hasPointerCapture(pointerId)) {
          target.releasePointerCapture(pointerId);
        }
      } catch {
        // Ignore capture release errors
      }
    };

    dragRef.current = {
      pointerId,
      startY: e.clientY,
      startPct: mobileHeightPct,
      currentPct: mobileHeightPct,
      parentHeight,
      moved: false,
      cleanup,
    };

    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', finishDrag);
    window.addEventListener('pointercancel', finishDrag);
    setIsDraggingSheet(true);
  };

  const handleSheetKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'ArrowUp') {
      e.preventDefault();
      setMobileHeightPct((cur) => Math.min(76, cur + 6));
    } else if (e.key === 'ArrowDown') {
      e.preventDefault();
      setMobileHeightPct((cur) => Math.max(24, cur - 6));
    } else if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      handleCycleSheetHeight();
    }
  };

  if (!open) return null;

  const visibleSections = activeSections.filter(
    (sec) => !sec.styles || sec.styles.includes(textureStyle)
  );
  const activeHeightPct = dragRef.current ? dragRef.current.currentPct : mobileHeightPct;

  return (
    <aside
      ref={asideRef}
      style={{ '--mobile-sheet-h': `${activeHeightPct}%` } as React.CSSProperties}
      className={[
        'relative z-20 flex shrink-0 flex-col bg-[#0d1110]',
        'h-[var(--mobile-sheet-h)] w-full border-t border-[#293a30] shadow-[0_-8px_24px_rgba(0,0,0,0.45)]',
        'md:z-auto md:h-full md:w-[296px] md:border-t-0 md:border-r md:border-[#1f2b24] md:shadow-none lg:w-[328px]',
        isDraggingSheet ? 'select-none' : 'transition-[height] duration-150 ease-out md:transition-none',
      ].join(' ')}
      aria-label="Texture Parameters"
    >
      {/* Mobile Drag-to-Resize Handle Bar (generous touch target; drag to resize, double-tap to cycle size) */}
      <div
        role="slider"
        tabIndex={0}
        aria-orientation="vertical"
        aria-label="Resize controls panel"
        aria-valuemin={12}
        aria-valuemax={76}
        aria-valuenow={Math.round(activeHeightPct)}
        onPointerDown={handleSheetPointerDown}
        onTouchStart={(e) => e.stopPropagation()}
        onKeyDown={handleSheetKeyDown}
        className={[
          'relative flex h-9 shrink-0 cursor-ns-resize touch-none select-none items-center justify-center border-b border-[#19231d] transition-colors md:hidden',
          isDraggingSheet ? 'bg-[#151e1a]' : 'bg-[#101614] active:bg-[#151e1a]',
        ].join(' ')}
        title="Drag to resize controls panel (double-tap to toggle size)"
      >
        <div
          className={[
            'h-[5px] rounded-full transition-all duration-150',
            isDraggingSheet ? 'w-16 bg-[#82d474]' : 'w-12 bg-[#4a6253]',
          ].join(' ')}
        />
      </div>

      {/* Compact Header: Single row on phone (< md), stacked 2-row on tablet/desktop (md+) */}
      <div className="flex shrink-0 items-center gap-1.5 border-b border-[#1f2b24] px-2 py-1.5 md:flex-col md:items-stretch md:gap-2 md:px-3 md:py-2">
        <div className="min-w-0 flex-1 md:flex-none">
          <PresetDropdown
            presets={presets}
            builtInPresets={builtInPresets}
            activePresetId={activePresetId}
            onSelectPreset={onSelectPreset}
            onToggleFavorite={onToggleFavoritePreset}
            onDeletePreset={onDeletePreset}
            onRenamePreset={onRenamePreset}
            onOverwritePreset={onOverwritePreset}
            onDuplicatePreset={onDuplicatePreset}
            onExportPresetsJson={onExportPresetsJson}
            onImportPresetsJson={onImportPresetsJson}
            onRequestThumbnail={onRequestThumbnail}
            onSavePreset={onSavePreset}
          />
        </div>

        <div className="flex shrink-0 items-center justify-between gap-1.5 md:gap-2">
          <label className="inline-flex cursor-pointer select-none items-center gap-1.5 text-[11px] font-medium text-[#c5d4c9] md:gap-2 md:text-xs">
            <input
              type="checkbox"
              checked={liveUpdate}
              onChange={(e) => onToggleLiveUpdate(e.target.checked)}
              className="h-3.5 w-3.5 cursor-pointer accent-[#66b858]"
            />
            <span className="md:hidden">Live</span>
            <span className="hidden md:inline">Live Update</span>
          </label>

          <div className="flex items-center gap-1">
            {lockedParams.size > 0 && (
              <button
                type="button"
                onClick={onUnlockAllParams}
                className="inline-flex h-6.5 cursor-pointer items-center gap-1 rounded-md border border-[#d8b765]/45 bg-[#d8b765]/12 px-1.5 text-[10.5px] font-medium text-[#e6c97a] transition hover:bg-[#d8b765]/22 md:h-7"
                title="Unlock all locked parameters"
                aria-label={`Unlock all ${lockedParams.size} locked parameters`}
              >
                <LockOpen className="h-3 w-3" />
                <span className="font-mono tabular-nums">{lockedParams.size}</span>
              </button>
            )}
            <button
              type="button"
              onClick={onResetAll}
              className="inline-flex h-6.5 w-6.5 items-center justify-center rounded-md border border-[#1f2b24] bg-[#131917] text-[#8a9b90] hover:border-[#2d3e34] hover:text-[#e3ebe5] md:h-7 md:w-7 cursor-pointer"
              title="Reset defaults"
              aria-label="Reset defaults"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={onClose}
              className="inline-flex h-6.5 w-6.5 items-center justify-center rounded-md border border-[#1f2b24] bg-[#131917] text-[#8a9b90] hover:border-[#2d3e34] hover:text-[#e3ebe5] md:hidden cursor-pointer"
              title="Hide controls"
              aria-label="Hide controls"
            >
              <ChevronDown className="h-4 w-4" />
            </button>
          </div>
        </div>
      </div>

      {/* Collapsible Parameter Sections */}
      <div className="studio-scroll flex-1 overflow-y-auto px-2 pt-1.5 pb-3 md:px-2.5 md:pt-2 md:pb-4">
        {visibleSections.map((sec) => {
          const isOpen = !!openSections[sec.id];
          const visibleSliders = sec.sliders.filter(
            (s) => !s.styles || s.styles.includes(textureStyle)
          );
          if (visibleSliders.length === 0) return null;

          const isAnimSec = sec.id === 'animation';
          const curFrameIdx = animationControls
            ? Math.min(
                animationControls.frameCount - 1,
                Math.floor(
                  (((animationControls.phase % 1) + 1) % 1) * animationControls.frameCount
                )
              )
            : 0;

          return (
            <div
              key={sec.id}
              className="mb-1.5 overflow-hidden rounded-lg border border-[#1f2b24] bg-[#131917] md:mb-2"
            >
              <button
                type="button"
                onClick={() => toggleSection(sec.id)}
                className="flex w-full items-center justify-between px-2.5 py-1.5 text-left text-xs font-semibold text-[#e3ebe5] transition hover:bg-white/[0.03] md:py-2 cursor-pointer"
              >
                <span className="flex items-center gap-2">
                  <span>{sec.title}</span>
                  {isAnimSec && animationControls && (
                    animationControls.baking ? (
                      <span className="font-mono text-[10px] font-medium tabular-nums text-[#d8b765]">
                        Baking{' '}
                        {animationControls.bakeProgress
                          ? `${animationControls.bakeProgress.frame}/${animationControls.bakeProgress.totalFrames}`
                          : '…'}
                      </span>
                    ) : animationControls.playing ? (
                      <span className="font-mono text-[10px] font-medium text-[#82d474]">
                        Playing
                      </span>
                    ) : animationControls.bakedReady && animationControls.bakeStale ? (
                      <span className="font-mono text-[10px] font-medium text-[#d8b765]">
                        Needs Re-bake
                      </span>
                    ) : animationControls.bakedReady ? (
                      <span className="font-mono text-[10px] font-medium tabular-nums text-[#8a9b90]">
                        Baked ·{' '}
                        {formatResolutionLabel(
                          animationControls.bakedResolution as TextureResolution
                        )}
                      </span>
                    ) : animationControls.active ? (
                      <span className="font-mono text-[10px] font-medium text-[#8a9b90]">
                        Posed
                      </span>
                    ) : null
                  )}
                </span>
                <ChevronRight
                  className={[
                    'h-3.5 w-3.5 text-[#8a9b90] transition-transform duration-150',
                    isOpen ? 'rotate-90' : '',
                  ].join(' ')}
                />
              </button>

              {isOpen && (
                <div className="border-t border-[#1f2b24] px-2.5 pt-1 pb-2.5 md:pb-3">
                  {/* Inline Baked Animation Playback & Loop Controls */}
                  {isAnimSec && animationControls && (
                    <div className="mt-2 mb-3 border-b border-[#1f2b24] pb-3">
                      <div className="flex items-center justify-between gap-1.5">
                        {animationControls.baking ? (
                          <button
                            type="button"
                            onClick={animationControls.onCancelBake}
                            className="inline-flex flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-[6px] border border-[#e05d5d]/55 bg-[#e05d5d]/16 px-2.5 py-1.5 text-[11.5px] font-semibold text-[#f08787] transition hover:bg-[#e05d5d]/24 whitespace-nowrap"
                          >
                            <Square className="h-3 w-3 fill-current" />
                            <span>Cancel Bake</span>
                          </button>
                        ) : (
                          <button
                            type="button"
                            onClick={animationControls.onTogglePlay}
                            className={[
                              'inline-flex flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-[6px] border px-2.5 py-1.5 text-[11.5px] font-semibold transition whitespace-nowrap',
                              animationControls.playing
                                ? 'border-[#66b858]/55 bg-[#66b858]/20 text-[#92e084] hover:bg-[#66b858]/28'
                                : 'border-[#82d474] bg-[#66b858] text-[#081207] hover:bg-[#82d474]',
                            ].join(' ')}
                          >
                            {animationControls.playing ? (
                              <>
                                <Pause className="h-3 w-3 fill-current" />
                                <span>Pause Loop</span>
                              </>
                            ) : animationControls.bakedReady && !animationControls.bakeStale ? (
                              <>
                                <Play className="h-3 w-3 fill-current" />
                                <span>Play Loop</span>
                              </>
                            ) : (
                              <>
                                <Play className="h-3 w-3 fill-current" />
                                <span>
                                  {animationControls.bakeStale ? 'Re-bake & Play' : 'Bake & Play'}
                                </span>
                              </>
                            )}
                          </button>
                        )}

                        {!animationControls.baking &&
                          animationControls.bakedReady &&
                          animationControls.bakeStale && (
                            <button
                              type="button"
                              onClick={animationControls.onBakeLoop}
                              className="inline-flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-[6px] border border-[#d8b765]/45 bg-[#d8b765]/12 text-[#e6c97a] transition hover:bg-[#d8b765]/22"
                              title="Re-bake loop with updated settings"
                              aria-label="Re-bake loop"
                            >
                              <RefreshCw className="h-3 w-3" />
                            </button>
                          )}

                        <button
                          type="button"
                          disabled={animationControls.baking}
                          onClick={() => animationControls.onStepFrame(-1)}
                          className="inline-flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-[6px] border border-[#1f2b24] bg-[#0d1110] text-[#98a89d] transition hover:border-[#2d3e34] hover:text-[#e3ebe5] disabled:cursor-not-allowed disabled:opacity-40"
                          title="Previous frame"
                          aria-label="Previous frame"
                        >
                          <ChevronLeft className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          disabled={animationControls.baking}
                          onClick={() => animationControls.onStepFrame(1)}
                          className="inline-flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-[6px] border border-[#1f2b24] bg-[#0d1110] text-[#98a89d] transition hover:border-[#2d3e34] hover:text-[#e3ebe5] disabled:cursor-not-allowed disabled:opacity-40"
                          title="Next frame"
                          aria-label="Next frame"
                        >
                          <ChevronRight className="h-3.5 w-3.5" />
                        </button>

                        {!animationControls.baking &&
                          (animationControls.active || animationControls.bakedReady) && (
                            <button
                              type="button"
                              onClick={animationControls.onResetPose}
                              className="inline-flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-[6px] border border-[#1f2b24] bg-[#0d1110] text-[#8a9b90] transition hover:border-[#2d3e34] hover:text-[#e3ebe5]"
                              title="Exit animation & return to full-res static pose"
                              aria-label="Reset animation pose"
                            >
                              <RotateCcw className="h-3 w-3" />
                            </button>
                          )}
                      </div>

                      {/* Baking Progress Bar */}
                      {animationControls.baking && (
                        <div className="mt-2.5">
                          <div className="mb-1 flex items-center justify-between text-[10.5px]">
                            <span className="text-[#c5d4c9]">
                              Baking frame{' '}
                              {animationControls.bakeProgress?.frame ?? 1} /{' '}
                              {animationControls.bakeProgress?.totalFrames ??
                                animationControls.frameCount}
                            </span>
                            <span className="font-mono tabular-nums text-[#82d474]">
                              {animationControls.bakeProgress?.pct ?? 0}%
                            </span>
                          </div>
                          <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#090d0b]">
                            <div
                              className="h-full rounded-full bg-gradient-to-r from-[#4b8f40] to-[#82d474] transition-[width] duration-100"
                              style={{ width: `${animationControls.bakeProgress?.pct ?? 2}%` }}
                            />
                          </div>
                        </div>
                      )}

                      {/* Loop Phase / Frame Scrubber */}
                      <div className="mt-2.5">
                        <div className="mb-1 flex items-center justify-between text-[11px]">
                          <span className="text-[#8a9b90]">Loop Frame</span>
                          <span className="font-mono tabular-nums text-[#82d474]">
                            {animationControls.active || animationControls.bakedReady
                              ? `${formatFrameIndex(curFrameIdx, animationControls.frameCount)} / ${animationControls.frameCount}`
                              : 'Static Pose'}
                          </span>
                        </div>
                        <StudioSlider
                          disabled={animationControls.baking}
                          min={0}
                          max={Math.max(1, animationControls.frameCount - 1)}
                          step={1}
                          fineStep={1}
                          value={curFrameIdx}
                          ariaLabel="Animation loop frame"
                          ariaValueText={
                            animationControls.active || animationControls.bakedReady
                              ? `${formatFrameIndex(curFrameIdx, animationControls.frameCount)} of ${animationControls.frameCount}`
                              : 'Static Pose'
                          }
                          onChange={(f) => {
                            animationControls.onScrubPhase(
                              Math.round(f) / Math.max(1, animationControls.frameCount)
                            );
                          }}
                        />
                      </div>

                      {/* Loop Frames & Locked Playback FPS */}
                      <div className="mt-2.5 flex flex-col gap-1.5">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-[11px] text-[#8a9b90]">Loop Frames</span>
                          <div className="inline-flex items-center gap-0.5 rounded-[6px] border border-[#1f2b24] bg-[#0d1110] p-0.5">
                            {SIDEBAR_FRAME_OPTIONS.map((cnt) => {
                              const active = animationControls.frameCount === cnt;
                              return (
                                <button
                                  key={cnt}
                                  type="button"
                                  disabled={animationControls.baking}
                                  onClick={() => animationControls.onChangeFrameCount(cnt)}
                                  className={[
                                    'cursor-pointer rounded-[4px] px-1.5 py-0.5 font-mono text-[10.5px] tabular-nums transition whitespace-nowrap disabled:cursor-not-allowed disabled:opacity-40',
                                    active
                                      ? 'bg-[#66b858]/20 text-[#92e084]'
                                      : 'text-[#8a9b90] hover:text-[#e3ebe5]',
                                  ].join(' ')}
                                >
                                  {cnt}
                                </button>
                              );
                            })}
                          </div>
                        </div>

                        <div className="flex items-center justify-between gap-2">
                          <span className="text-[11px] text-[#8a9b90]">Playback FPS</span>
                          <div className="inline-flex items-center gap-0.5 rounded-[6px] border border-[#1f2b24] bg-[#0d1110] p-0.5">
                            {ANIM_PLAYBACK_FPS_OPTIONS.map((fpsOpt) => {
                              const active = animationControls.playbackFps === fpsOpt;
                              return (
                                <button
                                  key={fpsOpt}
                                  type="button"
                                  onClick={() => animationControls.onChangePlaybackFps(fpsOpt)}
                                  className={[
                                    'cursor-pointer rounded-[4px] px-1.5 py-0.5 font-mono text-[10.5px] tabular-nums transition whitespace-nowrap',
                                    active
                                      ? 'bg-[#66b858]/20 text-[#92e084]'
                                      : 'text-[#8a9b90] hover:text-[#e3ebe5]',
                                  ].join(' ')}
                                >
                                  {fpsOpt}
                                </button>
                              );
                            })}
                          </div>
                        </div>

                        <div className="pt-0.5 text-[10px] leading-snug text-[#6f8276]">
                          Bakes at active resolution (
                          <span className="font-mono tabular-nums text-[#8a9b90]">
                            {formatResolutionLabel(animationControls.workspaceResolution)}
                          </span>
                          )
                        </div>
                      </div>
                    </div>
                  )}

                  {visibleSliders.map((s) => {
                    const val = params[s.key];
                    const isModified = Math.abs(val - activeDefaults[s.key]) > 0.0001;
                    const isTimeOfDay = s.key === 'timeOfDay';
                    const isLocked = lockedParams.has(s.key);
                    return (
                      <div key={s.key} className="mt-2.5">
                        <div className="mb-1 flex items-center justify-between gap-2">
                          <div className="flex min-w-0 items-center gap-1.5">
                            <button
                              type="button"
                              onClick={() => onToggleLockParam(s.key)}
                              aria-pressed={isLocked}
                              aria-label={
                                isLocked
                                  ? `Unlock ${s.label} for Randomize and Time of Day`
                                  : `Lock ${s.label} from Randomize and Time of Day`
                              }
                              title={
                                isLocked
                                  ? 'Locked — protected from Randomize & Time of Day (click to unlock)'
                                  : 'Unlocked — affected by Randomize & Time of Day (click to lock)'
                              }
                              className={[
                                'inline-flex h-[18px] w-[22px] shrink-0 cursor-pointer items-center justify-center rounded-[4px] border transition',
                                isLocked
                                  ? 'border-[#d8b765]/55 bg-[#d8b765]/18 text-[#e6c97a] hover:bg-[#d8b765]/28'
                                  : 'border-transparent text-[#586a5f] hover:border-[#26352c] hover:bg-[#19221e] hover:text-[#b7cabd]',
                              ].join(' ')}
                            >
                              {isLocked ? (
                                <Lock className="h-2.5 w-2.5" />
                              ) : (
                                <LockOpen className="h-2.5 w-2.5" />
                              )}
                            </button>
                            <span
                              onDoubleClick={() => onResetParam(s.key)}
                              className={[
                                'cursor-pointer select-none truncate text-[11.5px] transition hover:text-[#e3ebe5]',
                                isLocked ? 'text-[#e6c97a]' : 'text-[#98a89d]',
                              ].join(' ')}
                            >
                              {s.label}
                            </span>
                            {isTimeOfDay && (
                              <span className="shrink-0 rounded bg-[#1a241f] px-1.5 py-0.25 text-[10px] font-medium text-[#8a9b90]">
                                {getTimeOfDayPhase(val)}
                              </span>
                            )}
                          </div>
                          <div className="flex items-center gap-1">
                            {isModified && (
                              <button
                                type="button"
                                onClick={() => onResetParam(s.key)}
                                className="rounded p-0.5 text-[#5d6e63] hover:bg-[#19221e] hover:text-[#82d474] cursor-pointer"
                                aria-label={`Reset ${s.label}`}
                              >
                                <RotateCcw className="h-2.5 w-2.5" />
                              </button>
                            )}
                            <span className="min-w-[42px] text-right font-mono text-[11px] tabular-nums text-[#82d474]">
                              {s.fmt(val)}
                            </span>
                          </div>
                        </div>

                        {s.options ? (
                          <div
                            className="flex flex-wrap gap-1 pt-0.5"
                            role="group"
                            aria-label={s.label}
                          >
                            {s.options.map((optLabel, idx) => {
                              const active = Math.round(val) === idx;
                              return (
                                <button
                                  key={optLabel}
                                  type="button"
                                  onClick={() => onChangeParam(s.key, idx)}
                                  className={[
                                    'rounded-[5px] border px-2 py-1 text-[11px] font-medium transition whitespace-nowrap cursor-pointer',
                                    active
                                      ? 'border-[#66b858]/50 bg-[#66b858]/16 text-[#82d474]'
                                      : 'border-[#1f2b24] bg-[#0d1110] text-[#8a9b90] hover:border-[#2d3e34] hover:text-[#e3ebe5]',
                                  ].join(' ')}
                                >
                                  {optLabel}
                                </button>
                              );
                            })}
                          </div>
                        ) : (
                          <StudioSlider
                            variant={isTimeOfDay ? 'tod' : 'default'}
                            min={s.min}
                            max={s.max}
                            step={s.step}
                            fineStep={s.fineStep ?? s.step}
                            value={val}
                            ariaLabel={s.label}
                            ariaValueText={s.fmt(val)}
                            onChange={sliderChangeHandlers[s.key]}
                          />
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </aside>
  );
}

export const StudioSidebar = React.memo(StudioSidebarInner) as <TKey extends string = ParamKey>(
  props: StudioSidebarProps<TKey>
) => React.ReactElement | null;
