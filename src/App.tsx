import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Dices,
  Download,
  Grid2X2,
  Maximize2,
  Play,
  RotateCcw,
  Scan,
  SlidersHorizontal,
  Square,
} from 'lucide-react';
import { OfflineIndicator } from './components/OfflineIndicator';
import { PWAInstallButton } from './components/PWAInstallButton';
import { StudioSidebar } from './components/StudioSidebar';
import {
  render2x2Preview,
  startGrassRender,
  type RenderHandle,
  type RenderProgress,
} from './engine/grassRenderer';
import {
  DEFAULT_PARAMS,
  PRESETS,
  RESOLUTIONS,
  type GrassParams,
  type ParamKey,
  type StylePreset,
  type TextureResolution,
} from './engine/schema';

const STORAGE_KEY = 'meadow-studio-state-v1';

interface SavedWorkspace {
  params: GrassParams;
  activePreset: string | null;
  resolution: TextureResolution;
  tile: boolean;
  seed: number;
}

function loadSavedWorkspace(): SavedWorkspace | null {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<SavedWorkspace>;
    if (!parsed.params || typeof parsed.seed !== 'number') return null;
    const mergedParams = { ...DEFAULT_PARAMS, ...parsed.params };
    const validRes = [1024, 2048, 3072, 4096].includes(Number(parsed.resolution))
      ? (parsed.resolution as TextureResolution)
      : 1024;
    return {
      params: mergedParams,
      activePreset: parsed.activePreset ?? null,
      resolution: validRes,
      tile: Boolean(parsed.tile),
      seed: parsed.seed > 0 ? parsed.seed : 719341,
    };
  } catch {
    return null;
  }
}

export default function App() {
  const initialSaved = useRef<SavedWorkspace | null>(loadSavedWorkspace());

  const [params, setParams] = useState<GrassParams>(
    () => initialSaved.current?.params ?? { ...DEFAULT_PARAMS }
  );
  const [activePreset, setActivePreset] = useState<string | null>(() =>
    initialSaved.current ? initialSaved.current.activePreset : 'plush'
  );
  const [resolution, setResolution] = useState<TextureResolution>(
    () => initialSaved.current?.resolution ?? 1024
  );
  const [tile, setTile] = useState<boolean>(() => initialSaved.current?.tile ?? false);
  const [preview2x2, setPreview2x2] = useState(false);
  const [showSeams, setShowSeams] = useState(true);
  const [seed, setSeed] = useState<number>(() => initialSaved.current?.seed ?? 719341);
  const [seedInput, setSeedInput] = useState<string>(() =>
    String(initialSaved.current?.seed ?? 719341)
  );
  const [autoRender, setAutoRender] = useState<boolean>(
    () => (initialSaved.current?.resolution ?? 1024) < 3072
  );
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(() =>
    typeof window !== 'undefined' ? window.innerWidth >= 1024 : true
  );
  const [zoomMode, setZoomMode] = useState<'fit' | '100'>('fit');
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);

  const [isRendering, setIsRendering] = useState(false);
  const [totalBlades, setTotalBlades] = useState(220000);
  const [renderTime, setRenderTime] = useState('0.00s');
  const [progress, setProgress] = useState<RenderProgress>({
    label: 'Rendering…',
    pct: 0,
    renderedBlades: 0,
    totalBlades: 220000,
  });
  const [progressVisible, setProgressVisible] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const previewCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const renderHandleRef = useRef<RenderHandle | null>(null);
  const debounceTimerRef = useRef<number | null>(null);
  const hideProgressTimerRef = useRef<number | null>(null);
  const dragRef = useRef<{
    active: boolean;
    startX: number;
    startY: number;
    panStartX: number;
    panStartY: number;
  }>({ active: false, startX: 0, startY: 0, panStartX: 0, panStartY: 0 });

  // Latest state refs for callbacks
  const preview2x2Ref = useRef(preview2x2);
  const showSeamsRef = useRef(showSeams);
  const resolutionRef = useRef(resolution);
  preview2x2Ref.current = preview2x2;
  showSeamsRef.current = showSeams;
  resolutionRef.current = resolution;

  // Persist workspace settings in localStorage
  useEffect(() => {
    try {
      const payload: SavedWorkspace = { params, activePreset, resolution, tile, seed };
      localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch {
      // Ignore storage quota errors
    }
  }, [params, activePreset, resolution, tile, seed]);

  const refresh2x2 = useCallback((res: TextureResolution, seams: boolean) => {
    if (!canvasRef.current || !previewCanvasRef.current) return;
    render2x2Preview(canvasRef.current, previewCanvasRef.current, res, seams);
  }, []);

  const runRender = useCallback(
    (opts: {
      params: GrassParams;
      resolution: TextureResolution;
      seed: number;
      tile: boolean;
    }) => {
      if (!canvasRef.current) return;
      renderHandleRef.current?.cancel();
      if (hideProgressTimerRef.current !== null) {
        window.clearTimeout(hideProgressTimerRef.current);
        hideProgressTimerRef.current = null;
      }

      setIsRendering(true);
      setProgressVisible(true);

      renderHandleRef.current = startGrassRender({
        canvas: canvasRef.current,
        params: opts.params,
        resolution: opts.resolution,
        seed: opts.seed,
        tile: opts.tile,
        onStart: (blades) => setTotalBlades(blades),
        onProgress: (prog) => setProgress(prog),
        onComplete: (elapsed, blades) => {
          setIsRendering(false);
          setTotalBlades(blades);
          setRenderTime(`${elapsed.toFixed(2)}s`);
          if (preview2x2Ref.current) {
            refresh2x2(opts.resolution, showSeamsRef.current);
          }
          hideProgressTimerRef.current = window.setTimeout(() => {
            setProgressVisible(false);
          }, 800);
        },
      });
    },
    [refresh2x2]
  );

  // Initial render on mount
  useEffect(() => {
    runRender({ params, resolution, seed, tile });
    return () => {
      renderHandleRef.current?.cancel();
      if (debounceTimerRef.current !== null) window.clearTimeout(debounceTimerRef.current);
      if (hideProgressTimerRef.current !== null) window.clearTimeout(hideProgressTimerRef.current);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Update 2x2 preview whenever preview mode or seams toggle changes
  useEffect(() => {
    if (preview2x2) {
      refresh2x2(resolution, showSeams);
    }
  }, [preview2x2, showSeams, resolution, refresh2x2]);

  const scheduleAutoRender = useCallback(
    (nextParams: GrassParams, nextRes = resolution, nextSeed = seed, nextTile = tile) => {
      if (!autoRender) return;
      if (debounceTimerRef.current !== null) {
        window.clearTimeout(debounceTimerRef.current);
      }
      debounceTimerRef.current = window.setTimeout(() => {
        runRender({
          params: nextParams,
          resolution: nextRes,
          seed: nextSeed,
          tile: nextTile,
        });
      }, 220);
    },
    [autoRender, resolution, seed, tile, runRender]
  );

  const handleChangeParam = useCallback(
    (key: ParamKey, value: number) => {
      setActivePreset(null);
      setParams((prev) => {
        const next = { ...prev, [key]: value };
        scheduleAutoRender(next);
        return next;
      });
    },
    [scheduleAutoRender]
  );

  const handleResetParam = useCallback(
    (key: ParamKey) => {
      setActivePreset(null);
      setParams((prev) => {
        const next = { ...prev, [key]: DEFAULT_PARAMS[key] };
        scheduleAutoRender(next);
        return next;
      });
    },
    [scheduleAutoRender]
  );

  const handleSelectPreset = useCallback(
    (preset: StylePreset) => {
      const nextParams = { ...DEFAULT_PARAMS, ...preset.overrides };
      setParams(nextParams);
      setActivePreset(preset.id);
      runRender({ params: nextParams, resolution, seed, tile });
    },
    [resolution, seed, tile, runRender]
  );

  const handleSelectResolution = useCallback(
    (nextRes: TextureResolution) => {
      if (nextRes === resolution) return;
      setResolution(nextRes);
      if (nextRes >= 3072 && autoRender) {
        setAutoRender(false);
      }
      runRender({ params, resolution: nextRes, seed, tile });
    },
    [resolution, autoRender, params, seed, tile, runRender]
  );

  const handleToggleTile = useCallback(() => {
    const nextTile = !tile;
    setTile(nextTile);
    runRender({ params, resolution, seed, tile: nextTile });
  }, [tile, params, resolution, seed, runRender]);

  const handleCommitSeed = useCallback(
    (rawVal: string) => {
      const parsed = parseInt(rawVal, 10);
      const valid = Number.isFinite(parsed) && parsed > 0 ? parsed : 719341;
      setSeed(valid);
      setSeedInput(String(valid));
      runRender({ params, resolution, seed: valid, tile });
    },
    [params, resolution, tile, runRender]
  );

  const handleNewSeed = useCallback(() => {
    const nextSeed = Math.floor(Math.random() * 900000) + 100000;
    setSeed(nextSeed);
    setSeedInput(String(nextSeed));
    runRender({ params, resolution, seed: nextSeed, tile });
  }, [params, resolution, tile, runRender]);

  const handleStop = useCallback(() => {
    renderHandleRef.current?.cancel();
    setIsRendering(false);
    setProgress((prev) => ({ ...prev, label: 'Stopped' }));
  }, []);

  const handleDownload = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const tileTag = tile ? '_tile' : '';
    const filename = `grass_${resolution}${tileTag}_seed${seed}.png`;

    if (canvas.toBlob) {
      canvas.toBlob((blob) => {
        if (!blob) return;
        const url = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.download = filename;
        link.href = url;
        document.body.appendChild(link);
        link.click();
        link.remove();
        window.setTimeout(() => URL.revokeObjectURL(url), 5000);
      }, 'image/png');
    } else {
      const link = document.createElement('a');
      link.download = filename;
      link.href = canvas.toDataURL('image/png');
      link.click();
    }
  }, [resolution, seed, tile]);

  const handleSetZoom = useCallback((mode: 'fit' | '100') => {
    setZoomMode(mode);
    if (mode === 'fit') {
      setPan({ x: 0, y: 0 });
    }
  }, []);

  // Pointer drag-to-pan in 1:1 pixel mode (mouse, Apple Pencil, touch)
  const handlePointerDown = (e: React.PointerEvent<HTMLElement>) => {
    if (zoomMode !== '100') return;
    if ((e.target as HTMLElement).closest('button, label, input')) return;
    dragRef.current = {
      active: true,
      startX: e.clientX,
      startY: e.clientY,
      panStartX: pan.x,
      panStartY: pan.y,
    };
    setIsPanning(true);
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLElement>) => {
    if (!dragRef.current.active) return;
    setPan({
      x: dragRef.current.panStartX + (e.clientX - dragRef.current.startX),
      y: dragRef.current.panStartY + (e.clientY - dragRef.current.startY),
    });
  };

  const handlePointerUp = () => {
    dragRef.current.active = false;
    setIsPanning(false);
  };

  const btnBase =
    'inline-flex items-center justify-center gap-1.5 rounded-[7px] border border-[#1f2b24] bg-[#131917] px-2.5 py-1.5 text-xs font-medium text-[#e3ebe5] transition hover:border-[#2d3e34] hover:bg-[#19221e] active:translate-y-px whitespace-nowrap shrink-0 cursor-pointer';
  const btnActive =
    '!border-[#66b858]/45 !bg-[#66b858]/15 !text-[#82d474]';

  return (
    <div
      className="flex h-[100dvh] w-full flex-col overflow-hidden bg-[#090c0b] text-[#e3ebe5]"
      style={{
        paddingTop: 'env(safe-area-inset-top)',
      }}
    >
      {/* TOP ACTION BAR */}
      <header className="z-20 shrink-0 border-b border-[#1f2b24] bg-[#0d1110]">
        {/* Primary Bar */}
        <div className="flex items-center justify-between gap-2 px-3 py-2">
          {/* Brand + Mobile Controls Button + Desktop Status Readout */}
          <div className="flex min-w-0 items-center gap-2.5">
            <button
              type="button"
              onClick={() => setSidebarOpen((v) => !v)}
              className={`${btnBase} lg:hidden`}
              aria-label="Toggle Controls Panel"
            >
              <SlidersHorizontal className="h-3.5 w-3.5 text-[#82d474]" />
              <span className="hidden sm:inline">Controls</span>
            </button>

            <div className="flex items-center gap-2 whitespace-nowrap text-sm font-semibold tracking-[0.01em]">
              <span className="h-2 w-2 shrink-0 rounded-full bg-[#66b858] shadow-[0_0_10px_rgba(102,184,88,0.7)]" />
              <span>Meadow Studio</span>
            </div>

            <div className="hidden items-center gap-2 rounded-full border border-[#1f2b24] bg-[#131917] px-2.5 py-1 font-mono text-[11px] tabular-nums text-[#8a9b90] xl:inline-flex">
              <span>
                {resolution}×{resolution}
              </span>
              <span>•</span>
              <span>{totalBlades.toLocaleString()} blades</span>
              <span>•</span>
              <span>{renderTime}</span>
              {tile && <span className="font-semibold text-[#82d474]">• SEAMLESS</span>}
            </div>
          </div>

          {/* Primary Actions (Always Visible on Phone, Tablet, Desktop) */}
          <div className="flex items-center gap-1.5">
            {/* Desktop inline toolbar */}
            <div className="hidden items-center gap-1.5 lg:flex">
              <div
                className="inline-flex gap-0.5 rounded-[7px] border border-[#1f2b24] bg-[#131917] p-0.5"
                role="group"
                aria-label="Texture Resolution"
              >
                {RESOLUTIONS.map((r) => (
                  <button
                    key={r.value}
                    type="button"
                    onClick={() => handleSelectResolution(r.value)}
                    className={[
                      'rounded-[5px] px-2 py-1 text-xs font-medium transition cursor-pointer',
                      resolution === r.value
                        ? 'bg-[#66b858]/15 text-[#82d474]'
                        : 'text-[#8a9b90] hover:bg-white/[0.04] hover:text-[#e3ebe5]',
                    ].join(' ')}
                  >
                    {r.label}
                  </button>
                ))}
              </div>

              <div className="mx-0.5 h-5 w-px bg-[#1f2b24]" />

              <button
                type="button"
                onClick={handleToggleTile}
                className={`${btnBase} ${tile ? btnActive : ''}`}
                title="Toggle exact toroidal seamless tiling"
              >
                {tile ? 'Tile: ON' : 'Tile: OFF'}
              </button>

              <button
                type="button"
                onClick={() => setPreview2x2((v) => !v)}
                className={`${btnBase} ${preview2x2 ? btnActive : ''}`}
                title="Preview 2×2 tiled repeat"
              >
                <Grid2X2 className="h-3.5 w-3.5" />
                <span>2×2</span>
              </button>

              {preview2x2 && (
                <label className="inline-flex cursor-pointer select-none items-center gap-1.5 px-1 text-[11.5px] text-[#8a9b90]">
                  <input
                    type="checkbox"
                    checked={showSeams}
                    onChange={(e) => setShowSeams(e.target.checked)}
                    className="h-3.5 w-3.5 cursor-pointer accent-[#66b858]"
                  />
                  <span>Seams</span>
                </label>
              )}

              <div className="mx-0.5 h-5 w-px bg-[#1f2b24]" />

              <div
                className="inline-flex items-center gap-1.5 rounded-[7px] border border-[#1f2b24] bg-[#131917] py-1 pr-2 pl-2.5 text-[11px] text-[#8a9b90]"
                title="Deterministic PRNG Seed"
              >
                <span>Seed</span>
                <input
                  type="number"
                  value={seedInput}
                  min={1}
                  max={9999999}
                  onChange={(e) => setSeedInput(e.target.value)}
                  onBlur={() => handleCommitSeed(seedInput)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') handleCommitSeed(seedInput);
                  }}
                  className="w-16 bg-transparent text-right font-mono text-xs text-[#e3ebe5] outline-none"
                />
              </div>

              <button
                type="button"
                onClick={handleNewSeed}
                className={btnBase}
                title="Generate random seed"
              >
                <Dices className="h-3.5 w-3.5" />
                <span>New Seed</span>
              </button>

              <div className="mx-0.5 h-5 w-px bg-[#1f2b24]" />
            </div>

            {/* Render / Stop */}
            {!isRendering ? (
              <button
                type="button"
                onClick={() => runRender({ params, resolution, seed, tile })}
                className="inline-flex items-center gap-1.5 rounded-[7px] border border-[#82d474] bg-[#66b858] px-3 py-1.5 text-xs font-semibold text-[#081207] transition hover:bg-[#82d474] active:translate-y-px whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Play className="h-3 w-3 fill-current" />
                <span>Render</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={handleStop}
                className="inline-flex items-center gap-1.5 rounded-[7px] border border-[#d95c5c]/50 bg-[#d95c5c]/20 px-3 py-1.5 text-xs font-semibold text-[#f08a8a] transition hover:bg-[#d95c5c]/30 whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Square className="h-3 w-3 fill-current" />
                <span>Stop</span>
              </button>
            )}

            <button
              type="button"
              onClick={() => handleSelectPreset(PRESETS[0])}
              className={`${btnBase} hidden sm:inline-flex`}
              title="Reset all sliders to Plush Meadow defaults"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              <span className="hidden xl:inline">Reset</span>
            </button>

            <button
              type="button"
              onClick={handleDownload}
              className={btnBase}
              title="Export full-resolution PNG texture"
            >
              <Download className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">PNG</span>
            </button>

            <PWAInstallButton />
          </div>
        </div>

        {/* Tablet & Mobile Quick Strip (horizontally scrollable, zero wrap clutter) */}
        <div className="no-scrollbar flex items-center gap-1.5 overflow-x-auto border-t border-[#1f2b24] px-3 py-1.5 lg:hidden">
          <div
            className="inline-flex shrink-0 gap-0.5 rounded-[7px] border border-[#1f2b24] bg-[#131917] p-0.5"
            role="group"
            aria-label="Texture Resolution"
          >
            {RESOLUTIONS.map((r) => (
              <button
                key={r.value}
                type="button"
                onClick={() => handleSelectResolution(r.value)}
                className={[
                  'rounded-[5px] px-2.5 py-1 text-xs font-medium transition cursor-pointer',
                  resolution === r.value
                    ? 'bg-[#66b858]/15 text-[#82d474]'
                    : 'text-[#8a9b90]',
                ].join(' ')}
              >
                {r.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={handleToggleTile}
            className={`${btnBase} ${tile ? btnActive : ''}`}
          >
            {tile ? 'Tile: ON' : 'Tile: OFF'}
          </button>

          <button
            type="button"
            onClick={() => setPreview2x2((v) => !v)}
            className={`${btnBase} ${preview2x2 ? btnActive : ''}`}
          >
            <Grid2X2 className="h-3.5 w-3.5" />
            <span>2×2</span>
          </button>

          {preview2x2 && (
            <label className="inline-flex shrink-0 cursor-pointer select-none items-center gap-1.5 rounded-[7px] border border-[#1f2b24] bg-[#131917] px-2.5 py-1.5 text-xs text-[#8a9b90]">
              <input
                type="checkbox"
                checked={showSeams}
                onChange={(e) => setShowSeams(e.target.checked)}
                className="h-3.5 w-3.5 accent-[#66b858]"
              />
              <span>Seams</span>
            </label>
          )}

          <div className="inline-flex shrink-0 items-center gap-1.5 rounded-[7px] border border-[#1f2b24] bg-[#131917] py-1 pr-2 pl-2.5 text-[11px] text-[#8a9b90]">
            <span>Seed</span>
            <input
              type="number"
              value={seedInput}
              min={1}
              max={9999999}
              onChange={(e) => setSeedInput(e.target.value)}
              onBlur={() => handleCommitSeed(seedInput)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') handleCommitSeed(seedInput);
              }}
              className="w-16 bg-transparent text-right font-mono text-xs text-[#e3ebe5] outline-none"
            />
          </div>

          <button
            type="button"
            onClick={handleNewSeed}
            className={btnBase}
            aria-label="New Seed"
          >
            <Dices className="h-3.5 w-3.5" />
            <span>Seed</span>
          </button>

          <button
            type="button"
            onClick={() => handleSelectPreset(PRESETS[0])}
            className={`${btnBase} sm:hidden`}
            aria-label="Reset Defaults"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
        </div>
      </header>

      {/* WORKSPACE SPLIT */}
      <div className="relative flex min-h-0 flex-1 overflow-hidden">
        <StudioSidebar
          open={sidebarOpen}
          onClose={() => setSidebarOpen(false)}
          params={params}
          activePreset={activePreset}
          autoRender={autoRender}
          resolution={resolution}
          onToggleAutoRender={setAutoRender}
          onSelectPreset={handleSelectPreset}
          onChangeParam={handleChangeParam}
          onResetParam={handleResetParam}
          onResetAll={() => handleSelectPreset(PRESETS[0])}
        />

        {/* CENTER CANVAS VIEWPORT */}
        <main
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          className={[
            'relative flex min-w-0 flex-1 items-center justify-center overflow-hidden select-none',
            zoomMode === '100'
              ? isPanning
                ? 'cursor-grabbing touch-none'
                : 'cursor-grab touch-none'
              : '',
          ].join(' ')}
          style={{
            background: 'radial-gradient(circle at center, #111814 0%, #080b0a 100%)',
            paddingBottom: 'env(safe-area-inset-bottom)',
          }}
        >
          {/* Desktop Sidebar Toggle FAB */}
          <button
            type="button"
            onClick={() => setSidebarOpen((v) => !v)}
            className={`${btnBase} absolute top-3.5 left-3.5 z-15 hidden lg:inline-flex`}
            title="Toggle Controls Sidebar"
          >
            <SlidersHorizontal className="h-3.5 w-3.5 text-[#82d474]" />
            <span>Controls</span>
          </button>

          {/* Compact Mobile Resolution/Time Badge */}
          <div className="pointer-events-none absolute top-3 left-3 z-15 inline-flex items-center gap-1.5 rounded-full border border-[#1f2b24] bg-[#0d1110]/85 px-2.5 py-1 font-mono text-[10.5px] tabular-nums text-[#8a9b90] backdrop-blur-md xl:hidden">
            <span>{resolution}px</span>
            <span>•</span>
            <span>{renderTime}</span>
            {tile && <span className="font-semibold text-[#82d474]">• TILE</span>}
          </div>

          {/* Floating Zoom Mode Controls */}
          <div className="absolute top-3 right-3 z-15 flex items-center gap-1.5">
            <div
              className="inline-flex gap-0.5 rounded-[7px] border border-[#1f2b24] bg-[#131917]/90 p-0.5 backdrop-blur-md"
              role="group"
              aria-label="Viewport Zoom"
            >
              <button
                type="button"
                onClick={() => handleSetZoom('fit')}
                className={[
                  'inline-flex items-center gap-1 rounded-[5px] px-2.5 py-1 text-xs font-medium transition cursor-pointer',
                  zoomMode === 'fit'
                    ? 'bg-[#66b858]/15 text-[#82d474]'
                    : 'text-[#8a9b90] hover:text-[#e3ebe5]',
                ].join(' ')}
              >
                <Maximize2 className="h-3 w-3" />
                <span>Fit</span>
              </button>
              <button
                type="button"
                onClick={() => handleSetZoom('100')}
                className={[
                  'inline-flex items-center gap-1 rounded-[5px] px-2.5 py-1 text-xs font-medium transition cursor-pointer',
                  zoomMode === '100'
                    ? 'bg-[#66b858]/15 text-[#82d474]'
                    : 'text-[#8a9b90] hover:text-[#e3ebe5]',
                ].join(' ')}
              >
                <Scan className="h-3 w-3" />
                <span>1:1</span>
              </button>
            </div>
          </div>

          {/* Canvas Stage */}
          <div
            className={[
              'relative flex items-center justify-center will-change-transform',
              zoomMode === 'fit' ? 'h-full w-full p-4 sm:p-6' : '',
            ].join(' ')}
            style={
              zoomMode === '100'
                ? { transform: `translate(${pan.x}px, ${pan.y}px)` }
                : undefined
            }
          >
            <canvas
              ref={canvasRef}
              width={1024}
              height={1024}
              className={[
                'rounded border border-white/10 bg-[#0a1206] shadow-[0_22px_60px_rgba(0,0,0,0.72)]',
                preview2x2 ? 'hidden' : 'block',
                zoomMode === 'fit'
                  ? 'max-h-full max-w-full aspect-square h-auto w-auto object-contain'
                  : 'max-w-none',
              ].join(' ')}
            />
            <canvas
              ref={previewCanvasRef}
              width={1024}
              height={1024}
              className={[
                'rounded border border-white/10 bg-[#0a1206] shadow-[0_22px_60px_rgba(0,0,0,0.72)]',
                preview2x2 ? 'block' : 'hidden',
                zoomMode === 'fit'
                  ? 'max-h-full max-w-full aspect-square h-auto w-auto object-contain'
                  : 'max-w-none',
              ].join(' ')}
            />
          </div>

          {/* Floating Progress Bar */}
          <div
            className={[
              'pointer-events-none absolute bottom-4 left-1/2 z-15 flex max-w-[calc(100%-24px)] -translate-x-1/2 items-center gap-2.5 whitespace-nowrap rounded-full border border-[#2d3e34] bg-[#0d1110]/90 px-3.5 py-1.5 text-[11.5px] text-[#e3ebe5] backdrop-blur-md transition duration-300',
              progressVisible
                ? 'translate-y-0 opacity-100'
                : 'translate-y-2 opacity-0',
            ].join(' ')}
          >
            <span>{progress.label}</span>
            <div className="h-1 w-24 shrink-0 overflow-hidden rounded-full bg-white/12 sm:w-28">
              <div
                className="h-full rounded-full bg-gradient-to-r from-[#4b8f40] to-[#82d474]"
                style={{ width: `${progress.pct}%` }}
              />
            </div>
            <span className="font-mono tabular-nums text-[#82d474]">
              {progress.pct}%
            </span>
            <span className="hidden font-mono tabular-nums text-[#82d474] sm:inline">
              {progress.renderedBlades.toLocaleString()}
            </span>
          </div>
        </main>
      </div>

      <OfflineIndicator />
    </div>
  );
}
