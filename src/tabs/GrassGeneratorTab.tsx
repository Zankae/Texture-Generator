import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Dices,
  Download,
  Grid2X2,
  Play,
  SlidersHorizontal,
  Square,
} from 'lucide-react';
import { StudioSidebar } from '../components/StudioSidebar';
import { ZoomableCanvasViewport } from '../components/ZoomableCanvasViewport';
import {
  DEFAULT_PARAMS,
  RESOLUTIONS,
  SLIDER_BY_KEY,
  type GrassParams,
  type LayerDirtyScope,
  type ParamKey,
  type TextureResolution,
  type TileGridSize,
} from '../engine/schema';
import {
  WebGLGrassEngine,
  type RenderHandle,
  type RenderProgress,
} from '../engine/webglGrassEngine';
import {
  captureCanvasThumbnail,
  loadUserPresets,
  saveAllUserPresetsForTab,
  sortUserPresets,
  type UserPreset,
} from '../presets/presetStore';

const STORAGE_KEY = 'texture-generator-grass-v4';
const LEGACY_STORAGE_KEY = 'texture-generator-grass-v3';

interface SavedGrassWorkspace {
  params: GrassParams;
  activePresetId: string | null;
  resolution: TextureResolution;
  tile: boolean;
  seed: number;
}

const SCOPE_PRIORITY: Record<LayerDirtyScope | 'all', number> = {
  composite: 1,
  clover: 2,
  ground: 3,
  grass: 4,
  'all-lit': 5,
  terrain: 6,
  all: 7,
};

function mergeScopes(
  a: LayerDirtyScope | 'all' | null,
  b: LayerDirtyScope | 'all'
): LayerDirtyScope | 'all' {
  if (!a) return b;
  if (a === b) return a;
  if ((a === 'ground' && b === 'grass') || (a === 'grass' && b === 'ground')) {
    return 'all-lit';
  }
  if ((a === 'ground' && b === 'clover') || (a === 'clover' && b === 'ground')) {
    return 'all-lit';
  }
  return SCOPE_PRIORITY[a] >= SCOPE_PRIORITY[b] ? a : b;
}

function loadSavedGrass(): SavedGrassWorkspace | null {
  try {
    const raw = localStorage.getItem(STORAGE_KEY) ?? localStorage.getItem(LEGACY_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<SavedGrassWorkspace>;
    if (!parsed.params || typeof parsed.seed !== 'number') return null;
    const mergedParams = { ...DEFAULT_PARAMS, ...parsed.params };
    const validRes = [1024, 2048, 3072, 4096].includes(Number(parsed.resolution))
      ? (parsed.resolution as TextureResolution)
      : 1024;
    return {
      params: mergedParams,
      activePresetId: parsed.activePresetId ?? null,
      resolution: validRes,
      tile: Boolean(parsed.tile),
      seed: parsed.seed > 0 ? parsed.seed : 719341,
    };
  } catch {
    return null;
  }
}

export interface GrassToolbarState {
  resolution: TextureResolution;
  tile: boolean;
  tileGrid: TileGridSize;
  showSeams: boolean;
  seedInput: string;
  isGenerating: boolean;
  sidebarOpen: boolean;
  onToggleSidebar: () => void;
  onSelectResolution: (res: TextureResolution) => void;
  onToggleTile: () => void;
  onCycleTileGrid: () => void;
  onToggleSeams: (v: boolean) => void;
  onChangeSeedInput: (v: string) => void;
  onCommitSeed: () => void;
  onNewSeed: () => void;
  onGenerate: () => void;
  onStop: () => void;
  onDownload: () => void;
}

interface GrassGeneratorTabProps {
  renderToolbar: (toolbar: GrassToolbarState) => React.ReactNode;
}

export const GrassGeneratorTab: React.FC<GrassGeneratorTabProps> = ({ renderToolbar }) => {
  const initialSaved = useRef<SavedGrassWorkspace | null>(loadSavedGrass());

  const [params, setParams] = useState<GrassParams>(
    () => initialSaved.current?.params ?? { ...DEFAULT_PARAMS }
  );
  const [presets, setPresets] = useState<UserPreset<GrassParams>[]>(() =>
    loadUserPresets<GrassParams>('grass')
  );
  const [activePresetId, setActivePresetId] = useState<string | null>(
    () => initialSaved.current?.activePresetId ?? null
  );
  const [resolution, setResolution] = useState<TextureResolution>(
    () => initialSaved.current?.resolution ?? 1024
  );
  const [tile, setTile] = useState<boolean>(() => initialSaved.current?.tile ?? false);
  const [tileGrid, setTileGrid] = useState<TileGridSize>(1);
  const [showSeams, setShowSeams] = useState(true);
  const [seed, setSeed] = useState<number>(() => initialSaved.current?.seed ?? 719341);
  const [seedInput, setSeedInput] = useState<string>(() =>
    String(initialSaved.current?.seed ?? 719341)
  );
  const [liveUpdate, setLiveUpdate] = useState<boolean>(true);
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(true);

  const [isGenerating, setIsGenerating] = useState(false);
  const [webglError, setWebglError] = useState<string | null>(null);
  const [progress, setProgress] = useState<RenderProgress>({
    label: '',
    pct: 0,
    renderedBlades: 0,
    totalBlades: 0,
  });
  const [progressVisible, setProgressVisible] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const engineRef = useRef<WebGLGrassEngine | null>(null);
  const renderHandleRef = useRef<RenderHandle | null>(null);
  const scrubRafRef = useRef<number | null>(null);
  const fullResTimerRef = useRef<number | null>(null);
  const hideProgressTimerRef = useRef<number | null>(null);
  const pendingScopeRef = useRef<LayerDirtyScope | 'all' | null>(null);

  // Latest state refs for zero-stale RAF/timer/context-recovery callbacks
  const latestRef = useRef({
    params,
    resolution,
    seed,
    tile,
    tileGrid,
    showSeams,
  });
  latestRef.current = { params, resolution, seed, tile, tileGrid, showSeams };

  useEffect(() => {
    try {
      const payload: SavedGrassWorkspace = {
        params,
        activePresetId,
        resolution,
        tile,
        seed,
      };
      localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch {
      // Ignore quota errors
    }
  }, [params, activePresetId, resolution, tile, seed]);

  const clearScheduledWork = useCallback(() => {
    if (scrubRafRef.current !== null) {
      cancelAnimationFrame(scrubRafRef.current);
      scrubRafRef.current = null;
    }
    if (fullResTimerRef.current !== null) {
      window.clearTimeout(fullResTimerRef.current);
      fullResTimerRef.current = null;
    }
    if (hideProgressTimerRef.current !== null) {
      window.clearTimeout(hideProgressTimerRef.current);
      hideProgressTimerRef.current = null;
    }
    pendingScopeRef.current = null;
  }, []);

  const executeRender = useCallback(
    (opts: {
      scope: LayerDirtyScope | 'all';
      params: GrassParams;
      resolution: TextureResolution;
      workResolution?: number;
      seed: number;
      tile: boolean;
      showProgressUi?: boolean;
      onDone?: () => void;
    }) => {
      const engine = engineRef.current;
      if (!engine) return;

      renderHandleRef.current?.cancel();
      if (hideProgressTimerRef.current !== null) {
        window.clearTimeout(hideProgressTimerRef.current);
        hideProgressTimerRef.current = null;
      }

      let showedProgress = false;
      const view = {
        tileGrid: latestRef.current.tileGrid,
        showSeams: latestRef.current.showSeams,
      };

      renderHandleRef.current = engine.renderDirty({
        scope: opts.scope,
        params: opts.params,
        resolution: opts.resolution,
        workResolution: opts.workResolution,
        seed: opts.seed,
        tile: opts.tile,
        view,
        onProgress: (prog) => {
          if (opts.showProgressUi !== false && prog.pct < 100) {
            showedProgress = true;
            setIsGenerating(true);
            setProgressVisible(true);
            setProgress(prog);
          } else if (showedProgress) {
            setProgress(prog);
          }
        },
        onComplete: () => {
          setIsGenerating(false);
          if (showedProgress) {
            hideProgressTimerRef.current = window.setTimeout(() => {
              setProgressVisible(false);
            }, 350);
          } else {
            setProgressVisible(false);
          }
          opts.onDone?.();
        },
      });
    },
    []
  );

  const runFullGenerate = useCallback(
    (opts: {
      params: GrassParams;
      resolution: TextureResolution;
      seed: number;
      tile: boolean;
      scope?: LayerDirtyScope | 'all';
      onDone?: () => void;
    }) => {
      clearScheduledWork();
      executeRender({
        scope: opts.scope ?? 'all',
        params: opts.params,
        resolution: opts.resolution,
        workResolution: opts.resolution,
        seed: opts.seed,
        tile: opts.tile,
        showProgressUi: true,
        onDone: opts.onDone,
      });
    },
    [clearScheduledWork, executeRender]
  );

  // Incremental GPU per-layer live update when a slider changes
  const scheduleIncrementalUpdate = useCallback(
    (
      key: ParamKey,
      nextParams: GrassParams,
      curRes: TextureResolution,
      curSeed: number,
      curTile: boolean
    ) => {
      const engine = engineRef.current;
      if (!engine) return;
      const scope = SLIDER_BY_KEY[key].scope;

      // Ultra-fast (<2ms even at full 4K!) single-layer GPU updates: run immediately at full current resolution!
      if (scope === 'composite' || scope === 'clover' || scope === 'ground') {
        const curWorkRes = engine.getCurrentWorkResolution() || curRes;
        executeRender({
          scope,
          params: nextParams,
          resolution: curRes,
          workResolution: curWorkRes,
          seed: curSeed,
          tile: curTile,
          showProgressUi: false,
        });
        return;
      }

      // Grass / Lighting / Terrain updates: coalesce rapid drag ticks into 1 RAF pass.
      // At 1K–2K, runs directly at native full resolution; at 3K–4K, runs crisp 1536px while scrubbing
      // and auto-upgrades to full 3K/4K 140ms after you pause dragging!
      pendingScopeRef.current = mergeScopes(pendingScopeRef.current, scope);

      if (scrubRafRef.current === null) {
        scrubRafRef.current = requestAnimationFrame(() => {
          scrubRafRef.current = null;
          const mergedScope = pendingScopeRef.current ?? 'grass';
          pendingScopeRef.current = null;
          const st = latestRef.current;

          const interactiveRes = st.resolution > 2048 ? 1536 : st.resolution;
          executeRender({
            scope: mergedScope,
            params: st.params,
            resolution: st.resolution,
            workResolution: interactiveRes,
            seed: st.seed,
            tile: st.tile,
            showProgressUi: false,
          });

          // If scrubbing at 3K/4K, seamlessly refine to full resolution once finger/mouse pauses
          if (interactiveRes < st.resolution) {
            if (fullResTimerRef.current !== null) {
              window.clearTimeout(fullResTimerRef.current);
            }
            fullResTimerRef.current = window.setTimeout(() => {
              fullResTimerRef.current = null;
              const latest = latestRef.current;
              executeRender({
                scope: 'all',
                params: latest.params,
                resolution: latest.resolution,
                workResolution: latest.resolution,
                seed: latest.seed,
                tile: latest.tile,
                showProgressUi: true,
              });
            }, 140);
          }
        });
      }
    },
    [executeRender]
  );

  // Initialize WebGL2 engine + handle mobile GPU context loss/restore cleanly
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const initEngine = () => {
      try {
        engineRef.current?.dispose();
        const engine = new WebGLGrassEngine(canvas);
        engineRef.current = engine;
        setWebglError(null);
        const st = latestRef.current;
        executeRender({
          scope: 'all',
          params: st.params,
          resolution: st.resolution,
          workResolution: st.resolution,
          seed: st.seed,
          tile: st.tile,
          showProgressUi: true,
        });
      } catch (err) {
        setWebglError(
          err instanceof Error ? err.message : 'WebGL2 is required to generate textures.'
        );
      }
    };

    const onContextLost = (e: Event) => {
      e.preventDefault();
      renderHandleRef.current?.cancel();
    };
    const onContextRestored = () => {
      initEngine();
    };

    canvas.addEventListener('webglcontextlost', onContextLost, false);
    canvas.addEventListener('webglcontextrestored', onContextRestored, false);
    initEngine();

    return () => {
      canvas.removeEventListener('webglcontextlost', onContextLost);
      canvas.removeEventListener('webglcontextrestored', onContextRestored);
      clearScheduledWork();
      renderHandleRef.current?.cancel();
      engineRef.current?.dispose();
      engineRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Instant <0.5ms GPU composite update when cycling 1×1 / 2×2 / 3×3 / 4×4 grid or seam lines
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || engine.getCurrentWorkResolution() === 0) return;
    const st = latestRef.current;
    engine.compositeToCanvas(st.params, st.seed, st.tile, { tileGrid, showSeams });
  }, [tileGrid, showSeams]);

  const handleChangeParam = useCallback(
    (key: ParamKey, value: number) => {
      setActivePresetId(null);
      setParams((prev) => {
        const next = { ...prev, [key]: value };
        latestRef.current.params = next;
        if (liveUpdate) {
          scheduleIncrementalUpdate(key, next, resolution, seed, tile);
        }
        return next;
      });
    },
    [liveUpdate, scheduleIncrementalUpdate, resolution, seed, tile]
  );

  const handleResetParam = useCallback(
    (key: ParamKey) => {
      setActivePresetId(null);
      setParams((prev) => {
        const next = { ...prev, [key]: DEFAULT_PARAMS[key] };
        latestRef.current.params = next;
        if (liveUpdate) {
          scheduleIncrementalUpdate(key, next, resolution, seed, tile);
        }
        return next;
      });
    },
    [liveUpdate, scheduleIncrementalUpdate, resolution, seed, tile]
  );

  const handleResetAll = useCallback(() => {
    const nextParams = { ...DEFAULT_PARAMS };
    setParams(nextParams);
    setActivePresetId(null);
    runFullGenerate({ params: nextParams, resolution, seed, tile });
  }, [resolution, seed, tile, runFullGenerate]);

  // Custom User Preset handlers
  const handleSavePreset = useCallback(
    (name: string, favorite: boolean, thumbnail: string) => {
      const id = `preset_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
      const entry: UserPreset<GrassParams> = {
        id,
        tabId: 'grass',
        name,
        favorite,
        thumbnail,
        params: { ...params },
        seed,
        tile,
        resolution,
        createdAt: Date.now(),
      };
      setPresets((prev) => {
        const next = sortUserPresets([entry, ...prev]);
        saveAllUserPresetsForTab('grass', next);
        return next;
      });
      setActivePresetId(id);
    },
    [params, seed, tile, resolution]
  );

  const handleSelectUserPreset = useCallback(
    (preset: UserPreset<GrassParams>) => {
      const mergedParams = { ...DEFAULT_PARAMS, ...preset.params };
      setParams(mergedParams);
      setSeed(preset.seed);
      setSeedInput(String(preset.seed));
      setTile(preset.tile);
      setResolution(preset.resolution);
      setActivePresetId(preset.id);
      runFullGenerate({
        params: mergedParams,
        resolution: preset.resolution,
        seed: preset.seed,
        tile: preset.tile,
      });
    },
    [runFullGenerate]
  );

  const handleToggleFavoritePreset = useCallback((id: string) => {
    setPresets((prev) => {
      const next = sortUserPresets(
        prev.map((p) => (p.id === id ? { ...p, favorite: !p.favorite } : p))
      );
      saveAllUserPresetsForTab('grass', next);
      return next;
    });
  }, []);

  const handleDeletePreset = useCallback((id: string) => {
    setPresets((prev) => {
      const next = prev.filter((p) => p.id !== id);
      saveAllUserPresetsForTab('grass', next);
      return next;
    });
    setActivePresetId((cur) => (cur === id ? null : cur));
  }, []);

  const handleRequestThumbnail = useCallback(() => {
    const engine = engineRef.current;
    if (!engine) return '';
    return engine.withSingleTileFrame(
      params,
      seed,
      tile,
      { tileGrid, showSeams },
      (canvas) => captureCanvasThumbnail(canvas, 128)
    );
  }, [params, seed, tile, tileGrid, showSeams]);

  const handleSelectResolution = useCallback(
    (nextRes: TextureResolution) => {
      if (nextRes === resolution) return;
      latestRef.current.resolution = nextRes;
      setResolution(nextRes);
      runFullGenerate({ params, resolution: nextRes, seed, tile });
    },
    [resolution, params, seed, tile, runFullGenerate]
  );

  const handleToggleTile = useCallback(() => {
    const nextTile = !tile;
    latestRef.current.tile = nextTile;
    setTile(nextTile);
    runFullGenerate({ params, resolution, seed, tile: nextTile });
  }, [tile, params, resolution, seed, runFullGenerate]);

  const handleCommitSeed = useCallback(() => {
    const parsed = parseInt(seedInput, 10);
    const valid = Number.isFinite(parsed) && parsed > 0 ? parsed : 719341;
    latestRef.current.seed = valid;
    setSeed(valid);
    setSeedInput(String(valid));
    runFullGenerate({ params, resolution, seed: valid, tile });
  }, [seedInput, params, resolution, tile, runFullGenerate]);

  const handleNewSeed = useCallback(() => {
    const nextSeed = Math.floor(Math.random() * 900000) + 100000;
    latestRef.current.seed = nextSeed;
    setSeed(nextSeed);
    setSeedInput(String(nextSeed));
    runFullGenerate({ params, resolution, seed: nextSeed, tile });
  }, [params, resolution, tile, runFullGenerate]);

  const handleStop = useCallback(() => {
    clearScheduledWork();
    renderHandleRef.current?.cancel();
    setIsGenerating(false);
    setProgressVisible(false);
  }, [clearScheduledWork]);

  const handleDownload = useCallback(() => {
    const engine = engineRef.current;
    if (!engine) return;

    const triggerBlobDownload = async () => {
      const tileTag = tile ? '_tile' : '';
      const filename = `grass_${resolution}${tileTag}_seed${seed}.png`;
      const blob = await engine.exportPNGBlob(params, seed, tile, {
        tileGrid: latestRef.current.tileGrid,
        showSeams: latestRef.current.showSeams,
      });
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.download = filename;
      link.href = url;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 5000);
    };

    // Ensure exported PNG is always full target resolution (even if user clicked PNG immediately after scrubbing 4K)
    if (engine.getCurrentWorkResolution() < Math.min(resolution, engine.getMaxResolution())) {
      runFullGenerate({
        params,
        resolution,
        seed,
        tile,
        onDone: () => {
          void triggerBlobDownload();
        },
      });
    } else {
      void triggerBlobDownload();
    }
  }, [params, resolution, seed, tile, runFullGenerate]);

  const handleCycleTileGrid = useCallback(() => {
    setTileGrid((cur) => {
      const next: TileGridSize = cur === 1 ? 2 : cur === 2 ? 3 : cur === 3 ? 4 : 1;
      latestRef.current.tileGrid = next;
      return next;
    });
  }, []);

  const toolbarState: GrassToolbarState = {
    resolution,
    tile,
    tileGrid,
    showSeams,
    seedInput,
    isGenerating,
    sidebarOpen,
    onToggleSidebar: () => setSidebarOpen((v) => !v),
    onSelectResolution: handleSelectResolution,
    onToggleTile: handleToggleTile,
    onCycleTileGrid: handleCycleTileGrid,
    onToggleSeams: setShowSeams,
    onChangeSeedInput: setSeedInput,
    onCommitSeed: handleCommitSeed,
    onNewSeed: handleNewSeed,
    onGenerate: () => runFullGenerate({ params, resolution, seed, tile }),
    onStop: handleStop,
    onDownload: handleDownload,
  };

  return (
    <>
      {renderToolbar(toolbarState)}

      {/* Simultaneous split workspace:
          Phone (<md): image on top, controls docked at bottom (flex-col-reverse)
          Tablet & Desktop (md+): controls docked on left, image on right (md:flex-row) */}
      <div className="relative flex min-h-0 flex-1 flex-col-reverse overflow-hidden md:flex-row">
        <StudioSidebar
          open={sidebarOpen}
          onClose={() => setSidebarOpen(false)}
          params={params}
          presets={presets}
          activePresetId={activePresetId}
          liveUpdate={liveUpdate}
          onToggleLiveUpdate={setLiveUpdate}
          onSelectPreset={handleSelectUserPreset}
          onToggleFavoritePreset={handleToggleFavoritePreset}
          onDeletePreset={handleDeletePreset}
          onRequestThumbnail={handleRequestThumbnail}
          onSavePreset={handleSavePreset}
          onChangeParam={handleChangeParam}
          onResetParam={handleResetParam}
          onResetAll={handleResetAll}
        />

        <ZoomableCanvasViewport
          textureResolution={resolution}
          topLeftSlot={
            <button
              type="button"
              onClick={() => setSidebarOpen((v) => !v)}
              className="absolute top-2.5 left-2.5 z-15 hidden items-center gap-1.5 rounded-[7px] border border-[#1f2b24] bg-[#131917]/90 px-2.5 py-1.5 text-xs font-medium text-[#e3ebe5] backdrop-blur-md transition hover:border-[#2d3e34] hover:bg-[#19221e] md:inline-flex cursor-pointer"
              aria-label="Toggle Controls"
            >
              <SlidersHorizontal className="h-3.5 w-3.5 text-[#82d474]" />
              <span>Controls</span>
            </button>
          }
          bottomSlot={
            <div
              className={[
                'pointer-events-none absolute bottom-2.5 left-1/2 z-15 flex -translate-x-1/2 items-center gap-2.5 whitespace-nowrap rounded-full border border-[#2d3e34] bg-[#0d1110]/90 px-3 py-1.5 text-[11px] text-[#e3ebe5] backdrop-blur-md transition duration-200',
                progressVisible ? 'translate-y-0 opacity-100' : 'translate-y-2 opacity-0',
              ].join(' ')}
            >
              <div className="h-1 w-24 shrink-0 overflow-hidden rounded-full bg-white/12">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-[#4b8f40] to-[#82d474]"
                  style={{ width: `${progress.pct}%` }}
                />
              </div>
              <span className="font-mono tabular-nums text-[#82d474]">{progress.pct}%</span>
            </div>
          }
        >
          {webglError ? (
            <div className="flex h-full w-full items-center justify-center rounded border border-[#2d3e34] bg-[#0d1110] p-6 text-center text-xs text-[#f08a8a]">
              {webglError}
            </div>
          ) : (
            <canvas
              ref={canvasRef}
              width={1024}
              height={1024}
              className="block h-full w-full rounded border border-white/10 bg-[#0a1206] shadow-[0_22px_60px_rgba(0,0,0,0.72)]"
            />
          )}
        </ZoomableCanvasViewport>
      </div>
    </>
  );
};

export function renderGrassToolbarControls(t: GrassToolbarState) {
  const btnBase =
    'inline-flex items-center justify-center gap-1.5 rounded-[7px] border border-[#1f2b24] bg-[#131917] px-2.5 py-1.5 text-xs font-medium text-[#e3ebe5] transition hover:border-[#2d3e34] hover:bg-[#19221e] active:translate-y-px whitespace-nowrap shrink-0 cursor-pointer';
  const btnActive = '!border-[#66b858]/45 !bg-[#66b858]/15 !text-[#82d474]';

  return {
    mobileLeftButton: (
      <button
        type="button"
        onClick={t.onToggleSidebar}
        className={`${btnBase} ${t.sidebarOpen ? btnActive : ''} md:hidden`}
        aria-label="Toggle Controls"
      >
        <SlidersHorizontal className="h-3.5 w-3.5" />
      </button>
    ),
    desktopMiddle: (
      <div className="hidden items-center gap-1.5 lg:flex">
        <div
          className="inline-flex gap-0.5 rounded-[7px] border border-[#1f2b24] bg-[#131917] p-0.5"
          role="group"
          aria-label="Resolution"
        >
          {RESOLUTIONS.map((r) => (
            <button
              key={r.value}
              type="button"
              onClick={() => t.onSelectResolution(r.value)}
              className={[
                'rounded-[5px] px-2 py-1 text-xs font-medium transition cursor-pointer',
                t.resolution === r.value
                  ? 'bg-[#66b858]/15 text-[#82d474]'
                  : 'text-[#8a9b90] hover:bg-white/[0.04] hover:text-[#e3ebe5]',
              ].join(' ')}
            >
              {r.label}
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={t.onToggleTile}
          className={`${btnBase} ${t.tile ? btnActive : ''}`}
          title="Seamless tiling"
        >
          Tile
        </button>

        <button
          type="button"
          onClick={t.onCycleTileGrid}
          className={`${btnBase} ${t.tileGrid > 1 ? btnActive : ''}`}
          title="Cycle tile preview grid (1×1 → 2×2 → 3×3 → 4×4)"
        >
          <Grid2X2 className="h-3.5 w-3.5" />
          <span className="font-mono tabular-nums">{t.tileGrid}×{t.tileGrid}</span>
        </button>

        {t.tileGrid > 1 && (
          <label className="inline-flex cursor-pointer select-none items-center gap-1 px-1 text-[11px] text-[#8a9b90]">
            <input
              type="checkbox"
              checked={t.showSeams}
              onChange={(e) => t.onToggleSeams(e.target.checked)}
              className="h-3.5 w-3.5 cursor-pointer accent-[#66b858]"
            />
            <span>Seams</span>
          </label>
        )}

        <div className="inline-flex items-center gap-1 rounded-[7px] border border-[#1f2b24] bg-[#131917] py-1 pr-1.5 pl-2 text-[11px] text-[#8a9b90]">
          <input
            type="number"
            value={t.seedInput}
            min={1}
            max={9999999}
            onChange={(e) => t.onChangeSeedInput(e.target.value)}
            onBlur={t.onCommitSeed}
            onKeyDown={(e) => {
              if (e.key === 'Enter') t.onCommitSeed();
            }}
            aria-label="Seed"
            className="w-15 bg-transparent text-right font-mono text-xs text-[#e3ebe5] outline-none"
          />
          <button
            type="button"
            onClick={t.onNewSeed}
            className="rounded p-0.5 text-[#8a9b90] hover:bg-[#19221e] hover:text-[#e3ebe5] cursor-pointer"
            title="New seed"
            aria-label="New seed"
          >
            <Dices className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    ),
    primaryActions: (
      <>
        {!t.isGenerating ? (
          <button
            type="button"
            onClick={t.onGenerate}
            className="inline-flex items-center gap-1.5 rounded-[7px] border border-[#82d474] bg-[#66b858] px-3 py-1.5 text-xs font-semibold text-[#081207] transition hover:bg-[#82d474] active:translate-y-px whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Play className="h-3 w-3 fill-current" />
            <span>Generate</span>
          </button>
        ) : (
          <button
            type="button"
            onClick={t.onStop}
            className="inline-flex items-center gap-1.5 rounded-[7px] border border-[#d95c5c]/50 bg-[#d95c5c]/20 px-3 py-1.5 text-xs font-semibold text-[#f08a8a] transition hover:bg-[#d95c5c]/30 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Square className="h-3 w-3 fill-current" />
            <span>Stop</span>
          </button>
        )}

        <button
          type="button"
          onClick={t.onDownload}
          className={btnBase}
          title="Download PNG"
          aria-label="Download PNG"
        >
          <Download className="h-3.5 w-3.5" />
          <span className="hidden sm:inline">PNG</span>
        </button>
      </>
    ),
    mobileSubStrip: (
      <div className="no-scrollbar flex items-center gap-1.5 overflow-x-auto border-t border-[#1f2b24] px-3 py-1.5 lg:hidden">
        <div
          className="inline-flex shrink-0 gap-0.5 rounded-[7px] border border-[#1f2b24] bg-[#131917] p-0.5"
          role="group"
          aria-label="Resolution"
        >
          {RESOLUTIONS.map((r) => (
            <button
              key={r.value}
              type="button"
              onClick={() => t.onSelectResolution(r.value)}
              className={[
                'rounded-[5px] px-2 py-1 text-xs font-medium transition cursor-pointer',
                t.resolution === r.value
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
          onClick={t.onToggleTile}
          className={`${btnBase} ${t.tile ? btnActive : ''}`}
        >
          Tile
        </button>

        <button
          type="button"
          onClick={t.onCycleTileGrid}
          className={`${btnBase} ${t.tileGrid > 1 ? btnActive : ''}`}
          title="Cycle tile preview grid (1×1 → 2×2 → 3×3 → 4×4)"
        >
          <Grid2X2 className="h-3.5 w-3.5" />
          <span className="font-mono tabular-nums">{t.tileGrid}×{t.tileGrid}</span>
        </button>

        {t.tileGrid > 1 && (
          <label className="inline-flex shrink-0 cursor-pointer select-none items-center gap-1 rounded-[7px] border border-[#1f2b24] bg-[#131917] px-2 py-1.5 text-xs text-[#8a9b90]">
            <input
              type="checkbox"
              checked={t.showSeams}
              onChange={(e) => t.onToggleSeams(e.target.checked)}
              className="h-3.5 w-3.5 accent-[#66b858]"
            />
            <span>Seams</span>
          </label>
        )}

        <div className="inline-flex shrink-0 items-center gap-1 rounded-[7px] border border-[#1f2b24] bg-[#131917] py-1 pr-1.5 pl-2 text-[11px] text-[#8a9b90]">
          <input
            type="number"
            value={t.seedInput}
            min={1}
            max={9999999}
            onChange={(e) => t.onChangeSeedInput(e.target.value)}
            onBlur={t.onCommitSeed}
            onKeyDown={(e) => {
              if (e.key === 'Enter') t.onCommitSeed();
            }}
            aria-label="Seed"
            className="w-14 bg-transparent text-right font-mono text-xs text-[#e3ebe5] outline-none"
          />
          <button
            type="button"
            onClick={t.onNewSeed}
            className="rounded p-0.5 text-[#8a9b90] hover:text-[#e3ebe5] cursor-pointer"
            aria-label="New seed"
          >
            <Dices className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    ),
  };
}
