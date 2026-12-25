import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Box,
  Camera,
  ChevronDown,
  Columns2,
  Dices,
  Grid2X2,
  GripVertical,
  Layers,
  Play,
  SlidersHorizontal,
  Square,
  X,
} from 'lucide-react';
import { DownloadMenu, type BatchExportTarget } from '../components/DownloadMenu';
import { Material3DPreview } from '../components/Material3DPreview';
import { StudioSidebar } from '../components/StudioSidebar';
import { ZoomableCanvasViewport } from '../components/ZoomableCanvasViewport';
import {
  clampResolutionForLod,
  DEFAULT_PARAMS,
  DEFAULT_RESOLUTION_BY_LOD,
  DETAIL_LEVEL_BY_KEY,
  formatResolutionLabel,
  getNextDetailLevel,
  isValidDetailLevel,
  isValidResolution,
  PBR_MAP_CHANNEL_BY_ID,
  PBR_MAP_CHANNELS,
  RESOLUTIONS_BY_LOD,
  SLIDER_BY_KEY,
  type DetailLevel,
  type GrassParams,
  type LayerDirtyScope,
  type ParamKey,
  type PbrMapChannel,
  type TextureResolution,
  type TileGridSize,
} from '../engine/schema';
import {
  computeTimeOfDayOverrides,
  TIME_OF_DAY_CONTROLLED_KEYS,
} from '../engine/timeOfDay';
import {
  WebGLGrassEngine,
  type PbrSnapshotSet,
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
import { createZipBlob, type ZipEntryInput } from '../utils/zipBuilder';

// Storage key retained as v5 for backwards compatibility with existing user workspaces
const STORAGE_KEY = 'texture-generator-grass-v5';
const LEGACY_STORAGE_KEYS = ['texture-generator-grass-v4', 'texture-generator-grass-v3'];

type CompareMode = 'off' | 'pbr' | 'snapshot';

interface PinnedSnapshotA {
  dataUrl: string;
  label: string;
  pixelated: boolean;
}

interface SavedGrassWorkspace {
  params: GrassParams;
  activePresetId: string | null;
  detailLevel: DetailLevel;
  resolution: TextureResolution;
  resolutionsByLod: Record<DetailLevel, TextureResolution>;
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
    let raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) {
      for (const k of LEGACY_STORAGE_KEYS) {
        raw = localStorage.getItem(k);
        if (raw) break;
      }
    }
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<SavedGrassWorkspace>;
    if (!parsed.params || typeof parsed.seed !== 'number') return null;

    const mergedParams = { ...DEFAULT_PARAMS, ...parsed.params };
    const detailLevel: DetailLevel = isValidDetailLevel(parsed.detailLevel)
      ? parsed.detailLevel
      : 'high';

    const savedByLod = parsed.resolutionsByLod;
    const resolutionsByLod: Record<DetailLevel, TextureResolution> = {
      low:
        savedByLod && isValidResolution(savedByLod.low)
          ? clampResolutionForLod(savedByLod.low, 'low')
          : DEFAULT_RESOLUTION_BY_LOD.low,
      medium:
        savedByLod && isValidResolution(savedByLod.medium)
          ? clampResolutionForLod(savedByLod.medium, 'medium')
          : DEFAULT_RESOLUTION_BY_LOD.medium,
      high:
        savedByLod && isValidResolution(savedByLod.high)
          ? clampResolutionForLod(savedByLod.high, 'high')
          : DEFAULT_RESOLUTION_BY_LOD.high,
      max:
        savedByLod && isValidResolution(savedByLod.max)
          ? clampResolutionForLod(savedByLod.max, 'max')
          : DEFAULT_RESOLUTION_BY_LOD.max,
    };

    const validRes = isValidResolution(parsed.resolution)
      ? clampResolutionForLod(parsed.resolution, detailLevel)
      : resolutionsByLod[detailLevel];
    resolutionsByLod[detailLevel] = validRes;

    return {
      params: mergedParams,
      activePresetId: parsed.activePresetId ?? null,
      detailLevel,
      resolution: validRes,
      resolutionsByLod,
      tile: Boolean(parsed.tile),
      seed: parsed.seed > 0 ? parsed.seed : 719341,
    };
  } catch {
    return null;
  }
}

export interface GrassToolbarState {
  detailLevel: DetailLevel;
  resolution: TextureResolution;
  mapChannel: PbrMapChannel;
  tile: boolean;
  tileGrid: TileGridSize;
  showSeams: boolean;
  seedInput: string;
  isGenerating: boolean;
  isExporting: boolean;
  sidebarOpen: boolean;
  onToggleSidebar: () => void;
  onCycleDetailLevel: () => void;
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
  onDownloadZip: (targets: BatchExportTarget[], channels: PbrMapChannel[]) => void;
  onCancelExport: () => void;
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
  const [detailLevel, setDetailLevel] = useState<DetailLevel>(
    () => initialSaved.current?.detailLevel ?? 'high'
  );
  const [resolutionsByLod, setResolutionsByLod] = useState<
    Record<DetailLevel, TextureResolution>
  >(
    () =>
      initialSaved.current?.resolutionsByLod ?? {
        ...DEFAULT_RESOLUTION_BY_LOD,
      }
  );
  const [resolution, setResolution] = useState<TextureResolution>(
    () => initialSaved.current?.resolution ?? DEFAULT_RESOLUTION_BY_LOD.high
  );
  const [tile, setTile] = useState<boolean>(() => initialSaved.current?.tile ?? false);
  const [tileGrid, setTileGrid] = useState<TileGridSize>(1);
  const [showSeams, setShowSeams] = useState(true);
  const [mapChannel, setMapChannel] = useState<PbrMapChannel>('albedo');
  const [view3D, setView3D] = useState<boolean>(false);
  const [compareMode, setCompareMode] = useState<CompareMode>('off');
  const [compareChannel, setCompareChannel] = useState<PbrMapChannel>('normal');
  const [splitPos, setSplitPos] = useState<number>(0.5);
  const [snapshotA, setSnapshotA] = useState<PinnedSnapshotA | null>(null);
  const [pbrSnapshots, setPbrSnapshots] = useState<PbrSnapshotSet | null>(null);
  const [seed, setSeed] = useState<number>(() => initialSaved.current?.seed ?? 719341);
  const [seedInput, setSeedInput] = useState<string>(() =>
    String(initialSaved.current?.seed ?? 719341)
  );
  const [liveUpdate, setLiveUpdate] = useState<boolean>(true);
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(true);

  const [isGenerating, setIsGenerating] = useState(false);
  const [isExporting, setIsExporting] = useState(false);
  const [webglError, setWebglError] = useState<string | null>(null);
  const [progress, setProgress] = useState<RenderProgress>({
    label: '',
    pct: 0,
    renderedBlades: 0,
    totalBlades: 0,
  });
  const [progressVisible, setProgressVisible] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const stageWrapRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<WebGLGrassEngine | null>(null);
  const renderHandleRef = useRef<RenderHandle | null>(null);
  const scrubRafRef = useRef<number | null>(null);
  const fullResTimerRef = useRef<number | null>(null);
  const hideProgressTimerRef = useRef<number | null>(null);
  const snapshot3DTimerRef = useRef<number | null>(null);
  const pendingScopeRef = useRef<LayerDirtyScope | 'all' | null>(null);
  const exportCancelledRef = useRef<boolean>(false);

  const latestRef = useRef({
    params,
    detailLevel,
    resolution,
    resolutionsByLod,
    seed,
    tile,
    tileGrid,
    showSeams,
    mapChannel,
    view3D,
    compareMode,
    compareChannel,
    splitPos,
  });
  latestRef.current = {
    params,
    detailLevel,
    resolution,
    resolutionsByLod,
    seed,
    tile,
    tileGrid,
    showSeams,
    mapChannel,
    view3D,
    compareMode,
    compareChannel,
    splitPos,
  };

  useEffect(() => {
    try {
      const payload: SavedGrassWorkspace = {
        params,
        activePresetId,
        detailLevel,
        resolution,
        resolutionsByLod,
        tile,
        seed,
      };
      localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch {
      // Ignore quota errors
    }
  }, [params, activePresetId, detailLevel, resolution, resolutionsByLod, tile, seed]);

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
    if (snapshot3DTimerRef.current !== null) {
      window.clearTimeout(snapshot3DTimerRef.current);
      snapshot3DTimerRef.current = null;
    }
    pendingScopeRef.current = null;
  }, []);

  const refresh3DSnapshots = useCallback((immediate = false) => {
    const captureNow = () => {
      const engine = engineRef.current;
      const st = latestRef.current;
      if (!engine || !st.view3D || engine.getCurrentWorkResolution() === 0) return;
      const previewCap =
        st.detailLevel === 'low' ? Math.min(2048, Math.max(32, st.resolution)) : 1024;
      const snaps = engine.capturePbrMapsFor3D(
        st.detailLevel,
        st.params,
        st.resolution,
        st.seed,
        st.tile,
        {
          tileGrid: st.tileGrid,
          showSeams: st.showSeams,
          mapChannel: st.mapChannel,
        },
        previewCap
      );
      if (snaps) setPbrSnapshots(snaps);
    };

    if (snapshot3DTimerRef.current !== null) {
      window.clearTimeout(snapshot3DTimerRef.current);
      snapshot3DTimerRef.current = null;
    }
    if (immediate) {
      captureNow();
    } else {
      snapshot3DTimerRef.current = window.setTimeout(() => {
        snapshot3DTimerRef.current = null;
        captureNow();
      }, 65);
    }
  }, []);

  const executeRender = useCallback(
    (opts: {
      scope: LayerDirtyScope | 'all';
      detailLevel: DetailLevel;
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
      const curView = latestRef.current;
      const view = {
        tileGrid: curView.tileGrid,
        showSeams: curView.showSeams,
        mapChannel: curView.mapChannel,
        splitChannel: curView.compareMode === 'pbr' ? curView.compareChannel : null,
        splitPos: curView.splitPos,
      };

      renderHandleRef.current = engine.renderDirty({
        scope: opts.scope,
        detailLevel: opts.detailLevel,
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
          if (latestRef.current.view3D) {
            refresh3DSnapshots(false);
          }
          opts.onDone?.();
        },
      });
    },
    [refresh3DSnapshots]
  );

  const runFullGenerate = useCallback(
    (opts: {
      detailLevel: DetailLevel;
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
        detailLevel: opts.detailLevel,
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
      curLod: DetailLevel,
      curRes: TextureResolution,
      curSeed: number,
      curTile: boolean
    ) => {
      const engine = engineRef.current;
      if (!engine) return;
      const scope = SLIDER_BY_KEY[key].scope;

      // Ultra-fast (<2ms even at 4K!) single-layer GPU updates: run immediately!
      if (scope === 'composite' || scope === 'clover' || scope === 'ground') {
        const curWorkRes =
          curLod === 'low'
            ? engine.computeEffectivePixelGrid(curRes, nextParams)
            : engine.getCurrentWorkResolution() || Math.min(curRes, engine.getMaxResolution());
        executeRender({
          scope,
          detailLevel: curLod,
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
      pendingScopeRef.current = mergeScopes(pendingScopeRef.current, scope);

      if (scrubRafRef.current === null) {
        scrubRafRef.current = requestAnimationFrame(() => {
          scrubRafRef.current = null;
          const mergedScope = pendingScopeRef.current ?? 'grass';
          pendingScopeRef.current = null;
          const st = latestRef.current;
          const maxGpuRes = engine.getMaxResolution();
          const targetPreviewRes = Math.min(st.resolution, maxGpuRes);

          let interactiveRes: number = targetPreviewRes;
          if (st.detailLevel === 'max') {
            interactiveRes = Math.min(targetPreviewRes, 1280);
          } else if (st.detailLevel === 'high' || st.detailLevel === 'medium') {
            interactiveRes = targetPreviewRes > 2048 ? 1536 : targetPreviewRes;
          }

          executeRender({
            scope: mergedScope,
            detailLevel: st.detailLevel,
            params: st.params,
            resolution: st.resolution,
            workResolution: interactiveRes,
            seed: st.seed,
            tile: st.tile,
            showProgressUi: false,
          });

          if (st.detailLevel !== 'low' && interactiveRes < targetPreviewRes) {
            if (fullResTimerRef.current !== null) {
              window.clearTimeout(fullResTimerRef.current);
            }
            const refineDelay = st.detailLevel === 'max' ? 190 : 140;
            fullResTimerRef.current = window.setTimeout(() => {
              fullResTimerRef.current = null;
              const latest = latestRef.current;
              executeRender({
                scope: 'all',
                detailLevel: latest.detailLevel,
                params: latest.params,
                resolution: latest.resolution,
                workResolution: latest.resolution,
                seed: latest.seed,
                tile: latest.tile,
                showProgressUi: true,
              });
            }, refineDelay);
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
          detailLevel: st.detailLevel,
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
      clearScheduledWork();
      renderHandleRef.current?.cancel();
      setIsGenerating(false);
      setProgressVisible(false);
      setWebglError('Graphics context was paused by the browser. Recovering…');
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

  // Instant <0.5ms GPU composite update when cycling grid, seams, PBR map channel, or live split compare
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || engine.getCurrentWorkResolution() === 0) return;
    const st = latestRef.current;
    engine.compositeToCanvas(st.detailLevel, st.params, st.resolution, st.seed, st.tile, {
      tileGrid,
      showSeams,
      mapChannel,
      splitChannel: compareMode === 'pbr' ? compareChannel : null,
      splitPos,
    });
  }, [tileGrid, showSeams, mapChannel, compareMode, compareChannel, splitPos]);

  const pinCurrentAsSnapshotA = useCallback(() => {
    const engine = engineRef.current;
    const canvas = canvasRef.current;
    if (!engine || !canvas || engine.getCurrentWorkResolution() === 0) return;
    const st = latestRef.current;
    // Composite without GPU split so the pinned snapshot is a clean full-frame A reference
    engine.compositeToCanvas(st.detailLevel, st.params, st.resolution, st.seed, st.tile, {
      tileGrid: st.tileGrid,
      showSeams: st.showSeams,
      mapChannel: st.mapChannel,
      splitChannel: null,
      splitPos: 0.5,
    });
    try {
      const dataUrl = canvas.toDataURL('image/png');
      const lodInfo = DETAIL_LEVEL_BY_KEY[st.detailLevel];
      const chInfo = PBR_MAP_CHANNEL_BY_ID[st.mapChannel];
      setSnapshotA({
        dataUrl,
        label: `${lodInfo.shortLabel} · ${formatResolutionLabel(st.resolution)} · ${chInfo.shortLabel}`,
        pixelated: st.detailLevel === 'low',
      });
    } catch {
      // Ignore canvas readback errors
    }
  }, []);

  const handleToggleCompare = useCallback(() => {
    setView3D(false);
    setCompareMode((cur) => {
      if (cur !== 'off') return 'off';
      if (compareChannel === mapChannel) {
        setCompareChannel(mapChannel === 'albedo' ? 'normal' : 'albedo');
      }
      return 'pbr';
    });
  }, [compareChannel, mapChannel]);

  const handleSelectCompareMode = useCallback(
    (nextMode: CompareMode) => {
      setCompareMode(nextMode);
      if (nextMode === 'snapshot' && !snapshotA) {
        pinCurrentAsSnapshotA();
      } else if (nextMode === 'pbr' && compareChannel === mapChannel) {
        setCompareChannel(mapChannel === 'albedo' ? 'normal' : 'albedo');
      }
    },
    [snapshotA, pinCurrentAsSnapshotA, compareChannel, mapChannel]
  );

  const handleSplitPointerDown = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    e.stopPropagation();
    e.preventDefault();
    const target = e.currentTarget;
    target.setPointerCapture(e.pointerId);

    const updateFromClientX = (clientX: number) => {
      const rect = stageWrapRef.current?.getBoundingClientRect();
      if (!rect || rect.width <= 0) return;
      const pct = Math.max(0.02, Math.min(0.98, (clientX - rect.left) / rect.width));
      setSplitPos(pct);
    };
    updateFromClientX(e.clientX);

    const onMove = (ev: PointerEvent) => {
      updateFromClientX(ev.clientX);
    };
    const onUp = () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
  }, []);

  // Capture fresh 5-map PBR set immediately when entering 3D preview mode
  useEffect(() => {
    if (view3D) {
      refresh3DSnapshots(true);
    }
  }, [view3D, refresh3DSnapshots]);

  const handleChangeParam = useCallback(
    (key: ParamKey, value: number) => {
      setActivePresetId(null);
      setParams((prev) => {
        const next: GrassParams =
          key === 'timeOfDay'
            ? { ...prev, timeOfDay: value, ...computeTimeOfDayOverrides(value) }
            : { ...prev, [key]: value };
        latestRef.current.params = next;
        if (liveUpdate) {
          scheduleIncrementalUpdate(key, next, detailLevel, resolution, seed, tile);
        }
        return next;
      });
    },
    [liveUpdate, scheduleIncrementalUpdate, detailLevel, resolution, seed, tile]
  );

  const handleResetParam = useCallback(
    (key: ParamKey) => {
      setActivePresetId(null);
      setParams((prev) => {
        const next: GrassParams = { ...prev, [key]: DEFAULT_PARAMS[key] };
        if (key === 'timeOfDay') {
          for (const k of TIME_OF_DAY_CONTROLLED_KEYS) {
            next[k] = DEFAULT_PARAMS[k];
          }
        }
        latestRef.current.params = next;
        if (liveUpdate) {
          scheduleIncrementalUpdate(key, next, detailLevel, resolution, seed, tile);
        }
        return next;
      });
    },
    [liveUpdate, scheduleIncrementalUpdate, detailLevel, resolution, seed, tile]
  );

  const handleResetAll = useCallback(() => {
    const nextParams = { ...DEFAULT_PARAMS };
    setParams(nextParams);
    setActivePresetId(null);
    runFullGenerate({ detailLevel, params: nextParams, resolution, seed, tile });
  }, [detailLevel, resolution, seed, tile, runFullGenerate]);

  // Cycle Detail Level: Low → Medium → High → Max → Low
  const handleCycleDetailLevel = useCallback(() => {
    const st = latestRef.current;
    const nextLod = getNextDetailLevel(st.detailLevel);
    const nextRes = clampResolutionForLod(st.resolutionsByLod[nextLod], nextLod);

    latestRef.current.detailLevel = nextLod;
    latestRef.current.resolution = nextRes;
    setDetailLevel(nextLod);
    setResolution(nextRes);
    setActivePresetId(null);

    runFullGenerate({
      detailLevel: nextLod,
      params: st.params,
      resolution: nextRes,
      seed: st.seed,
      tile: st.tile,
    });
  }, [runFullGenerate]);

  // Custom User Preset handlers (remember & restore Detail Level!)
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
        detailLevel,
        createdAt: Date.now(),
      };
      setPresets((prev) => {
        const next = sortUserPresets([entry, ...prev]);
        saveAllUserPresetsForTab('grass', next);
        return next;
      });
      setActivePresetId(id);
    },
    [params, seed, tile, resolution, detailLevel]
  );

  const handleSelectUserPreset = useCallback(
    (preset: UserPreset<GrassParams>) => {
      const mergedParams = { ...DEFAULT_PARAMS, ...preset.params };
      const restoredLod: DetailLevel = isValidDetailLevel(preset.detailLevel)
        ? preset.detailLevel
        : 'high';
      const restoredRes = clampResolutionForLod(preset.resolution, restoredLod);

      latestRef.current.params = mergedParams;
      latestRef.current.detailLevel = restoredLod;
      latestRef.current.resolution = restoredRes;
      latestRef.current.seed = preset.seed;
      latestRef.current.tile = preset.tile;

      setParams(mergedParams);
      setDetailLevel(restoredLod);
      setResolution(restoredRes);
      setResolutionsByLod((prev) => ({ ...prev, [restoredLod]: restoredRes }));
      setSeed(preset.seed);
      setSeedInput(String(preset.seed));
      setTile(preset.tile);
      setActivePresetId(preset.id);

      runFullGenerate({
        detailLevel: restoredLod,
        params: mergedParams,
        resolution: restoredRes,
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
      detailLevel,
      params,
      resolution,
      seed,
      tile,
      {
        tileGrid,
        showSeams,
        mapChannel,
        splitChannel: compareMode === 'pbr' ? compareChannel : null,
        splitPos,
      },
      (canvas) => captureCanvasThumbnail(canvas, 128, detailLevel === 'low')
    );
  }, [
    detailLevel,
    params,
    resolution,
    seed,
    tile,
    tileGrid,
    showSeams,
    mapChannel,
    compareMode,
    compareChannel,
    splitPos,
  ]);

  const handleSelectResolution = useCallback(
    (nextRes: TextureResolution) => {
      if (nextRes === resolution) return;
      latestRef.current.resolution = nextRes;
      setResolution(nextRes);
      setResolutionsByLod((prev) => ({ ...prev, [detailLevel]: nextRes }));
      runFullGenerate({ detailLevel, params, resolution: nextRes, seed, tile });
    },
    [detailLevel, resolution, params, seed, tile, runFullGenerate]
  );

  const handleToggleTile = useCallback(() => {
    const nextTile = !tile;
    latestRef.current.tile = nextTile;
    setTile(nextTile);
    runFullGenerate({ detailLevel, params, resolution, seed, tile: nextTile });
  }, [detailLevel, tile, params, resolution, seed, runFullGenerate]);

  const handleCommitSeed = useCallback(() => {
    const parsed = parseInt(seedInput, 10);
    const valid = Number.isFinite(parsed) && parsed > 0 ? parsed : 719341;
    latestRef.current.seed = valid;
    setSeed(valid);
    setSeedInput(String(valid));
    runFullGenerate({ detailLevel, params, resolution, seed: valid, tile });
  }, [detailLevel, seedInput, params, resolution, tile, runFullGenerate]);

  const handleNewSeed = useCallback(() => {
    const nextSeed = Math.floor(Math.random() * 900000) + 100000;
    latestRef.current.seed = nextSeed;
    setSeed(nextSeed);
    setSeedInput(String(nextSeed));
    runFullGenerate({ detailLevel, params, resolution, seed: nextSeed, tile });
  }, [detailLevel, params, resolution, tile, runFullGenerate]);

  const handleStop = useCallback(() => {
    clearScheduledWork();
    renderHandleRef.current?.cancel();
    setIsGenerating(false);
    setProgressVisible(false);
  }, [clearScheduledWork]);

  const handleDownload = useCallback(() => {
    const engine = engineRef.current;
    if (!engine || isExporting) return;

    const triggerBlobDownload = async () => {
      setIsExporting(true);
      const isTiled8K = resolution > engine.getMaxResolution();
      const activeCh = latestRef.current.mapChannel;
      if (isTiled8K) {
        setProgressVisible(true);
        setProgress({
          label: `Baking ${formatResolutionLabel(resolution)}`,
          pct: 2,
          renderedBlades: 0,
          totalBlades: 0,
        });
      }

      try {
        const resTag = formatResolutionLabel(resolution);
        const tileTag = tile ? '_tile' : '';
        const chTag = activeCh === 'albedo' ? '' : `_${activeCh}`;
        const filename = `grass_${detailLevel}_${resTag}${chTag}${tileTag}_seed${seed}.png`;
        const blob = await engine.exportPNGBlob(
          detailLevel,
          params,
          resolution,
          seed,
          tile,
          {
            tileGrid: latestRef.current.tileGrid,
            showSeams: latestRef.current.showSeams,
            mapChannel: activeCh,
            splitChannel:
              latestRef.current.compareMode === 'pbr'
                ? latestRef.current.compareChannel
                : null,
            splitPos: latestRef.current.splitPos,
          },
          (pct) => {
            setProgress({
              label: `Baking ${resTag}`,
              pct,
              renderedBlades: 0,
              totalBlades: 0,
            });
          }
        );
        if (!blob) return;
        const url = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.download = filename;
        link.href = url;
        document.body.appendChild(link);
        link.click();
        link.remove();
        window.setTimeout(() => URL.revokeObjectURL(url), 5000);
      } finally {
        setIsExporting(false);
        if (isTiled8K) {
          hideProgressTimerRef.current = window.setTimeout(() => {
            setProgressVisible(false);
          }, 400);
        }
      }
    };

    const expectedWorkRes =
      detailLevel === 'low'
        ? engine.computeEffectivePixelGrid(resolution, params)
        : Math.min(resolution, engine.getMaxResolution());

    if (resolution <= engine.getMaxResolution() && engine.getCurrentWorkResolution() < expectedWorkRes) {
      runFullGenerate({
        detailLevel,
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
  }, [detailLevel, params, resolution, seed, tile, isExporting, runFullGenerate]);

  const handleCancelExport = useCallback(() => {
    exportCancelledRef.current = true;
    renderHandleRef.current?.cancel();
  }, []);

  const handleDownloadZip = useCallback(
    async (targets: BatchExportTarget[], channels: PbrMapChannel[]) => {
      const engine = engineRef.current;
      if (!engine || isExporting || targets.length === 0) return;

      const exportChannels: PbrMapChannel[] =
        channels.length > 0 ? channels : ['albedo'];
      const includeMapSuffix =
        exportChannels.length > 1 || exportChannels[0] !== 'albedo';

      clearScheduledWork();
      renderHandleRef.current?.cancel();
      exportCancelledRef.current = false;
      setIsExporting(true);
      setProgressVisible(true);

      const snapshot = {
        params: { ...latestRef.current.params },
        detailLevel: latestRef.current.detailLevel,
        resolution: latestRef.current.resolution,
        seed: latestRef.current.seed,
        tile: latestRef.current.tile,
      };
      const tileTag = snapshot.tile ? '_tile' : '';
      const entries: ZipEntryInput[] = [];

      try {
        for (let i = 0; i < targets.length; i++) {
          if (exportCancelledRef.current) break;
          const t = targets[i];
          const resTag = formatResolutionLabel(t.resolution);
          const lodInfo = DETAIL_LEVEL_BY_KEY[t.detailLevel];
          const mapTag =
            exportChannels.length > 1 ? ` (${exportChannels.length} maps)` : '';
          const itemPrefix = `ZIP ${i + 1}/${targets.length} · ${lodInfo.shortLabel} ${resTag}${mapTag}`;

          setProgress({
            label: itemPrefix,
            pct: Math.round((i / targets.length) * 100),
            renderedBlades: 0,
            totalBlades: 0,
          });

          const mapBlobs = await engine.renderAndExportPbrMaps(
            t.detailLevel,
            snapshot.params,
            t.resolution,
            snapshot.seed,
            snapshot.tile,
            exportChannels,
            (itemPct) => {
              const overall = Math.min(
                99,
                Math.round(((i + itemPct / 100) / targets.length) * 100)
              );
              setProgress({
                label: itemPrefix,
                pct: overall,
                renderedBlades: 0,
                totalBlades: 0,
              });
            },
            () => exportCancelledRef.current
          );

          if (exportCancelledRef.current) break;

          for (const ch of exportChannels) {
            const blob = mapBlobs[ch];
            if (!blob) continue;
            const bytes = new Uint8Array(await blob.arrayBuffer());
            const chSuffix = includeMapSuffix ? `_${ch}` : '';
            const filename = `LOD${i}_grass_${t.detailLevel}_${resTag}${chSuffix}${tileTag}_seed${snapshot.seed}.png`;
            entries.push({ name: filename, data: bytes });
          }
        }

        if (!exportCancelledRef.current && entries.length > 0) {
          setProgress({
            label: `Packing ${entries.length} PNGs…`,
            pct: 99,
            renderedBlades: 0,
            totalBlades: 0,
          });
          const zipBlob = createZipBlob(entries);
          const pbrTag = exportChannels.length > 1 ? '_PBR' : '';
          const zipName = `grass_LOD${pbrTag}_${entries.length}x${tileTag}_seed${snapshot.seed}.zip`;
          const url = URL.createObjectURL(zipBlob);
          const link = document.createElement('a');
          link.download = zipName;
          link.href = url;
          document.body.appendChild(link);
          link.click();
          link.remove();
          window.setTimeout(() => URL.revokeObjectURL(url), 10000);
          setProgress({
            label: `Saved ${entries.length} textures`,
            pct: 100,
            renderedBlades: 0,
            totalBlades: 0,
          });
        }
      } finally {
        setIsExporting(false);
        exportCancelledRef.current = false;
        // Restore active preview workspace cleanly after batch bake
        const cur = latestRef.current;
        executeRender({
          scope: 'all',
          detailLevel: cur.detailLevel,
          params: cur.params,
          resolution: cur.resolution,
          workResolution: cur.resolution,
          seed: cur.seed,
          tile: cur.tile,
          showProgressUi: false,
          onDone: () => {
            hideProgressTimerRef.current = window.setTimeout(() => {
              setProgressVisible(false);
            }, 500);
          },
        });
      }
    },
    [isExporting, clearScheduledWork, executeRender]
  );

  const handleCycleTileGrid = useCallback(() => {
    setTileGrid((cur) => {
      const next: TileGridSize = cur === 1 ? 2 : cur === 2 ? 3 : cur === 3 ? 4 : 1;
      latestRef.current.tileGrid = next;
      return next;
    });
  }, []);

  const toolbarState: GrassToolbarState = {
    detailLevel,
    resolution,
    mapChannel,
    tile,
    tileGrid,
    showSeams,
    seedInput,
    isGenerating,
    isExporting,
    sidebarOpen,
    onToggleSidebar: () => setSidebarOpen((v) => !v),
    onCycleDetailLevel: handleCycleDetailLevel,
    onSelectResolution: handleSelectResolution,
    onToggleTile: handleToggleTile,
    onCycleTileGrid: handleCycleTileGrid,
    onToggleSeams: setShowSeams,
    onChangeSeedInput: setSeedInput,
    onCommitSeed: handleCommitSeed,
    onNewSeed: handleNewSeed,
    onGenerate: () => runFullGenerate({ detailLevel, params, resolution, seed, tile }),
    onStop: handleStop,
    onDownload: handleDownload,
    onDownloadZip: (targets, channels) => {
      void handleDownloadZip(targets, channels);
    },
    onCancelExport: handleCancelExport,
  };

  return (
    <>
      {renderToolbar(toolbarState)}

      <div className="relative flex min-h-0 flex-1 flex-col-reverse overflow-hidden md:flex-row">
        <StudioSidebar
          open={sidebarOpen}
          onClose={() => setSidebarOpen(false)}
          detailLevel={detailLevel}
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
          hideZoomHud={view3D}
          topLeftSlot={
            <button
              type="button"
              onClick={() => setSidebarOpen((v) => !v)}
              className="absolute top-2.5 left-2.5 z-20 hidden items-center gap-1.5 rounded-[7px] border border-[#1f2b24] bg-[#131917]/90 px-2.5 py-1.5 text-xs font-medium text-[#e3ebe5] backdrop-blur-md transition hover:border-[#2d3e34] hover:bg-[#19221e] md:inline-flex cursor-pointer"
              aria-label="Toggle Controls"
            >
              <SlidersHorizontal className="h-3.5 w-3.5 text-[#82d474]" />
              <span>Controls</span>
            </button>
          }
          topCenterSlot={
            <div
              className={[
                'absolute left-1/2 z-20 flex max-w-[calc(100%-16px)] -translate-x-1/2 items-center',
                view3D ? 'top-2.5' : 'top-12 lg:top-2.5',
              ].join(' ')}
            >
              <div
                className="no-scrollbar inline-flex items-center gap-0.5 overflow-x-auto rounded-[8px] border border-[#1f2b24] bg-[#101613]/92 p-0.5 shadow-[0_8px_24px_rgba(0,0,0,0.45)] backdrop-blur-md"
                role="group"
                aria-label="PBR Texture Map & 3D Preview"
              >
                {PBR_MAP_CHANNELS.map((ch) => {
                  const active = !view3D && mapChannel === ch.id;
                  return (
                    <button
                      key={ch.id}
                      type="button"
                      onClick={() => {
                        setView3D(false);
                        setMapChannel(ch.id);
                      }}
                      title={`${ch.label} Map — ${ch.description}`}
                      className={[
                        'cursor-pointer whitespace-nowrap rounded-[5px] px-2 py-1 text-[11px] font-medium transition',
                        active
                          ? 'bg-[#66b858]/20 text-[#92e084]'
                          : 'text-[#8a9b90] hover:bg-white/[0.05] hover:text-[#e3ebe5]',
                      ].join(' ')}
                    >
                      {ch.shortLabel}
                    </button>
                  );
                })}
                <div className="mx-0.5 h-3.5 w-px shrink-0 bg-[#223028]" />
                <button
                  type="button"
                  onClick={() => {
                    setCompareMode('off');
                    setView3D((v) => !v);
                  }}
                  title="Interactive 3D PBR Material Preview (Terrain, Sphere, Plane with real height displacement & lighting)"
                  className={[
                    'inline-flex cursor-pointer items-center gap-1 whitespace-nowrap rounded-[5px] px-2 py-1 text-[11px] font-semibold transition',
                    view3D
                      ? 'bg-[#66b858] text-[#081207]'
                      : 'text-[#a8c5b1] hover:bg-white/[0.06] hover:text-[#e3ebe5]',
                  ].join(' ')}
                >
                  <Box className="h-3 w-3" />
                  <span>3D</span>
                </button>
                <button
                  type="button"
                  onClick={handleToggleCompare}
                  title="Split-Screen Material Compare (Live PBR Channel Wipe or Pinned A/B Snapshot)"
                  className={[
                    'inline-flex cursor-pointer items-center gap-1 whitespace-nowrap rounded-[5px] px-2 py-1 text-[11px] font-semibold transition',
                    !view3D && compareMode !== 'off'
                      ? 'bg-[#66b858] text-[#081207]'
                      : 'text-[#a8c5b1] hover:bg-white/[0.06] hover:text-[#e3ebe5]',
                  ].join(' ')}
                >
                  <Columns2 className="h-3 w-3" />
                  <span className="hidden sm:inline">Compare</span>
                </button>
              </div>
            </div>
          }
          overlaySlot={
            view3D ? (
              <Material3DPreview
                maps={pbrSnapshots}
                tile={tile}
                pixelated={detailLevel === 'low'}
                pixelGridRes={Math.max(
                  16,
                  Math.round(resolution / Math.max(1, Math.round(params.pixelSize)))
                )}
                sunAngle={params.sunAngle}
                sunElevation={params.sunElevation}
              />
            ) : null
          }
          bottomSlot={
            <>
              {/* Floating Split-Screen Compare Control Bar */}
              {!view3D && compareMode !== 'off' && (
                <div
                  data-no-pan="true"
                  className="pointer-events-auto absolute bottom-3 left-1/2 z-25 flex max-w-[calc(100%-16px)] -translate-x-1/2 flex-wrap items-center justify-center gap-1.5 rounded-[9px] border border-[#223028] bg-[#0e1411]/92 px-2 py-1.5 shadow-[0_12px_32px_rgba(0,0,0,0.65)] backdrop-blur-md"
                >
                  <div className="inline-flex items-center gap-0.5 rounded-[6px] bg-[#090d0b] p-0.5">
                    <button
                      type="button"
                      onClick={() => handleSelectCompareMode('pbr')}
                      className={[
                        'cursor-pointer whitespace-nowrap rounded-[5px] px-2 py-1 text-[11px] font-medium transition',
                        compareMode === 'pbr'
                          ? 'bg-[#66b858]/20 text-[#92e084]'
                          : 'text-[#8a9b90] hover:bg-white/[0.04] hover:text-[#e3ebe5]',
                      ].join(' ')}
                    >
                      PBR Split
                    </button>
                    <button
                      type="button"
                      onClick={() => handleSelectCompareMode('snapshot')}
                      className={[
                        'cursor-pointer whitespace-nowrap rounded-[5px] px-2 py-1 text-[11px] font-medium transition',
                        compareMode === 'snapshot'
                          ? 'bg-[#66b858]/20 text-[#92e084]'
                          : 'text-[#8a9b90] hover:bg-white/[0.04] hover:text-[#e3ebe5]',
                      ].join(' ')}
                    >
                      A/B Snapshot
                    </button>
                  </div>

                  <div className="hidden h-4 w-px bg-[#223028] sm:block" />

                  {compareMode === 'pbr' ? (
                    <div className="inline-flex items-center gap-1">
                      <span className="hidden text-[11px] text-[#7f9286] sm:inline">Right:</span>
                      <div className="inline-flex items-center gap-0.5 rounded-[6px] bg-[#090d0b] p-0.5">
                        {PBR_MAP_CHANNELS.map((ch) => {
                          const isRight = compareChannel === ch.id;
                          return (
                            <button
                              key={ch.id}
                              type="button"
                              onClick={() => setCompareChannel(ch.id)}
                              className={[
                                'cursor-pointer whitespace-nowrap rounded-[5px] px-1.5 py-1 text-[11px] font-medium transition',
                                isRight
                                  ? 'bg-[#66b858]/20 text-[#92e084]'
                                  : 'text-[#8a9b90] hover:bg-white/[0.04] hover:text-[#e3ebe5]',
                              ].join(' ')}
                            >
                              {ch.shortLabel}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  ) : (
                    <div className="inline-flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={pinCurrentAsSnapshotA}
                        className="inline-flex cursor-pointer items-center gap-1 whitespace-nowrap rounded-[5px] border border-[#66b858]/45 bg-[#66b858]/15 px-2 py-1 text-[11px] font-medium text-[#92e084] transition hover:bg-[#66b858]/25"
                        title="Capture current texture as Left (A) reference"
                      >
                        <Camera className="h-3 w-3" />
                        <span>Pin A</span>
                      </button>
                      {snapshotA && (
                        <span className="hidden font-mono text-[10.5px] tabular-nums text-[#8a9b90] sm:inline">
                          A: {snapshotA.label}
                        </span>
                      )}
                    </div>
                  )}

                  <button
                    type="button"
                    onClick={() => setCompareMode('off')}
                    className="inline-flex h-6 w-6 cursor-pointer items-center justify-center rounded-[5px] text-[#8a9b90] transition hover:bg-white/[0.06] hover:text-[#e3ebe5]"
                    title="Close Compare"
                    aria-label="Close Compare"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              )}

              {/* Render & Export Progress Indicator */}
              <div
                className={[
                  'pointer-events-none absolute left-1/2 z-25 flex -translate-x-1/2 items-center gap-2.5 whitespace-nowrap rounded-full border border-[#2d3e34] bg-[#0d1110]/90 px-3 py-1.5 text-[11px] text-[#e3ebe5] backdrop-blur-md transition duration-200',
                  view3D || compareMode !== 'off' ? 'bottom-16' : 'bottom-2.5',
                  progressVisible ? 'translate-y-0 opacity-100' : 'translate-y-2 opacity-0',
                ].join(' ')}
              >
                {progress.label && !progress.label.endsWith('%') && (
                  <span className="text-[#c5d4c9]">{progress.label}</span>
                )}
                <div className="h-1 w-24 shrink-0 overflow-hidden rounded-full bg-white/12">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-[#4b8f40] to-[#82d474]"
                    style={{ width: `${progress.pct}%` }}
                  />
                </div>
                <span className="font-mono tabular-nums text-[#82d474]">{progress.pct}%</span>
              </div>
            </>
          }
        >
          <div ref={stageWrapRef} className="relative h-full w-full">
            <canvas
              ref={canvasRef}
              width={1024}
              height={1024}
              className={[
                'block h-full w-full rounded border border-white/10 bg-[#0a1206] shadow-[0_22px_60px_rgba(0,0,0,0.72)]',
                detailLevel === 'low' ? '[image-rendering:pixelated]' : '',
              ].join(' ')}
            />

            {/* Pinned A/B Snapshot Left Overlay (inherits exact stage zoom & pan) */}
            {!view3D && compareMode === 'snapshot' && snapshotA && (
              <img
                src={snapshotA.dataUrl}
                alt="Pinned reference A"
                draggable={false}
                className={[
                  'pointer-events-none absolute inset-0 h-full w-full rounded object-fill select-none',
                  snapshotA.pixelated ? '[image-rendering:pixelated]' : '',
                ].join(' ')}
                style={{
                  clipPath: `inset(0 ${(1 - splitPos) * 100}% 0 0)`,
                }}
              />
            )}

            {/* Interactive Split-Screen Wipe Divider & Side Labels */}
            {!view3D && compareMode !== 'off' && (
              <>
                <div className="pointer-events-none absolute top-2 left-2 z-15 rounded bg-[#0a0f0c]/82 px-2 py-0.5 font-mono text-[10px] font-medium text-[#d5e3d9] backdrop-blur-xs">
                  {compareMode === 'pbr'
                    ? PBR_MAP_CHANNEL_BY_ID[mapChannel].label
                    : 'A · Pinned'}
                </div>
                <div className="pointer-events-none absolute top-2 right-2 z-15 rounded bg-[#0a0f0c]/82 px-2 py-0.5 font-mono text-[10px] font-medium text-[#92e084] backdrop-blur-xs">
                  {compareMode === 'pbr'
                    ? PBR_MAP_CHANNEL_BY_ID[compareChannel].label
                    : 'B · Live'}
                </div>

                <div
                  data-no-pan="true"
                  role="slider"
                  tabIndex={0}
                  aria-label="Split compare divider"
                  aria-valuemin={2}
                  aria-valuemax={98}
                  aria-valuenow={Math.round(splitPos * 100)}
                  onPointerDown={handleSplitPointerDown}
                  onDoubleClick={(e) => {
                    e.stopPropagation();
                    setSplitPos(0.5);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'ArrowLeft') setSplitPos((p) => Math.max(0.02, p - 0.03));
                    if (e.key === 'ArrowRight') setSplitPos((p) => Math.min(0.98, p + 0.03));
                  }}
                  style={{ left: `${splitPos * 100}%` }}
                  className="group absolute inset-y-0 z-20 flex w-7 -translate-x-1/2 cursor-ew-resize touch-none items-center justify-center outline-none"
                >
                  <div className="h-full w-[1.5px] bg-[#82d474]/90 shadow-[0_0_8px_rgba(0,0,0,0.95)]" />
                  <div className="absolute flex h-7 w-5 items-center justify-center rounded-md border border-[#82d474]/80 bg-[#0d1410]/95 text-[#92e084] shadow-[0_4px_14px_rgba(0,0,0,0.75)] transition group-hover:scale-110">
                    <GripVertical className="h-3.5 w-3.5" />
                  </div>
                </div>
              </>
            )}

            {webglError && (
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 rounded border border-[#2d3e34] bg-[#0d1110]/95 p-6 text-center text-xs text-[#f08a8a]">
                <span>{webglError}</span>
              </div>
            )}
          </div>
        </ZoomableCanvasViewport>
      </div>
    </>
  );
};

function renderResolutionControl(t: GrassToolbarState, compact = false) {
  const options = RESOLUTIONS_BY_LOD[t.detailLevel];

  // Low LOD has 11 progressive resolutions (32px .. 2K): use a crisp studio select dropdown
  if (options.length > 4) {
    return (
      <div className="relative inline-flex shrink-0 items-center">
        <select
          value={t.resolution}
          onChange={(e) => t.onSelectResolution(Number(e.target.value) as TextureResolution)}
          aria-label="Resolution"
          title="Pixel art texture resolution (32px to 2K)"
          className="h-[30px] appearance-none rounded-[7px] border border-[#1f2b24] bg-[#131917] py-1 pr-6 pl-2.5 font-mono text-xs font-medium tabular-nums text-[#82d474] outline-none transition hover:border-[#2d3e34] hover:bg-[#19221e] focus:border-[#66b858]/60 cursor-pointer"
        >
          {options.map((r) => (
            <option
              key={r.value}
              value={r.value}
              className="bg-[#0d1110] text-[#e3ebe5]"
            >
              {r.label}
            </option>
          ))}
        </select>
        <ChevronDown className="pointer-events-none absolute right-1.5 h-3.5 w-3.5 text-[#8a9b90]" />
      </div>
    );
  }

  return (
    <div
      className="inline-flex shrink-0 gap-0.5 rounded-[7px] border border-[#1f2b24] bg-[#131917] p-0.5"
      role="group"
      aria-label="Resolution"
    >
      {options.map((r) => (
        <button
          key={r.value}
          type="button"
          onClick={() => t.onSelectResolution(r.value)}
          className={[
            'rounded-[5px] px-2 py-1 text-xs font-medium transition whitespace-nowrap cursor-pointer',
            t.resolution === r.value
              ? 'bg-[#66b858]/15 text-[#82d474]'
              : compact
                ? 'text-[#8a9b90]'
                : 'text-[#8a9b90] hover:bg-white/[0.04] hover:text-[#e3ebe5]',
          ].join(' ')}
        >
          {r.label}
        </button>
      ))}
    </div>
  );
}

export function renderGrassToolbarControls(t: GrassToolbarState) {
  const btnBase =
    'inline-flex items-center justify-center gap-1.5 rounded-[7px] border border-[#1f2b24] bg-[#131917] px-2.5 py-1.5 text-xs font-medium text-[#e3ebe5] transition hover:border-[#2d3e34] hover:bg-[#19221e] active:translate-y-px whitespace-nowrap shrink-0 cursor-pointer';
  const btnActive = '!border-[#66b858]/45 !bg-[#66b858]/15 !text-[#82d474]';

  const lodInfo = DETAIL_LEVEL_BY_KEY[t.detailLevel];
  const lodAccent =
    t.detailLevel === 'max'
      ? '!border-[#82d474]/55 !bg-[#66b858]/20 !text-[#9be88e]'
      : t.detailLevel === 'low'
        ? '!border-[#66b858]/40 !bg-[#66b858]/12 !text-[#82d474]'
        : t.detailLevel === 'medium'
          ? '!border-[#d4a858]/45 !bg-[#d4a858]/14 !text-[#e8c67e]'
          : '';

  const lodButton = (
    <button
      type="button"
      onClick={t.onCycleDetailLevel}
      className={`${btnBase} ${lodAccent}`}
      title={`Detail Level: ${lodInfo.label} (${lodInfo.subtitle}) — click to cycle Low → Medium → High → Max`}
      aria-label={`Detail Level: ${lodInfo.label}`}
    >
      <Layers className="h-3.5 w-3.5" />
      <span>{lodInfo.shortLabel}</span>
    </button>
  );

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
        {lodButton}
        {renderResolutionControl(t, false)}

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

        <DownloadMenu
          activeDetailLevel={t.detailLevel}
          activeResolution={t.resolution}
          activeMapChannel={t.mapChannel}
          isExporting={t.isExporting}
          onDownloadActive={t.onDownload}
          onDownloadZip={t.onDownloadZip}
          onCancelExport={t.onCancelExport}
        />
      </>
    ),
    mobileSubStrip: (
      <div className="no-scrollbar flex items-center gap-1.5 overflow-x-auto border-t border-[#1f2b24] px-3 py-1.5 lg:hidden">
        {lodButton}
        {renderResolutionControl(t, true)}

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
