import React, { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Blend,
  Box,
  Camera,
  ChevronLeft,
  ChevronRight,
  Columns2,
  GripVertical,
  Pause,
  Play,
  Power,
  RefreshCw,
  RotateCcw,
  SlidersHorizontal,
  Square,
  Wind,
  X,
} from 'lucide-react';
import type { BatchExportTarget } from '../components/DownloadMenu';
import { StudioSidebar } from '../components/StudioSidebar';
import { ZoomableCanvasViewport } from '../components/ZoomableCanvasViewport';
import { useMaterialLibrary } from '../context/MaterialLibraryContext';
import {
  DEFAULT_DIRT_PARAMS,
  DIRT_SLIDER_BY_KEY,
  DIRT_SLIDER_SECTIONS,
  type DirtDirtyScope,
  type DirtParamKey,
  type DirtParams,
} from '../engine/dirtSchema';
import {
  clampResolution,
  DEFAULT_RESOLUTION,
  formatResolutionLabel,
  isValidResolution,
  migrateLegacyStyle,
  PBR_MAP_CHANNEL_BY_ID,
  PBR_MAP_CHANNELS,
  TEXTURE_STYLE_BY_KEY,
  type PbrMapChannel,
  type TextureResolution,
  type TextureStyle,
  type TileGridSize,
} from '../engine/schema';
import {
  computeTimeOfDayOverrides,
  TIME_OF_DAY_CONTROLLED_KEYS,
} from '../engine/timeOfDay';
import { WebGLDirtEngine } from '../engine/webglDirtEngine';
import type {
  AnimationRenderState,
  ExportMapKey,
  PbrSnapshotSet,
  RenderHandle,
  RenderProgress,
  ViewportCameraState,
} from '../engine/webglGrassEngine';
import { DIRT_BUILT_IN_PRESETS } from '../presets/dirtBuiltInPresets';
import {
  captureCanvasThumbnail,
  exportPresetsToJson,
  loadUserPresets,
  parseImportedPresetsJson,
  saveAllUserPresetsForTab,
  sortUserPresets,
  type UserPreset,
} from '../presets/presetStore';
import {
  computeFlipbookGrid,
  FlipbookSheetAssembler,
  formatExportFolderName,
  formatFlipbookPath,
  formatFrameIndex,
  formatSequenceFramePath,
  type AnimationExportOptions,
} from '../utils/animationExport';
import {
  CHANNEL_PACK_BY_ID,
  getExportExtension,
  type ExportFormatOptions,
} from '../utils/exportFormats';
import { randomizeParams } from '../utils/randomizer';
import { createZipBlob, type ZipEntryInput } from '../utils/zipBuilder';
import { APP_VERSION } from '../version';
import type { GrassToolbarState } from './GrassGeneratorTab';

const Material3DPreview = lazy(() =>
  import('../components/Material3DPreview').then((m) => ({ default: m.Material3DPreview }))
);
const MaterialBlendPreview = lazy(() =>
  import('../components/MaterialBlendPreview').then((m) => ({ default: m.MaterialBlendPreview }))
);
const ShortcutsModal = lazy(() =>
  import('../components/ShortcutsModal').then((m) => ({ default: m.ShortcutsModal }))
);

const STORAGE_KEY = 'texture-generator-dirt-v1';
const INIT_DIRT_SEED = 318421;

function buildInitDirtParams(): DirtParams {
  return {
    ...DEFAULT_DIRT_PARAMS,
    timeOfDay: 12,
    ...computeTimeOfDayOverrides(12),
    soilType: 0,
    clodDensity: 56,
    clodScale: 1.0,
    clodRelief: 50,
    crackAmount: 12,
    erosionRills: 14,
    trailRuts: 0,
    pebbleDensity: 65,
    rockDensity: 24,
    twigsRoots: 18,
    leafLitter: 10,
    sparseMoss: 0,
    sparseGrass: 0,
    wetness: 0,
    rainPuddles: 0,
    dewDrops: 0,
    frostSnow: 0,
    macroShade: 0,
  };
}

interface SavedDirtWorkspace {
  params: DirtParams;
  seed: number;
  tile: boolean;
  resolution: TextureResolution;
  style: TextureStyle;
  activePresetId?: string | null;
  lockedParams?: DirtParamKey[];
  enabledMaps?: Partial<Record<PbrMapChannel, boolean>>;
}

interface DirtHistoryEntry {
  params: DirtParams;
  seed: number;
  tile: boolean;
  resolution: TextureResolution;
  style: TextureStyle;
}

const MAX_HISTORY_ENTRIES = 60;
const HISTORY_COALESCE_MS = 450;

const DEFAULT_ENABLED_MAPS: Record<PbrMapChannel, boolean> = {
  albedo: true,
  normal: true,
  height: true,
  roughness: true,
  ao: true,
};

type CompareMode = 'off' | 'pbr' | 'snapshot';

interface PinnedSnapshotA {
  dataUrl: string;
  label: string;
}

function loadSavedDirt(): SavedDirtWorkspace | null {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<SavedDirtWorkspace>;
    const mergedParams = { ...DEFAULT_DIRT_PARAMS, ...(parsed.params ?? {}) };
    const resolution = isValidResolution(parsed.resolution)
      ? clampResolution(Number(parsed.resolution))
      : DEFAULT_RESOLUTION;
    const style = migrateLegacyStyle(parsed.style);
    const seed =
      typeof parsed.seed === 'number' && Number.isFinite(parsed.seed) && parsed.seed > 0
        ? Math.min(9999999, Math.round(parsed.seed))
        : INIT_DIRT_SEED;
    const lockedParams = Array.isArray(parsed.lockedParams)
      ? parsed.lockedParams.filter((k): k is DirtParamKey => k in DEFAULT_DIRT_PARAMS)
      : [];
    return {
      params: mergedParams,
      seed,
      tile: parsed.tile ?? true,
      resolution,
      style,
      activePresetId: parsed.activePresetId ?? null,
      lockedParams,
      enabledMaps: parsed.enabledMaps,
    };
  } catch {
    return null;
  }
}

function disposePbrSnapshotSet(set: PbrSnapshotSet | null | undefined): void {
  if (!set) return;
  set.albedo.width = 0;
  set.albedo.height = 0;
  set.normal.width = 0;
  set.normal.height = 0;
  set.height.width = 0;
  set.height.height = 0;
  set.roughness.width = 0;
  set.roughness.height = 0;
  set.ao.width = 0;
  set.ao.height = 0;
}

function disposePbrSnapshotList(list: PbrSnapshotSet[] | null | undefined): void {
  if (!list) return;
  for (const s of list) disposePbrSnapshotSet(s);
}

interface DirtGeneratorTabProps {
  renderToolbar: (toolbar: GrassToolbarState) => React.ReactNode;
}

export const DirtGeneratorTab: React.FC<DirtGeneratorTabProps> = ({ renderToolbar }) => {
  const { publishMaterialSnapshot } = useMaterialLibrary();
  const initialSaved = useRef<SavedDirtWorkspace | null>(loadSavedDirt());

  const [params, setParams] = useState<DirtParams>(
    () => initialSaved.current?.params ?? { ...DEFAULT_DIRT_PARAMS }
  );
  const [presets, setPresets] = useState<UserPreset<DirtParams>[]>(() =>
    loadUserPresets<DirtParams>('dirt')
  );
  const [activePresetId, setActivePresetId] = useState<string | null>(
    () => initialSaved.current?.activePresetId ?? null
  );
  const [lockedParams, setLockedParams] = useState<Set<DirtParamKey>>(
    () => new Set(initialSaved.current?.lockedParams ?? [])
  );
  const [canUndo, setCanUndo] = useState(false);
  const [canRedo, setCanRedo] = useState(false);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [textureStyle, setTextureStyle] = useState<TextureStyle>(
    () => initialSaved.current?.style ?? 'raw'
  );
  const [resolution, setResolution] = useState<TextureResolution>(
    () => initialSaved.current?.resolution ?? DEFAULT_RESOLUTION
  );
  const [tile, setTile] = useState<boolean>(() => initialSaved.current?.tile ?? true);
  const [tileGrid, setTileGrid] = useState<TileGridSize>(1);
  const [showSeams, setShowSeams] = useState<boolean>(true);
  const [mapChannel, setMapChannel] = useState<PbrMapChannel>('albedo');
  const [enabledMaps, setEnabledMaps] = useState<Record<PbrMapChannel, boolean>>(() => ({
    ...DEFAULT_ENABLED_MAPS,
    ...(initialSaved.current?.enabledMaps ?? {}),
  }));
  const [view3D, setView3D] = useState<boolean>(false);
  const [viewBlend, setViewBlend] = useState<boolean>(false);
  const [compareMode, setCompareMode] = useState<CompareMode>('off');
  const [compareChannel, setCompareChannel] = useState<PbrMapChannel>('normal');
  const [splitPos, setSplitPos] = useState<number>(0.5);
  const [snapshotA, setSnapshotA] = useState<PinnedSnapshotA | null>(null);
  const [pbrSnapshots, setPbrSnapshots] = useState<PbrSnapshotSet | null>(null);

  // Animation state
  const [animActive, setAnimActive] = useState<boolean>(false);
  const [animPlaying, setAnimPlaying] = useState<boolean>(false);
  const [animBaking, setAnimBaking] = useState<boolean>(false);
  const [animBakeProgress, setAnimBakeProgress] = useState<{
    frame: number;
    totalFrames: number;
    pct: number;
  } | null>(null);
  const [animBakedReady, setAnimBakedReady] = useState<boolean>(false);
  const [animBakeStale, setAnimBakeStale] = useState<boolean>(false);
  const [animBakedResolution, setAnimBakedResolution] = useState<number>(0);
  const [animBaked3DReady, setAnimBaked3DReady] = useState<boolean>(false);
  const [animBaked3DStale, setAnimBaked3DStale] = useState<boolean>(false);
  const [animBaked3DResolution, setAnimBaked3DResolution] = useState<number>(0);
  const [pbrAnimFrames, setPbrAnimFrames] = useState<PbrSnapshotSet[] | null>(null);
  const [animPhase, setAnimPhase] = useState<number>(0);
  const [animFrameCount, setAnimFrameCount] = useState<number>(16);
  const [animPlaybackFps, setAnimPlaybackFps] = useState<number>(16);

  const [seed, setSeed] = useState<number>(() => initialSaved.current?.seed ?? INIT_DIRT_SEED);
  const [seedInput, setSeedInput] = useState<string>(() =>
    String(initialSaved.current?.seed ?? INIT_DIRT_SEED)
  );
  const [liveUpdate, setLiveUpdate] = useState<boolean>(true);
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(true);
  const [isGenerating, setIsGenerating] = useState<boolean>(false);
  const [isExporting, setIsExporting] = useState<boolean>(false);
  const [webglError, setWebglError] = useState<string | null>(null);
  const [canvasKey, setCanvasKey] = useState<number>(0);
  const [exportStatus, setExportStatus] = useState<{ label: string; pct: number } | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);
  const [progressVisible, setProgressVisible] = useState<boolean>(false);
  const [progress, setProgress] = useState<RenderProgress>({
    label: 'Ready',
    pct: 100,
    renderedBlades: 0,
    totalBlades: 0,
  });

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const stageWrapRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<WebGLDirtEngine | null>(null);
  const renderHandleRef = useRef<RenderHandle | null>(null);
  const pbrSnapshotsRef = useRef<PbrSnapshotSet | null>(null);
  const baked2DFramesRef = useRef<HTMLCanvasElement[] | null>(null);
  const pbrAnimFramesRef = useRef<PbrSnapshotSet[] | null>(null);
  const bakeCancelRef = useRef<boolean>(false);
  const exportCancelRef = useRef<boolean>(false);
  const animPhaseRef = useRef<number>(0);
  const splitDragCleanupRef = useRef<(() => void) | null>(null);
  const undoStackRef = useRef<DirtHistoryEntry[]>([]);
  const redoStackRef = useRef<DirtHistoryEntry[]>([]);
  const lastHistoryTagRef = useRef<{ tag: string; ts: number }>({ tag: '', ts: 0 });
  const publishTimerRef = useRef<number | null>(null);

  const latestRef = useRef({
    params,
    activePresetId,
    lockedParams,
    textureStyle,
    resolution,
    seed,
    seedInput,
    tile,
    tileGrid,
    showSeams,
    mapChannel,
    enabledMaps,
    view3D,
    viewBlend,
    compareMode,
    compareChannel,
    splitPos,
    liveUpdate,
    isExporting,
    shortcutsOpen,
    animActive,
    animPlaying,
    animBaking,
    animBakedReady,
    animBakeStale,
    animBaked3DReady,
    animBaked3DStale,
    animFrameCount,
    animPlaybackFps,
  });
  latestRef.current = {
    params,
    activePresetId,
    lockedParams,
    textureStyle,
    resolution,
    seed,
    seedInput,
    tile,
    tileGrid,
    showSeams,
    mapChannel,
    enabledMaps,
    view3D,
    viewBlend,
    compareMode,
    compareChannel,
    splitPos,
    liveUpdate,
    isExporting,
    shortcutsOpen,
    animActive,
    animPlaying,
    animBaking,
    animBakedReady,
    animBakeStale,
    animBaked3DReady,
    animBaked3DStale,
    animFrameCount,
    animPlaybackFps,
  };

  const replacePbrSnapshots = useCallback((next: PbrSnapshotSet | null) => {
    const prev = pbrSnapshotsRef.current;
    if (prev && prev !== next) disposePbrSnapshotSet(prev);
    pbrSnapshotsRef.current = next;
    setPbrSnapshots(next);
  }, []);

  const replacePbrAnimFrames = useCallback((next: PbrSnapshotSet[] | null) => {
    const prev = pbrAnimFramesRef.current;
    if (prev && prev !== next) disposePbrSnapshotList(prev);
    pbrAnimFramesRef.current = next;
    setPbrAnimFrames(next);
  }, []);

  // Persist workspace to localStorage
  useEffect(() => {
    const timer = window.setTimeout(() => {
      try {
        const payload: SavedDirtWorkspace = {
          params,
          seed,
          tile,
          resolution,
          style: textureStyle,
          activePresetId,
          lockedParams: Array.from(lockedParams),
          enabledMaps,
        };
        localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
      } catch {
        // Ignore storage quota errors
      }
    }, 250);
    return () => window.clearTimeout(timer);
  }, [params, seed, tile, resolution, textureStyle, activePresetId, lockedParams, enabledMaps]);

  const captureAndPublishSnapshots = useCallback(
    (immediate = false) => {
      const doCapture = () => {
        const engine = engineRef.current;
        if (!engine) return;
        const st = latestRef.current;
        const snaps = engine.capturePbrMapsFor3D(
          st.textureStyle,
          st.params,
          st.resolution,
          st.seed,
          st.tile,
          {
            tileGrid: st.tileGrid,
            showSeams: st.showSeams,
            mapChannel: st.mapChannel,
            splitChannel: st.compareMode === 'pbr' ? st.compareChannel : null,
            splitPos: st.splitPos,
            anim: { active: st.animActive, phase: animPhaseRef.current },
          },
          st.view3D ? Math.min(1024, Math.max(256, st.resolution)) : 512
        );
        if (snaps) {
          replacePbrSnapshots(snaps);
          publishMaterialSnapshot({
            id: 'dirt',
            maps: snaps,
            style: st.textureStyle,
            resolution: st.resolution,
            tile: st.tile,
            seed: st.seed,
          });
        }
      };

      if (publishTimerRef.current !== null) {
        window.clearTimeout(publishTimerRef.current);
        publishTimerRef.current = null;
      }
      if (immediate) {
        doCapture();
      } else {
        publishTimerRef.current = window.setTimeout(() => {
          publishTimerRef.current = null;
          doCapture();
        }, 120);
      }
    },
    [publishMaterialSnapshot, replacePbrSnapshots]
  );

  const executeRender = useCallback(
    (opts: {
      scope: DirtDirtyScope | 'all';
      style?: TextureStyle;
      params?: DirtParams;
      resolution?: TextureResolution;
      seed?: number;
      tile?: boolean;
      anim?: AnimationRenderState;
    }) => {
      const engine = engineRef.current;
      if (!engine) return;
      const st = latestRef.current;
      const effStyle = opts.style ?? st.textureStyle;
      const effParams = opts.params ?? st.params;
      const effRes = opts.resolution ?? st.resolution;
      const effSeed = opts.seed ?? st.seed;
      const effTile = opts.tile ?? st.tile;

      renderHandleRef.current?.cancel();
      setIsGenerating(true);
      renderHandleRef.current = engine.renderDirty({
        scope: opts.scope,
        style: effStyle,
        params: effParams,
        resolution: effRes,
        seed: effSeed,
        tile: effTile,
        view: {
          tileGrid: st.tileGrid,
          showSeams: st.showSeams,
          mapChannel: st.mapChannel,
          splitChannel: st.compareMode === 'pbr' ? st.compareChannel : null,
          splitPos: st.splitPos,
          anim: opts.anim ?? { active: st.animActive, phase: animPhaseRef.current },
        },
        onProgress: (p) => setProgress(p),
        onComplete: () => {
          setIsGenerating(false);
          const cur = latestRef.current;
          captureAndPublishSnapshots(cur.view3D || cur.viewBlend);
        },
        onCancel: () => setIsGenerating(false),
      });
    },
    [captureAndPublishSnapshots]
  );

  useEffect(() => {
    const active = (isGenerating && resolution > 4096) || isExporting;
    if (active) {
      setProgressVisible(true);
      return;
    }
    const timer = window.setTimeout(() => setProgressVisible(false), 320);
    return () => window.clearTimeout(timer);
  }, [isGenerating, isExporting, resolution]);

  // Initialize WebGL2 Dirt Engine on mount (with context-loss recovery)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    let engine: WebGLDirtEngine | null = null;
    try {
      engine = new WebGLDirtEngine(canvas);
      engineRef.current = engine;
      setWebglError(null);
      executeRender({ scope: 'all' });
    } catch (err) {
      setWebglError(err instanceof Error ? err.message : 'Failed to initialize WebGL2 Dirt Engine.');
      return;
    }

    const onContextLost = (ev: Event) => {
      ev.preventDefault();
      setWebglError('WebGL graphics context was lost. Click Retry Graphics to restore.');
    };
    canvas.addEventListener('webglcontextlost', onContextLost);

    return () => {
      canvas.removeEventListener('webglcontextlost', onContextLost);
      if (publishTimerRef.current !== null) window.clearTimeout(publishTimerRef.current);
      renderHandleRef.current?.cancel();
      splitDragCleanupRef.current?.();
      disposePbrSnapshotSet(pbrSnapshotsRef.current);
      disposePbrSnapshotList(pbrAnimFramesRef.current);
      engine?.dispose();
      engineRef.current = null;
    };
  }, [executeRender, canvasKey]);

  const handleViewportCameraChange = useCallback((cam: ViewportCameraState) => {
    engineRef.current?.setViewportCamera(cam);
  }, []);

  // Re-composite when view-only flags change (channel, grid, seams, split compare)
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine) return;
    const st = latestRef.current;
    if (animPlaying && animBakedReady && !animBakeStale && baked2DFramesRef.current) {
      const frames = baked2DFramesRef.current;
      const idx = Math.floor(animPhaseRef.current * frames.length) % frames.length;
      engine.presentBakedFrame(frames[idx], st.resolution, tileGrid, showSeams);
      return;
    }
    engine.compositeToCanvas({
      tileGrid,
      showSeams,
      mapChannel,
      splitChannel: compareMode === 'pbr' ? compareChannel : null,
      splitPos,
      anim: { active: animActive, phase: animPhaseRef.current },
    });
  }, [tileGrid, showSeams, mapChannel, compareMode, compareChannel, splitPos, animActive, animPlaying, animBakedReady, animBakeStale]);

  // Capture fresh 5-map PBR set when entering 3D or Blend mode
  useEffect(() => {
    if (view3D || viewBlend) {
      captureAndPublishSnapshots(true);
    }
  }, [view3D, viewBlend, captureAndPublishSnapshots]);

  // Animation playback loop
  useEffect(() => {
    if (!animPlaying) return;
    let raf = 0;
    let lastTs = performance.now();
    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - lastTs) / 1000);
      lastTs = now;
      const st = latestRef.current;
      const cyclesPerSec = (st.animPlaybackFps / Math.max(1, st.animFrameCount)) * st.params.animSpeed;
      const nextPhase = (animPhaseRef.current + dt * cyclesPerSec) % 1;
      animPhaseRef.current = nextPhase;
      setAnimPhase(nextPhase);

      if (!st.view3D && !st.viewBlend && baked2DFramesRef.current && baked2DFramesRef.current.length > 0) {
        const frames = baked2DFramesRef.current;
        const idx = Math.floor(nextPhase * frames.length) % frames.length;
        engineRef.current?.presentBakedFrame(frames[idx], st.resolution, st.tileGrid, st.showSeams);
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [animPlaying]);

  const invalidateBakedAnim = useCallback((markStale = true) => {
    if (markStale) {
      setAnimBakeStale(true);
      setAnimBaked3DStale(true);
    }
  }, []);

  // History helpers
  const captureHistoryEntry = useCallback((): DirtHistoryEntry => {
    const st = latestRef.current;
    return {
      params: { ...st.params },
      seed: st.seed,
      tile: st.tile,
      resolution: st.resolution,
      style: st.textureStyle,
    };
  }, []);

  const pushHistory = useCallback(
    (tag: string) => {
      const now = performance.now();
      const prev = lastHistoryTagRef.current;
      if (prev.tag === tag && now - prev.ts < HISTORY_COALESCE_MS) {
        lastHistoryTagRef.current = { tag, ts: now };
        return;
      }
      undoStackRef.current.push(captureHistoryEntry());
      if (undoStackRef.current.length > MAX_HISTORY_ENTRIES) undoStackRef.current.shift();
      redoStackRef.current = [];
      lastHistoryTagRef.current = { tag, ts: now };
      setCanUndo(true);
      setCanRedo(false);
    },
    [captureHistoryEntry]
  );

  const applyHistoryEntry = useCallback(
    (entry: DirtHistoryEntry) => {
      invalidateBakedAnim(true);
      const nextParams = { ...DEFAULT_DIRT_PARAMS, ...entry.params };
      latestRef.current.params = nextParams;
      latestRef.current.textureStyle = entry.style;
      latestRef.current.resolution = entry.resolution;
      latestRef.current.seed = entry.seed;
      latestRef.current.tile = entry.tile;
      setParams(nextParams);
      setTextureStyle(entry.style);
      setResolution(entry.resolution);
      setSeed(entry.seed);
      setSeedInput(String(entry.seed));
      setTile(entry.tile);
      setActivePresetId(null);
      executeRender({
        scope: 'all',
        style: entry.style,
        params: nextParams,
        resolution: entry.resolution,
        seed: entry.seed,
        tile: entry.tile,
      });
    },
    [executeRender, invalidateBakedAnim]
  );

  const handleUndo = useCallback(() => {
    const prev = undoStackRef.current.pop();
    if (!prev) return;
    redoStackRef.current.push(captureHistoryEntry());
    setCanUndo(undoStackRef.current.length > 0);
    setCanRedo(true);
    applyHistoryEntry(prev);
  }, [applyHistoryEntry, captureHistoryEntry]);

  const handleRedo = useCallback(() => {
    const next = redoStackRef.current.pop();
    if (!next) return;
    undoStackRef.current.push(captureHistoryEntry());
    setCanUndo(true);
    setCanRedo(redoStackRef.current.length > 0);
    applyHistoryEntry(next);
  }, [applyHistoryEntry, captureHistoryEntry]);

  const handleChangeParam = useCallback(
    (key: DirtParamKey, value: number) => {
      pushHistory(`param:${key}`);
      invalidateBakedAnim(true);
      const st = latestRef.current;
      let nextParams: DirtParams;
      let scope: DirtDirtyScope = DIRT_SLIDER_BY_KEY[key]?.scope ?? 'terrain';

      if (key === 'timeOfDay') {
        const todOverrides = computeTimeOfDayOverrides(value);
        nextParams = { ...st.params, timeOfDay: value };
        for (const k of TIME_OF_DAY_CONTROLLED_KEYS) {
          if (k in nextParams && !st.lockedParams.has(k as DirtParamKey)) {
            nextParams[k as DirtParamKey] = todOverrides[k];
          }
        }
        scope = 'all-lit';
      } else {
        nextParams = { ...st.params, [key]: value };
      }

      latestRef.current.params = nextParams;
      setParams(nextParams);
      setActivePresetId(null);

      if (st.liveUpdate) {
        executeRender({ scope, params: nextParams });
      }
    },
    [executeRender, invalidateBakedAnim, pushHistory]
  );

  const handleResetParam = useCallback(
    (key: DirtParamKey) => {
      handleChangeParam(key, DEFAULT_DIRT_PARAMS[key]);
    },
    [handleChangeParam]
  );

  const handleResetAll = useCallback(() => {
    pushHistory('resetAll');
    invalidateBakedAnim(true);
    const next = { ...DEFAULT_DIRT_PARAMS };
    latestRef.current.params = next;
    setParams(next);
    setActivePresetId(null);
    executeRender({ scope: 'all', params: next });
  }, [executeRender, invalidateBakedAnim, pushHistory]);

  const handleToggleLockParam = useCallback((key: DirtParamKey) => {
    setLockedParams((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      latestRef.current.lockedParams = next;
      return next;
    });
  }, []);

  const handleUnlockAllParams = useCallback(() => {
    const empty = new Set<DirtParamKey>();
    latestRef.current.lockedParams = empty;
    setLockedParams(empty);
  }, []);

  const handleRandomizeParams = useCallback(() => {
    if (latestRef.current.isExporting) return;
    pushHistory('randomize');
    invalidateBakedAnim(true);
    const st = latestRef.current;
    const next = randomizeParams(st.params, DIRT_SLIDER_SECTIONS, st.textureStyle, st.lockedParams) as DirtParams;
    latestRef.current.params = next;
    setParams(next);
    setActivePresetId(null);
    executeRender({ scope: 'all', params: next });
  }, [executeRender, invalidateBakedAnim, pushHistory]);

  const handleInit = useCallback(() => {
    pushHistory('init');
    invalidateBakedAnim(true);
    setAnimPlaying(false);
    setAnimActive(false);
    setCompareMode('off');
    setView3D(false);
    setViewBlend(false);
    latestRef.current.compareMode = 'off';
    latestRef.current.view3D = false;
    latestRef.current.viewBlend = false;
    const initRes: TextureResolution = 4096;
    const nextParams = buildInitDirtParams();
    latestRef.current.params = nextParams;
    latestRef.current.textureStyle = 'raw';
    latestRef.current.resolution = initRes;
    latestRef.current.seed = INIT_DIRT_SEED;
    latestRef.current.tile = true;
    setParams(nextParams);
    setTextureStyle('raw');
    setResolution(initRes);
    setSeed(INIT_DIRT_SEED);
    setSeedInput(String(INIT_DIRT_SEED));
    setTile(true);
    setActivePresetId(null);
    executeRender({
      scope: 'all',
      style: 'raw',
      params: nextParams,
      resolution: initRes,
      seed: INIT_DIRT_SEED,
      tile: true,
    });
  }, [executeRender, invalidateBakedAnim, pushHistory]);

  // Animation bake & playback handlers
  const handleCancelBake = useCallback(() => {
    bakeCancelRef.current = true;
    setAnimBaking(false);
    setAnimBakeProgress(null);
  }, []);

  const startBakeLoop = useCallback(async (opts: { autoPlay: boolean; target3D: boolean }) => {
    const engine = engineRef.current;
    if (!engine) return;
    const st = latestRef.current;
    bakeCancelRef.current = false;
    setAnimPlaying(false);
    setAnimBaking(true);
    setAnimActive(true);
    setAnimBakeProgress({ frame: 1, totalFrames: st.animFrameCount, pct: 0 });

    if (opts.target3D) {
      const res = await engine.bakePbrAnimationLoop({
        style: st.textureStyle,
        params: st.params,
        resolution: st.resolution,
        frameCount: st.animFrameCount,
        seed: st.seed,
        tile: st.tile,
        tickScope: 'debris',
        restoreView: { tileGrid: st.tileGrid, showSeams: st.showSeams, mapChannel: st.mapChannel },
        onProgress: (p) => setAnimBakeProgress(p),
        isCancelled: () => bakeCancelRef.current,
      });
      setAnimBaking(false);
      setAnimBakeProgress(null);
      if (res && !bakeCancelRef.current) {
        replacePbrAnimFrames(res.frames);
        setAnimBaked3DReady(true);
        setAnimBaked3DStale(false);
        setAnimBaked3DResolution(res.resolution);
        if (opts.autoPlay) setAnimPlaying(true);
      }
    } else {
      const res = await engine.bakeAnimationLoop({
        style: st.textureStyle,
        params: st.params,
        resolution: st.resolution,
        frameCount: st.animFrameCount,
        seed: st.seed,
        tile: st.tile,
        tickScope: 'debris',
        view: { tileGrid: st.tileGrid, showSeams: st.showSeams, mapChannel: st.mapChannel },
        onProgress: (p) => setAnimBakeProgress(p),
        isCancelled: () => bakeCancelRef.current,
      });
      setAnimBaking(false);
      setAnimBakeProgress(null);
      if (res && !bakeCancelRef.current) {
        baked2DFramesRef.current = res.frames;
        setAnimBakedReady(true);
        setAnimBakeStale(false);
        setAnimBakedResolution(res.resolution);
        if (opts.autoPlay) setAnimPlaying(true);
      }
    }
  }, [replacePbrAnimFrames]);

  const handleToggleAnimPlay = useCallback(() => {
    const st = latestRef.current;
    if (st.animBaking) {
      handleCancelBake();
      return;
    }
    if (st.viewBlend) {
      setViewBlend(false);
    }
    if (st.animPlaying) {
      setAnimPlaying(false);
      return;
    }
    const target3D = st.view3D;
    const ready = target3D ? st.animBaked3DReady && !st.animBaked3DStale : st.animBakedReady && !st.animBakeStale;
    if (ready) {
      setAnimActive(true);
      setAnimPlaying(true);
    } else {
      void startBakeLoop({ autoPlay: true, target3D });
    }
  }, [handleCancelBake, startBakeLoop]);

  const handleStepAnimFrame = useCallback(
    (delta: number) => {
      const st = latestRef.current;
      if (st.animBaking) return;
      setAnimPlaying(false);
      setAnimActive(true);
      const count = Math.max(1, st.animFrameCount);
      const curIdx = Math.round(animPhaseRef.current * count) % count;
      const nextIdx = (curIdx + delta + count) % count;
      const nextPhase = nextIdx / count;
      animPhaseRef.current = nextPhase;
      setAnimPhase(nextPhase);
      if (!st.view3D && baked2DFramesRef.current && baked2DFramesRef.current[nextIdx]) {
        engineRef.current?.presentBakedFrame(
          baked2DFramesRef.current[nextIdx],
          st.resolution,
          st.tileGrid,
          st.showSeams
        );
      } else {
        executeRender({ scope: 'debris', anim: { active: true, phase: nextPhase } });
      }
    },
    [executeRender]
  );

  const handleResetAnimPose = useCallback(() => {
    setAnimPlaying(false);
    setAnimActive(false);
    animPhaseRef.current = 0;
    setAnimPhase(0);
    executeRender({ scope: 'debris', anim: { active: false, phase: 0 } });
  }, [executeRender]);

  // Mode toggles (3D | Compare | Blend | Anim)
  const handleToggle3D = useCallback(() => {
    setViewBlend(false);
    latestRef.current.viewBlend = false;
    setCompareMode('off');
    setView3D((v) => {
      const next = !v;
      latestRef.current.view3D = next;
      return next;
    });
  }, []);

  const handleToggleCompare = useCallback(() => {
    setView3D(false);
    setViewBlend(false);
    setCompareMode((cur) => {
      if (cur !== 'off') return 'off';
      if (compareChannel === mapChannel) {
        setCompareChannel(mapChannel === 'albedo' ? 'normal' : 'albedo');
      }
      return 'pbr';
    });
  }, [compareChannel, mapChannel]);

  const handleToggleBlend = useCallback(() => {
    setView3D(false);
    setCompareMode('off');
    setAnimPlaying(false);
    setViewBlend((v) => !v);
  }, []);

  const pinCurrentAsSnapshotA = useCallback(() => {
    const canvas = canvasRef.current;
    const engine = engineRef.current;
    if (!canvas) return;
    const st = latestRef.current;
    // Composite clean unsplit frame before capturing Snapshot A so PBR split doesn't bisect A
    if (engine && st.resolution <= 4096 && st.compareMode === 'pbr') {
      engine.compositeToCanvas({
        tileGrid: st.tileGrid,
        showSeams: st.showSeams,
        mapChannel: st.mapChannel,
        splitChannel: null,
        splitPos: 0.5,
        anim: { active: st.animActive, phase: animPhaseRef.current },
      });
    }
    const styleInfo = TEXTURE_STYLE_BY_KEY[st.textureStyle];
    const chInfo = PBR_MAP_CHANNEL_BY_ID[st.mapChannel];
    try {
      setSnapshotA({
        dataUrl: canvas.toDataURL('image/png'),
        label: `${styleInfo.shortLabel} · ${formatResolutionLabel(st.resolution)} · ${chInfo.shortLabel}`,
      });
    } catch {
      // Ignore readback errors
    }
  }, []);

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
    const pid = e.pointerId;
    try {
      target.setPointerCapture(pid);
    } catch {
      // Ignore
    }
    const updateFromX = (clientX: number) => {
      const rect = stageWrapRef.current?.getBoundingClientRect();
      if (!rect || rect.width <= 0) return;
      setSplitPos(Math.max(0.02, Math.min(0.98, (clientX - rect.left) / rect.width)));
    };
    updateFromX(e.clientX);
    const onMove = (ev: PointerEvent) => {
      if (ev.pointerId === pid) updateFromX(ev.clientX);
    };
    const cleanup = () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
      splitDragCleanupRef.current = null;
    };
    const onUp = (ev: PointerEvent) => {
      if (ev.pointerId === pid) cleanup();
    };
    splitDragCleanupRef.current = cleanup;
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
  }, []);

  // Preset handlers
  const handleSelectPreset = useCallback(
    (preset: UserPreset<DirtParams>) => {
      pushHistory('preset');
      invalidateBakedAnim(true);
      const nextParams = { ...DEFAULT_DIRT_PARAMS, ...preset.params };
      const nextStyle = migrateLegacyStyle(preset.style);
      const nextRes = clampResolution(preset.resolution);
      latestRef.current.params = nextParams;
      latestRef.current.textureStyle = nextStyle;
      latestRef.current.resolution = nextRes;
      latestRef.current.seed = preset.seed;
      latestRef.current.tile = preset.tile;
      setParams(nextParams);
      setTextureStyle(nextStyle);
      setResolution(nextRes);
      setSeed(preset.seed);
      setSeedInput(String(preset.seed));
      setTile(preset.tile);
      setActivePresetId(preset.id);
      executeRender({
        scope: 'all',
        style: nextStyle,
        params: nextParams,
        resolution: nextRes,
        seed: preset.seed,
        tile: preset.tile,
      });
    },
    [executeRender, invalidateBakedAnim, pushHistory]
  );

  const handleSavePreset = useCallback((name: string, favorite: boolean, thumbnail: string) => {
    const st = latestRef.current;
    const created: UserPreset<DirtParams> = {
      id: `dirt_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      tabId: 'dirt',
      name,
      favorite,
      thumbnail,
      params: { ...st.params },
      seed: st.seed,
      tile: st.tile,
      resolution: st.resolution,
      style: st.textureStyle,
      createdAt: Date.now(),
    };
    setPresets((prev) => {
      const next = sortUserPresets([created, ...prev]);
      saveAllUserPresetsForTab('dirt', next);
      return next;
    });
    setActivePresetId(created.id);
  }, []);

  const handleImportPresetsJson = useCallback((jsonText: string) => {
    try {
      const existing = new Set(presets.map((p) => p.id));
      const { imported } = parseImportedPresetsJson<DirtParams>(
        jsonText,
        'dirt',
        existing,
        DEFAULT_DIRT_PARAMS
      );
      if (imported.length === 0) {
        return { importedCount: 0, error: 'No valid dirt presets found in file.' };
      }
      setPresets((prev) => {
        const next = sortUserPresets([...imported, ...prev]);
        saveAllUserPresetsForTab('dirt', next);
        return next;
      });
      return { importedCount: imported.length };
    } catch (err) {
      return {
        importedCount: 0,
        error: err instanceof Error ? err.message : 'Failed to parse JSON.',
      };
    }
  }, [presets]);

  // Export handlers (Single map, Packed ORM, Flipbook, Multi-Res ZIP)
  const triggerBlobDownload = (blob: Blob, filename: string) => {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  };

  const handleDownloadActive = useCallback(async (formatOptions: ExportFormatOptions) => {
    const engine = engineRef.current;
    if (!engine) return;
    const st = latestRef.current;
    exportCancelRef.current = false;
    setIsExporting(true);
    setExportStatus({ label: `Exporting Dirt ${PBR_MAP_CHANNEL_BY_ID[st.mapChannel].label}…`, pct: 5 });
    try {
      const blob = await engine.exportMapBlob(st.mapChannel, st.resolution, {
        style: st.textureStyle,
        params: st.params,
        seed: st.seed,
        tile: st.tile,
        formatOptions,
        onProgress: (pct) => setExportStatus({ label: `Exporting Dirt ${PBR_MAP_CHANNEL_BY_ID[st.mapChannel].label}…`, pct }),
        isCancelled: () => exportCancelRef.current,
      });
      if (blob && !exportCancelRef.current) {
        const ext = getExportExtension(formatOptions.format, false);
        triggerBlobDownload(
          blob,
          `dirt-${st.textureStyle}-${formatResolutionLabel(st.resolution)}-${PBR_MAP_CHANNEL_BY_ID[st.mapChannel].fileSuffix}.${ext}`
        );
      }
    } catch (err) {
      setExportError(err instanceof Error ? err.message : 'Export failed.');
    } finally {
      setIsExporting(false);
      setExportStatus(null);
      executeRender({ scope: 'all' });
    }
  }, [executeRender]);

  const handleDownloadPacked = useCallback(async (formatOptions: ExportFormatOptions) => {
    const engine = engineRef.current;
    if (!engine || formatOptions.channelPack === 'none') return;
    const st = latestRef.current;
    exportCancelRef.current = false;
    setIsExporting(true);
    const packInfo = CHANNEL_PACK_BY_ID[formatOptions.channelPack];
    setExportStatus({ label: `Exporting Dirt ${packInfo.label}…`, pct: 5 });
    try {
      const blob = await engine.exportMapBlob('packed', st.resolution, {
        style: st.textureStyle,
        params: st.params,
        seed: st.seed,
        tile: st.tile,
        formatOptions,
        onProgress: (pct) => setExportStatus({ label: `Exporting Dirt ${packInfo.label}…`, pct }),
        isCancelled: () => exportCancelRef.current,
      });
      if (blob && !exportCancelRef.current) {
        const ext = getExportExtension(formatOptions.format, packInfo.needsAlpha);
        triggerBlobDownload(
          blob,
          `dirt-${st.textureStyle}-${formatResolutionLabel(st.resolution)}-${packInfo.fileSuffix}.${ext}`
        );
      }
    } catch (err) {
      setExportError(err instanceof Error ? err.message : 'Packed export failed.');
    } finally {
      setIsExporting(false);
      setExportStatus(null);
      executeRender({ scope: 'all' });
    }
  }, [executeRender]);

  const handleDownloadFlipbook = useCallback(
    async (frameCount: number, _fps: number, formatOptions: ExportFormatOptions) => {
      const engine = engineRef.current;
      if (!engine) return;
      const st = latestRef.current;
      exportCancelRef.current = false;
      setIsExporting(true);
      setExportStatus({ label: 'Baking Dirt Flipbook…', pct: 5 });
      try {
        const flipRes = Math.min(1024, st.resolution) as TextureResolution;
        const baked = await engine.bakeAnimationLoop({
          style: st.textureStyle,
          params: st.params,
          resolution: flipRes,
          frameCount,
          seed: st.seed,
          tile: st.tile,
          tickScope: 'debris',
          view: { tileGrid: 1, showSeams: false, mapChannel: st.mapChannel },
          onProgress: (p) => setExportStatus({ label: `Baking frame ${p.frame}/${p.totalFrames}…`, pct: p.pct }),
          isCancelled: () => exportCancelRef.current,
        });
        if (baked && !exportCancelRef.current) {
          const grid = computeFlipbookGrid(frameCount);
          const assembler = new FlipbookSheetAssembler(
            baked.resolution,
            frameCount,
            st.resolution <= 256
          );
          for (let idx = 0; idx < baked.frames.length; idx++) {
            const col = idx % assembler.layout.cols;
            const row = Math.floor(idx / assembler.layout.cols);
            assembler.ctx.drawImage(
              baked.frames[idx],
              col * assembler.layout.frameSize,
              row * assembler.layout.frameSize,
              assembler.layout.frameSize,
              assembler.layout.frameSize
            );
            baked.frames[idx].width = 0;
            baked.frames[idx].height = 0;
          }
          const mime =
            formatOptions.format === 'webp'
              ? 'image/webp'
              : formatOptions.format === 'jpeg'
                ? 'image/jpeg'
                : 'image/png';
          const ext =
            formatOptions.format === 'webp'
              ? 'webp'
              : formatOptions.format === 'jpeg'
                ? 'jpg'
                : 'png';
          const blob =
            mime === 'image/png'
              ? await assembler.toPngBlob()
              : await new Promise<Blob | null>((resolve) =>
                  assembler.canvas.toBlob((b) => resolve(b), mime, formatOptions.quality)
                );
          if (blob) {
            triggerBlobDownload(
              blob,
              `dirt-${st.textureStyle}-flipbook-${grid.cols}x${grid.rows}-${st.mapChannel}.${ext}`
            );
          }
          assembler.dispose();
        }
      } catch (err) {
        setExportError(err instanceof Error ? err.message : 'Flipbook export failed.');
      } finally {
        setIsExporting(false);
        setExportStatus(null);
        executeRender({ scope: 'all' });
      }
    },
    [executeRender]
  );

  const handleDownloadZip = useCallback(
    async (
      targets: BatchExportTarget[],
      channels: PbrMapChannel[],
      animation: AnimationExportOptions,
      formatOptions: ExportFormatOptions
    ) => {
      const engine = engineRef.current;
      if (!engine) return;
      const st = latestRef.current;
      exportCancelRef.current = false;
      setIsExporting(true);
      setExportStatus({ label: 'Building Dirt ZIP…', pct: 2 });

      const entries: ZipEntryInput[] = [];
      const packInfo = CHANNEL_PACK_BY_ID[formatOptions.channelPack];
      const includePacked = formatOptions.channelPack !== 'none';
      const totalSteps =
        targets.length * (channels.length + (includePacked ? 1 : 0)) +
        (animation.enabled ? 1 : 0);
      let doneSteps = 0;

      try {
        for (let tIdx = 0; tIdx < targets.length; tIdx++) {
          const target = targets[tIdx];
          const folder = formatExportFolderName(tIdx, st.textureStyle, target.resolution);
          const mapKeys: ExportMapKey[] = [...channels, ...(includePacked ? (['packed'] as const) : [])];
          for (const key of mapKeys) {
            if (exportCancelRef.current) return;
            const suffix =
              key === 'packed' ? packInfo.fileSuffix : PBR_MAP_CHANNEL_BY_ID[key].fileSuffix;
            const ext = getExportExtension(
              formatOptions.format,
              key === 'packed' ? packInfo.needsAlpha : false
            );
            setExportStatus({
              label: `Rendering ${folder}/${suffix}…`,
              pct: Math.round((doneSteps / Math.max(1, totalSteps)) * 95),
            });
            const blob = await engine.exportMapBlob(key, target.resolution, {
              style: st.textureStyle,
              params: st.params,
              seed: st.seed,
              tile: st.tile,
              formatOptions,
              isCancelled: () => exportCancelRef.current,
            });
            if (blob) {
              entries.push({
                name: `${folder}/dirt_${suffix}.${ext}`,
                data: new Uint8Array(await blob.arrayBuffer()),
              });
            }
            doneSteps++;
          }
        }

        if (animation.enabled && !exportCancelRef.current) {
          const animRes = Math.min(1024, st.resolution) as TextureResolution;
          const animFolder = formatExportFolderName(0, st.textureStyle, animRes);
          const baked = await engine.bakeAnimationLoop({
            style: st.textureStyle,
            params: st.params,
            resolution: animRes,
            frameCount: animation.frameCount,
            seed: st.seed,
            tile: st.tile,
            tickScope: 'debris',
            view: { tileGrid: 1, showSeams: false, mapChannel: 'albedo' },
            isCancelled: () => exportCancelRef.current,
          });
          if (baked) {
            if (animation.format === 'flipbook' || animation.format === 'both') {
              const grid = computeFlipbookGrid(animation.frameCount);
              const assembler = new FlipbookSheetAssembler(
                baked.resolution,
                animation.frameCount,
                st.resolution <= 256
              );
              for (let idx = 0; idx < baked.frames.length; idx++) {
                const col = idx % assembler.layout.cols;
                const row = Math.floor(idx / assembler.layout.cols);
                assembler.ctx.drawImage(
                  baked.frames[idx],
                  col * assembler.layout.frameSize,
                  row * assembler.layout.frameSize,
                  assembler.layout.frameSize,
                  assembler.layout.frameSize
                );
              }
              const fbBlob = await assembler.toPngBlob();
              if (fbBlob) {
                entries.push({
                  name: formatFlipbookPath({
                    tierFolder: animFolder,
                    assetPrefix: 'dirt',
                    channel: 'albedo',
                    includeChannelSuffix: false,
                    cols: grid.cols,
                    rows: grid.rows,
                    ext: 'png',
                  }),
                  data: new Uint8Array(await fbBlob.arrayBuffer()),
                });
              }
              assembler.dispose();
            }
            if (animation.format === 'sequence' || animation.format === 'both') {
              for (let i = 0; i < baked.frames.length; i++) {
                const frameBlob = await new Promise<Blob | null>((r) =>
                  baked.frames[i].toBlob((b) => r(b), 'image/png')
                );
                if (frameBlob) {
                  entries.push({
                    name: formatSequenceFramePath({
                      tierFolder: animFolder,
                      assetPrefix: 'dirt',
                      channel: 'albedo',
                      includeChannelSubfolder: false,
                      frameIndex: i,
                      totalFrames: baked.frames.length,
                      ext: 'png',
                    }),
                    data: new Uint8Array(await frameBlob.arrayBuffer()),
                  });
                }
              }
            }
            for (const f of baked.frames) {
              f.width = 0;
              f.height = 0;
            }
          }
        }

        if (entries.length > 0 && !exportCancelRef.current) {
          entries.push({
            name: 'manifest.json',
            data: new TextEncoder().encode(
              JSON.stringify(
                {
                  generator: 'Texture Generator',
                  material: 'dirt',
                  version: APP_VERSION,
                  seed: st.seed,
                  tileable: st.tile,
                  params: st.params,
                },
                null,
                2
              )
            ),
          });
          const zipBlob = createZipBlob(entries);
          triggerBlobDownload(zipBlob, `dirt-pbr-pack-seed${st.seed}.zip`);
        }
      } catch (err) {
        setExportError(err instanceof Error ? err.message : 'ZIP export failed.');
      } finally {
        setIsExporting(false);
        setExportStatus(null);
        executeRender({ scope: 'all' });
      }
    },
    [executeRender]
  );

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target) {
        const tag = target.tagName;
        if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target.isContentEditable) {
          return;
        }
      }
      const mod = e.metaKey || e.ctrlKey;
      const lower = e.key.toLowerCase();
      if (mod && !e.altKey) {
        if (lower === 'z') {
          e.preventDefault();
          if (e.shiftKey) handleRedo();
          else handleUndo();
          return;
        }
        if (lower === 'y' && !e.shiftKey) {
          e.preventDefault();
          handleRedo();
          return;
        }
        return;
      }
      if (e.altKey) return;
      if (e.key === '?' || (e.shiftKey && e.key === '/')) {
        e.preventDefault();
        setShortcutsOpen((v) => !v);
        return;
      }
      if (e.key === 'Escape') {
        if (latestRef.current.shortcutsOpen) setShortcutsOpen(false);
        else if (latestRef.current.viewBlend) setViewBlend(false);
        else if (latestRef.current.view3D) setView3D(false);
        else if (latestRef.current.compareMode !== 'off') setCompareMode('off');
        return;
      }
      if (latestRef.current.shortcutsOpen) return;
      if (document.querySelector('[role="dialog"], [role="menu"], [role="listbox"]')) return;

      if (e.key === 'Tab') {
        e.preventDefault();
        handleToggle3D();
        return;
      }
      if (e.shiftKey) return;

      if (e.key >= '1' && e.key <= '5') {
        const ch = PBR_MAP_CHANNELS[Number(e.key) - 1];
        if (ch) {
          e.preventDefault();
          setView3D(false);
          setViewBlend(false);
          setMapChannel(ch.id);
        }
        return;
      }
      if (e.key === ' ') {
        e.preventDefault();
        handleToggleAnimPlay();
      } else if (e.key === '[') {
        e.preventDefault();
        handleStepAnimFrame(-1);
      } else if (e.key === ']') {
        e.preventDefault();
        handleStepAnimFrame(1);
      } else if (lower === 'c') {
        e.preventDefault();
        handleToggleCompare();
      } else if (lower === 'm') {
        e.preventDefault();
        handleToggleBlend();
      } else if (lower === 't') {
        e.preventDefault();
        pushHistory('tile');
        const nextTile = !latestRef.current.tile;
        latestRef.current.tile = nextTile;
        setTile(nextTile);
        executeRender({ scope: 'all', tile: nextTile });
      } else if (lower === 'g') {
        e.preventDefault();
        setTileGrid((g) => (g === 4 ? 1 : ((g + 1) as TileGridSize)));
      } else if (lower === 'r') {
        e.preventDefault();
        handleRandomizeParams();
      } else if (lower === 's') {
        e.preventDefault();
        pushHistory('seed');
        const nextSeed = Math.floor(1 + Math.random() * 9999998);
        latestRef.current.seed = nextSeed;
        setSeed(nextSeed);
        setSeedInput(String(nextSeed));
        executeRender({ scope: 'all', seed: nextSeed });
      } else if (lower === 'b') {
        e.preventDefault();
        setSidebarOpen((v) => !v);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    executeRender,
    handleRandomizeParams,
    handleRedo,
    handleStepAnimFrame,
    handleToggle3D,
    handleToggleAnimPlay,
    handleToggleBlend,
    handleToggleCompare,
    handleUndo,
    pushHistory,
  ]);

  const toolbarState: GrassToolbarState = {
    assetPrefix: 'dirt',
    initTooltip: 'Initialize clean starting point: 4K Raw rich loam dirt, 12:00 noon, seamless tileable',
    sidebarOpen,
    canUndo,
    canRedo,
    lockedCount: lockedParams.size,
    textureStyle,
    resolution,
    tile,
    tileGrid,
    showSeams,
    seedInput,
    mapChannel,
    enabledMaps,
    isGenerating,
    isExporting,
    animFrameCount,
    animFps: animPlaybackFps,
    animActive,
    onToggleSidebar: () => setSidebarOpen((v) => !v),
    onUndo: handleUndo,
    onRedo: handleRedo,
    onRandomizeParams: handleRandomizeParams,
    onOpenShortcuts: () => setShortcutsOpen(true),
    onSelectStyle: (st) => {
      pushHistory('style');
      invalidateBakedAnim(true);
      latestRef.current.textureStyle = st;
      setTextureStyle(st);
      executeRender({ scope: 'all', style: st });
    },
    onSelectResolution: (res) => {
      pushHistory('resolution');
      invalidateBakedAnim(true);
      latestRef.current.resolution = res;
      setResolution(res);
      executeRender({ scope: 'all', resolution: res });
    },
    onToggleTile: () => {
      pushHistory('tile');
      invalidateBakedAnim(true);
      const next = !latestRef.current.tile;
      latestRef.current.tile = next;
      setTile(next);
      executeRender({ scope: 'all', tile: next });
    },
    onCycleTileGrid: () => setTileGrid((g) => (g === 4 ? 1 : ((g + 1) as TileGridSize))),
    onToggleSeams: (v) => setShowSeams(v),
    onChangeSeedInput: (v) => setSeedInput(v),
    onCommitSeed: () => {
      const n = Math.max(1, Math.min(9999999, Math.round(Number(seedInput) || INIT_DIRT_SEED)));
      if (n !== latestRef.current.seed) {
        pushHistory('seed');
        invalidateBakedAnim(true);
        latestRef.current.seed = n;
        setSeed(n);
        setSeedInput(String(n));
        executeRender({ scope: 'all', seed: n });
      }
    },
    onNewSeed: () => {
      pushHistory('seed');
      invalidateBakedAnim(true);
      const n = Math.floor(1 + Math.random() * 9999998);
      latestRef.current.seed = n;
      setSeed(n);
      setSeedInput(String(n));
      executeRender({ scope: 'all', seed: n });
    },
    onInit: handleInit,
    onGenerate: () => executeRender({ scope: 'all' }),
    onStop: () => {
      renderHandleRef.current?.cancel();
      setIsGenerating(false);
    },
    onDownload: handleDownloadActive,
    onDownloadPacked: handleDownloadPacked,
    onDownloadFlipbook: handleDownloadFlipbook,
    onDownloadZip: handleDownloadZip,
    onCancelExport: () => {
      exportCancelRef.current = true;
    },
  };

  const activeBakedReady = view3D ? animBaked3DReady : animBakedReady;
  const activeBakeStale = view3D ? animBaked3DStale : animBakeStale;
  const activeBakedResolution = view3D ? animBaked3DResolution : animBakedResolution;
  const active3DAnimCount = pbrAnimFrames?.length ?? animFrameCount;
  const active3DAnimFrameIdx =
    Math.floor((((animPhase % 1) + 1) % 1) * active3DAnimCount) % Math.max(1, active3DAnimCount);

  const sidebarAnimControls = useMemo(
    () => ({
      active: animActive,
      playing: animPlaying,
      baking: animBaking,
      bakeProgress: animBakeProgress,
      bakedReady: activeBakedReady,
      bakeStale: activeBakeStale,
      bakedResolution: activeBakedResolution,
      workspaceResolution: resolution,
      phase: animPhase,
      frameCount: animFrameCount,
      playbackFps: animPlaybackFps,
      onTogglePlay: handleToggleAnimPlay,
      onBakeLoop: () => void startBakeLoop({ autoPlay: false, target3D: view3D }),
      onCancelBake: handleCancelBake,
      onScrubPhase: (p: number) => {
        setAnimPlaying(false);
        setAnimActive(true);
        animPhaseRef.current = p;
        setAnimPhase(p);
        if (!view3D && baked2DFramesRef.current && baked2DFramesRef.current.length > 0) {
          const idx = Math.floor(p * baked2DFramesRef.current.length) % baked2DFramesRef.current.length;
          engineRef.current?.presentBakedFrame(baked2DFramesRef.current[idx], resolution, tileGrid, showSeams);
        } else {
          executeRender({ scope: 'debris', anim: { active: true, phase: p } });
        }
      },
      onStepFrame: handleStepAnimFrame,
      onChangeFrameCount: (cnt: number) => {
        invalidateBakedAnim(true);
        setAnimFrameCount(cnt);
      },
      onChangePlaybackFps: (fps: number) => setAnimPlaybackFps(fps),
      onResetPose: handleResetAnimPose,
    }),
    [
      animActive,
      animPlaying,
      animBaking,
      animBakeProgress,
      activeBakedReady,
      activeBakeStale,
      activeBakedResolution,
      resolution,
      animPhase,
      animFrameCount,
      animPlaybackFps,
      handleToggleAnimPlay,
      startBakeLoop,
      view3D,
      handleCancelBake,
      tileGrid,
      showSeams,
      executeRender,
      handleStepAnimFrame,
      invalidateBakedAnim,
      handleResetAnimPose,
    ]
  );

  const animTransportBar = (
    <div
      data-no-pan="true"
      className="pointer-events-auto flex items-center gap-1.5 rounded-[9px] border border-[#223028] bg-[#0e1411]/92 px-2.5 py-1.5 shadow-[0_12px_32px_rgba(0,0,0,0.65)] backdrop-blur-md"
    >
      {animBaking ? (
        <>
          <span className="whitespace-nowrap text-[11px] font-medium text-[#e3ebe5]">
            Baking{' '}
            <span className="font-mono tabular-nums text-[#82d474]">
              {animBakeProgress?.frame ?? 1}/{animBakeProgress?.totalFrames ?? animFrameCount}
            </span>
          </span>
          <div className="h-1.5 w-24 overflow-hidden rounded-full bg-white/12">
            <div
              className="h-full rounded-full bg-gradient-to-r from-[#4b8f40] to-[#82d474]"
              style={{ width: `${animBakeProgress?.pct ?? 4}%` }}
            />
          </div>
          <button
            type="button"
            onClick={handleCancelBake}
            className="inline-flex h-6 cursor-pointer items-center gap-1 rounded-[5px] border border-[#e05d5d]/50 bg-[#e05d5d]/16 px-2 text-[11px] font-medium text-[#f08787]"
          >
            <Square className="h-2.5 w-2.5 fill-current" />
            <span>Cancel</span>
          </button>
        </>
      ) : (
        <>
          <button
            type="button"
            onClick={handleToggleAnimPlay}
            className="inline-flex h-6 cursor-pointer items-center gap-1 rounded-[5px] bg-[#66b858] px-2 text-[11px] font-semibold text-[#081207]"
          >
            {animPlaying ? <Pause className="h-3 w-3 fill-current" /> : <Play className="h-3 w-3 fill-current" />}
            <span>{animPlaying ? 'Pause' : 'Play'}</span>
          </button>
          <button
            type="button"
            onClick={() => handleStepAnimFrame(-1)}
            className="inline-flex h-6 w-6 cursor-pointer items-center justify-center rounded-[5px] border border-[#223028] bg-[#131917] text-[#9cb0a3] hover:text-[#e3ebe5]"
          >
            <ChevronLeft className="h-3.5 w-3.5" />
          </button>
          <span className="font-mono text-[10.5px] tabular-nums text-[#82d474]">
            {formatFrameIndex(
              Math.floor((((animPhase % 1) + 1) % 1) * animFrameCount),
              animFrameCount
            )}
            /{animFrameCount}
          </span>
          <button
            type="button"
            onClick={() => handleStepAnimFrame(1)}
            className="inline-flex h-6 w-6 cursor-pointer items-center justify-center rounded-[5px] border border-[#223028] bg-[#131917] text-[#9cb0a3] hover:text-[#e3ebe5]"
          >
            <ChevronRight className="h-3.5 w-3.5" />
          </button>
          {activeBakeStale && (
            <button
              type="button"
              onClick={() => void startBakeLoop({ autoPlay: animPlaying, target3D: view3D })}
              className="inline-flex h-6 cursor-pointer items-center gap-1 rounded-[5px] border border-[#d8b765]/45 bg-[#d8b765]/12 px-1.5 text-[10.5px] text-[#e6c97a]"
            >
              <RefreshCw className="h-3 w-3" />
              <span>Re-bake</span>
            </button>
          )}
          <button
            type="button"
            onClick={handleResetAnimPose}
            className="inline-flex h-6 w-6 cursor-pointer items-center justify-center rounded-[5px] border border-[#223028] bg-[#131917] text-[#8a9b90] hover:text-[#e3ebe5]"
            title="Exit animation pose"
          >
            <RotateCcw className="h-3 w-3" />
          </button>
        </>
      )}
    </div>
  );

  const isCrispPixels = resolution <= 256;

  return (
    <>
      {renderToolbar(toolbarState)}

      <div className="relative flex min-h-0 flex-1 flex-col-reverse overflow-hidden md:flex-row">
        <StudioSidebar<DirtParamKey>
          open={sidebarOpen}
          onClose={() => setSidebarOpen(false)}
          textureStyle={textureStyle}
          params={params}
          sections={DIRT_SLIDER_SECTIONS}
          defaultParams={DEFAULT_DIRT_PARAMS}
          presets={presets}
          builtInPresets={DIRT_BUILT_IN_PRESETS}
          activePresetId={activePresetId}
          lockedParams={lockedParams}
          liveUpdate={liveUpdate}
          animationControls={sidebarAnimControls}
          onToggleLiveUpdate={setLiveUpdate}
          onToggleLockParam={handleToggleLockParam}
          onUnlockAllParams={handleUnlockAllParams}
          onSelectPreset={handleSelectPreset}
          onToggleFavoritePreset={(id) => {
            setPresets((prev) => {
              const next = sortUserPresets(
                prev.map((p) => (p.id === id ? { ...p, favorite: !p.favorite } : p))
              );
              saveAllUserPresetsForTab('dirt', next);
              return next;
            });
          }}
          onDeletePreset={(id) => {
            setPresets((prev) => {
              const next = prev.filter((p) => p.id !== id);
              saveAllUserPresetsForTab('dirt', next);
              return next;
            });
            if (activePresetId === id) setActivePresetId(null);
          }}
          onRenamePreset={(id, nextName) => {
            setPresets((prev) => {
              const next = prev.map((p) => (p.id === id ? { ...p, name: nextName } : p));
              saveAllUserPresetsForTab('dirt', next);
              return next;
            });
          }}
          onOverwritePreset={(id, thumbnail) => {
            const st = latestRef.current;
            setPresets((prev) => {
              const next = prev.map((p) =>
                p.id === id
                  ? {
                      ...p,
                      thumbnail,
                      params: { ...st.params },
                      seed: st.seed,
                      tile: st.tile,
                      resolution: st.resolution,
                      style: st.textureStyle,
                    }
                  : p
              );
              saveAllUserPresetsForTab('dirt', next);
              return next;
            });
          }}
          onDuplicatePreset={(preset) => {
            const copy: UserPreset<DirtParams> = {
              ...preset,
              id: `dirt_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
              name: `${preset.name} Copy`.slice(0, 36),
              builtIn: false,
              swatchColors: undefined,
              createdAt: Date.now(),
            };
            setPresets((prev) => {
              const next = sortUserPresets([copy, ...prev]);
              saveAllUserPresetsForTab('dirt', next);
              return next;
            });
            setActivePresetId(copy.id);
          }}
          onExportPresetsJson={() => {
            const json = exportPresetsToJson(presets);
            triggerBlobDownload(
              new Blob([json], { type: 'application/json' }),
              'dirt-presets.json'
            );
          }}
          onImportPresetsJson={handleImportPresetsJson}
          onRequestThumbnail={() =>
            captureCanvasThumbnail(canvasRef.current, 128, resolution <= 256)
          }
          onSavePreset={handleSavePreset}
          onChangeParam={handleChangeParam}
          onResetParam={handleResetParam}
          onResetAll={handleResetAll}
        />

        <ZoomableCanvasViewport
          textureResolution={resolution}
          hideZoomHud={view3D || viewBlend}
          hasBottomHud={
            !view3D && !viewBlend && (compareMode !== 'off' || animActive || animBaking || animBakedReady)
          }
          hardwareCameraMode={resolution > 4096}
          onCameraChange={handleViewportCameraChange}
          stageOverlaySlot={
            <div
              ref={stageWrapRef}
              className="relative h-full w-full rounded border border-white/10 shadow-[0_22px_60px_rgba(0,0,0,0.72)]"
            >
              {/* Pinned A/B Snapshot Left Overlay */}
              {!view3D && !viewBlend && compareMode === 'snapshot' && snapshotA && (
                <img
                  src={snapshotA.dataUrl}
                  alt="Pinned reference A"
                  draggable={false}
                  className={[
                    'pointer-events-none absolute inset-0 h-full w-full rounded object-fill select-none',
                    isCrispPixels ? '[image-rendering:pixelated]' : '',
                  ].join(' ')}
                  style={{
                    clipPath: `inset(0 ${(1 - splitPos) * 100}% 0 0)`,
                  }}
                />
              )}

              {/* Disabled Map Diagonal Red Cross Overlay */}
              {!view3D && !viewBlend && compareMode === 'off' && !enabledMaps[mapChannel] && (
                <div
                  className="pointer-events-none absolute inset-0 z-12 overflow-hidden rounded bg-[#160606]/36"
                  aria-label={`${PBR_MAP_CHANNEL_BY_ID[mapChannel].label} map disabled`}
                >
                  <svg
                    viewBox="0 0 100 100"
                    preserveAspectRatio="none"
                    className="h-full w-full drop-shadow-[0_0_8px_rgba(239,68,68,0.55)]"
                  >
                    <line x1="0" y1="0" x2="100" y2="100" stroke="#ef4444" strokeWidth="3.5" strokeOpacity="0.9" vectorEffect="non-scaling-stroke" />
                    <line x1="100" y1="0" x2="0" y2="100" stroke="#ef4444" strokeWidth="3.5" strokeOpacity="0.9" vectorEffect="non-scaling-stroke" />
                  </svg>
                </div>
              )}

              {!view3D && !viewBlend && compareMode === 'pbr' && !enabledMaps[mapChannel] && (
                <div
                  className="pointer-events-none absolute inset-0 z-12 overflow-hidden rounded bg-[#160606]/36"
                  style={{ clipPath: `inset(0 ${(1 - splitPos) * 100}% 0 0)` }}
                  aria-label={`${PBR_MAP_CHANNEL_BY_ID[mapChannel].label} map disabled`}
                >
                  <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="h-full w-full drop-shadow-[0_0_8px_rgba(239,68,68,0.55)]">
                    <line x1="0" y1="0" x2="100" y2="100" stroke="#ef4444" strokeWidth="3.5" strokeOpacity="0.9" vectorEffect="non-scaling-stroke" />
                    <line x1="100" y1="0" x2="0" y2="100" stroke="#ef4444" strokeWidth="3.5" strokeOpacity="0.9" vectorEffect="non-scaling-stroke" />
                  </svg>
                </div>
              )}

              {!view3D &&
                !viewBlend &&
                ((compareMode === 'pbr' && !enabledMaps[compareChannel]) ||
                  (compareMode === 'snapshot' && !enabledMaps[mapChannel])) && (
                  <div
                    className="pointer-events-none absolute inset-0 z-12 overflow-hidden rounded bg-[#160606]/36"
                    style={{ clipPath: `inset(0 0 0 ${splitPos * 100}%)` }}
                    aria-label="Compared map disabled"
                  >
                    <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="h-full w-full drop-shadow-[0_0_8px_rgba(239,68,68,0.55)]">
                      <line x1="0" y1="0" x2="100" y2="100" stroke="#ef4444" strokeWidth="3.5" strokeOpacity="0.9" vectorEffect="non-scaling-stroke" />
                      <line x1="100" y1="0" x2="0" y2="100" stroke="#ef4444" strokeWidth="3.5" strokeOpacity="0.9" vectorEffect="non-scaling-stroke" />
                    </svg>
                  </div>
                )}

              {/* Interactive Split-Screen Wipe Divider & Side Labels */}
              {!view3D && !viewBlend && compareMode !== 'off' && (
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
                    className="pointer-events-auto group absolute inset-y-0 z-20 flex w-7 -translate-x-1/2 cursor-ew-resize touch-none items-center justify-center outline-none"
                  >
                    <div className="h-full w-[1.5px] bg-[#82d474]/90 shadow-[0_0_8px_rgba(0,0,0,0.95)]" />
                    <div className="absolute flex h-7 w-5 items-center justify-center rounded-md border border-[#82d474]/80 bg-[#0d1410]/95 text-[#92e084] shadow-[0_4px_14px_rgba(0,0,0,0.75)] transition group-hover:scale-110">
                      <GripVertical className="h-3.5 w-3.5" />
                    </div>
                  </div>
                </>
              )}

              {webglError && (
                <div className="pointer-events-auto absolute inset-0 flex flex-col items-center justify-center gap-3 rounded border border-[#2d3e34] bg-[#0d1110]/95 p-6 text-center text-xs text-[#f08a8a]">
                  <span className="max-w-md leading-relaxed">{webglError}</span>
                  <button
                    type="button"
                    onClick={() => {
                      setWebglError(null);
                      setCanvasKey((k) => k + 1);
                    }}
                    className="rounded-md border border-[#82d474]/60 bg-[#82d474]/15 px-3 py-1.5 text-[11px] font-medium text-[#b9efb0] transition hover:bg-[#82d474]/25 cursor-pointer"
                  >
                    Retry Graphics
                  </button>
                </div>
              )}
            </div>
          }
          topLeftSlot={
            <>
              <button
                type="button"
                onClick={() => setSidebarOpen((v) => !v)}
                className="absolute top-2.5 left-2.5 z-20 hidden items-center gap-1.5 rounded-[7px] border border-[#1f2b24] bg-[#131917]/90 px-2.5 py-1.5 text-xs font-medium text-[#e3ebe5] backdrop-blur-md transition hover:border-[#2d3e34] hover:bg-[#19221e] md:inline-flex cursor-pointer"
                aria-label="Toggle Controls"
              >
                <SlidersHorizontal className="h-3.5 w-3.5 text-[#82d474]" />
                <span>Controls</span>
              </button>
              {!sidebarOpen &&
                !view3D &&
                !viewBlend &&
                compareMode === 'off' &&
                !animActive &&
                !animBaking &&
                !animBakedReady && (
                  <button
                    type="button"
                    onClick={() => setSidebarOpen(true)}
                    className="absolute bottom-2 left-2 z-20 inline-flex items-center gap-1.5 rounded-[7px] border border-[#24332a] bg-[#131917]/92 px-2.5 py-1.5 text-[11px] font-medium text-[#e3ebe5] shadow-md backdrop-blur-md transition hover:border-[#66b858]/45 hover:bg-[#19221e] md:hidden cursor-pointer"
                    aria-label="Show Controls"
                  >
                    <SlidersHorizontal className="h-3.5 w-3.5 text-[#82d474]" />
                    <span>Controls</span>
                  </button>
                )}
            </>
          }
          topCenterSlot={
            <div
              className={[
                'pointer-events-none absolute left-1/2 z-20 flex max-w-[calc(100%-12px)] -translate-x-1/2 items-start sm:max-w-[calc(100%-16px)]',
                view3D ? 'top-1.5 md:top-2.5' : 'top-1.5 md:top-12 lg:top-2.5',
              ].join(' ')}
            >
              <div
                data-no-pan="true"
                className="no-scrollbar pointer-events-none inline-grid grid-cols-[repeat(6,max-content)] grid-rows-[auto_auto] items-center gap-x-0.5 overflow-x-auto pb-1"
                role="group"
                aria-label="PBR Texture Map & 3D Preview"
              >
                {/* Continuous rounded top bar backdrop spanning Row 1 */}
                <div
                  aria-hidden="true"
                  className="pointer-events-auto col-start-1 col-end-7 row-start-1 self-stretch rounded-[8px] border border-[#1f2b24] bg-[#101613]/92 shadow-[0_8px_24px_rgba(0,0,0,0.45)] backdrop-blur-md"
                />

                {PBR_MAP_CHANNELS.map((ch, idx) => {
                  const active = !view3D && !viewBlend && mapChannel === ch.id;
                  const isMapOn = enabledMaps[ch.id];
                  const colStartClass =
                    idx === 0
                      ? 'col-start-1'
                      : idx === 1
                        ? 'col-start-2'
                        : idx === 2
                          ? 'col-start-3'
                          : idx === 3
                            ? 'col-start-4'
                            : 'col-start-5';
                  return (
                    <React.Fragment key={ch.id}>
                      <button
                        type="button"
                        onClick={() => {
                          setView3D(false);
                          setViewBlend(false);
                          setMapChannel(ch.id);
                        }}
                        title={`${ch.label} Map${isMapOn ? '' : ' (Disabled)'} — ${ch.description}`}
                        className={[
                          colStartClass,
                          'pointer-events-auto row-start-1 z-10 my-[2px] cursor-pointer whitespace-nowrap rounded-[5px] px-1.5 py-1 text-[10.5px] font-medium transition sm:px-2 sm:text-[11px]',
                          idx === 0 ? 'ml-[2px]' : '',
                          active
                            ? 'bg-[#66b858]/20 text-[#92e084]'
                            : 'text-[#8a9b90] hover:bg-white/[0.05] hover:text-[#e3ebe5]',
                          !isMapOn ? 'opacity-60' : '',
                        ].join(' ')}
                      >
                        {ch.shortLabel}
                      </button>

                      <button
                        type="button"
                        onClick={() =>
                          setEnabledMaps((prev) => ({ ...prev, [ch.id]: !prev[ch.id] }))
                        }
                        aria-pressed={isMapOn}
                        aria-label={`${isMapOn ? 'Disable' : 'Enable'} ${ch.label} map`}
                        title={`${ch.label} Map: ${isMapOn ? 'ON (click to disable)' : 'OFF (click to enable)'}`}
                        className={[
                          colStartClass,
                          'pointer-events-auto row-start-2 mt-1.5 justify-self-center inline-flex h-[22px] w-[22px] cursor-pointer items-center justify-center rounded-full border backdrop-blur-md transition active:translate-y-px sm:h-6 sm:w-6',
                          isMapOn
                            ? 'border-[#66b858]/55 bg-[#122014]/92 text-[#92e084] shadow-[0_0_10px_rgba(102,184,88,0.32)] hover:border-[#82d474]/75 hover:bg-[#192e1c]'
                            : 'border-[#1f2b24] bg-[#0e1411]/92 text-[#475d50] shadow-[0_4px_10px_rgba(0,0,0,0.45)] hover:border-[#2d3e34] hover:text-[#7a9485]',
                        ].join(' ')}
                      >
                        <Power className="h-2.5 w-2.5 sm:h-3 sm:w-3" />
                      </button>
                    </React.Fragment>
                  );
                })}

                <div className="pointer-events-auto col-start-6 row-start-1 z-10 my-[2px] mr-[2px] inline-flex items-center gap-0.5">
                  <div className="mx-0.5 h-3.5 w-px shrink-0 bg-[#223028]" />
                  <button
                    type="button"
                    onClick={handleToggle3D}
                    title="Interactive 3D PBR Material Preview (Tab) — Terrain, Sphere, Plane, Cube, Slab, Rock"
                    className={[
                      'inline-flex cursor-pointer items-center gap-1 whitespace-nowrap rounded-[5px] px-1.5 py-1 text-[10.5px] font-semibold transition sm:px-2 sm:text-[11px]',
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
                    title="Split-Screen Material Compare (C) — Live PBR Channel Wipe or Pinned A/B Snapshot"
                    className={[
                      'inline-flex cursor-pointer items-center gap-1 whitespace-nowrap rounded-[5px] px-1.5 py-1 text-[10.5px] font-semibold transition sm:px-2 sm:text-[11px]',
                      !view3D && !viewBlend && compareMode !== 'off'
                        ? 'bg-[#66b858] text-[#081207]'
                        : 'text-[#a8c5b1] hover:bg-white/[0.06] hover:text-[#e3ebe5]',
                    ].join(' ')}
                  >
                    <Columns2 className="h-3 w-3" />
                    <span className="hidden sm:inline">Compare</span>
                  </button>
                  <button
                    type="button"
                    onClick={handleToggleBlend}
                    title="2-Material Height Blend Preview (M) — Test seamless Grass & Dirt blending"
                    className={[
                      'inline-flex cursor-pointer items-center gap-1 whitespace-nowrap rounded-[5px] px-1.5 py-1 text-[10.5px] font-semibold transition sm:px-2 sm:text-[11px]',
                      viewBlend
                        ? 'bg-[#66b858] text-[#081207]'
                        : 'text-[#a8c5b1] hover:bg-white/[0.06] hover:text-[#e3ebe5]',
                    ].join(' ')}
                  >
                    <Blend className="h-3 w-3" />
                    <span className="hidden sm:inline">Blend</span>
                  </button>
                  <button
                    type="button"
                    onClick={handleToggleAnimPlay}
                    title="Bake & Play Seamless Animation Loop (Space)"
                    className={[
                      'inline-flex cursor-pointer items-center gap-1 whitespace-nowrap rounded-[5px] px-1.5 py-1 text-[10.5px] font-semibold transition sm:px-2 sm:text-[11px]',
                      animBaking
                        ? 'bg-[#d8b765]/22 text-[#f0d484]'
                        : animPlaying
                          ? 'bg-[#66b858] text-[#081207]'
                          : animActive || activeBakedReady
                            ? 'bg-[#66b858]/20 text-[#92e084]'
                            : 'text-[#a8c5b1] hover:bg-white/[0.06] hover:text-[#e3ebe5]',
                    ].join(' ')}
                  >
                    {animBaking ? (
                      <Square className="h-2.5 w-2.5 fill-current" />
                    ) : animPlaying ? (
                      <Pause className="h-3 w-3 fill-current" />
                    ) : (
                      <Wind className="h-3 w-3" />
                    )}
                    <span className="hidden sm:inline">
                      {animBaking
                        ? `${animBakeProgress?.frame ?? 1}/${animBakeProgress?.totalFrames ?? animFrameCount}`
                        : 'Anim'}
                    </span>
                  </button>
                </div>
              </div>
            </div>
          }
          overlaySlot={
            viewBlend ? (
              <Suspense
                fallback={
                  <div className="flex h-full w-full items-center justify-center bg-[#090c0b] text-xs text-[#8a9b90]">
                    Loading Blend Preview...
                  </div>
                }
              >
                <MaterialBlendPreview
                  activeTabId="dirt"
                  activeTabMaps={pbrSnapshots}
                  activeTabTile={tile}
                  sunAngle={params.sunAngle}
                  sunElevation={params.sunElevation}
                  onExitBlend={() => setViewBlend(false)}
                />
              </Suspense>
            ) : view3D ? (
              <Suspense
                fallback={
                  <div className="flex h-full w-full items-center justify-center bg-[#090c0b] text-xs text-[#8a9b90]">
                    Loading 3D Preview...
                  </div>
                }
              >
                <Material3DPreview
                  maps={pbrSnapshots}
                  enabledMaps={enabledMaps}
                  tile={tile}
                  pixelated={resolution <= 256}
                  pixelGridRes={resolution}
                  sunAngle={params.sunAngle}
                  sunElevation={params.sunElevation}
                  frostSnow={params.frostSnow / 100}
                  animFrames={animBaked3DReady && !animBaked3DStale ? pbrAnimFrames : null}
                  animFrameIndex={active3DAnimFrameIdx}
                  animActive={Boolean(animActive && animBaked3DReady && !animBaked3DStale && pbrAnimFrames)}
                  hudOverlaySlot={animActive || animBaking || animBaked3DReady ? animTransportBar : null}
                />
              </Suspense>
            ) : null
          }
          bottomSlot={
            <>
              {/* Floating Bottom Control Stack (Compare + Animation Transport, zero overlap) */}
              {!view3D && !viewBlend && (compareMode !== 'off' || animActive || animBaking || animBakedReady) && (
                <div className="pointer-events-none absolute bottom-3 left-1/2 z-25 flex max-w-[calc(100%-16px)] -translate-x-1/2 flex-col items-center gap-1.5">
                  {compareMode !== 'off' && (
                    <div
                      data-no-pan="true"
                      className="pointer-events-auto flex flex-wrap items-center justify-center gap-1.5 rounded-[9px] border border-[#223028] bg-[#0e1411]/92 px-2 py-1.5 shadow-[0_12px_32px_rgba(0,0,0,0.65)] backdrop-blur-md"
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

                  {(animActive || animBaking || animBakedReady) && animTransportBar}
                </div>
              )}

              {/* Unified Render & Export Progress Indicator (matches Grass Studio HUD) */}
              {(() => {
                const activeLabel = isExporting && exportStatus ? exportStatus.label : progress.label;
                const activePct = isExporting && exportStatus ? exportStatus.pct : progress.pct;
                return (
                  <div
                    className={[
                      'pointer-events-none absolute left-1/2 z-25 flex -translate-x-1/2 items-center gap-2.5 whitespace-nowrap rounded-full border border-[#2d3e34] bg-[#0d1110]/90 px-3 py-1.5 text-[11px] text-[#e3ebe5] backdrop-blur-md transition duration-200',
                      (view3D && (animActive || animBaking || animBaked3DReady)) ||
                      (!view3D && compareMode !== 'off' && (animActive || animBaking || animBakedReady))
                        ? 'bottom-28'
                        : view3D || compareMode !== 'off' || animActive || animBaking || animBakedReady
                          ? 'bottom-16'
                          : 'bottom-2.5',
                      progressVisible && !animBaking
                        ? 'translate-y-0 opacity-100'
                        : 'translate-y-2 opacity-0',
                    ].join(' ')}
                  >
                    {activeLabel && !activeLabel.endsWith('%') && (
                      <span className="text-[#c5d4c9]">{activeLabel}</span>
                    )}
                    <div className="h-1 w-24 shrink-0 overflow-hidden rounded-full bg-white/12">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-[#4b8f40] to-[#82d474]"
                        style={{ width: `${activePct}%` }}
                      />
                    </div>
                    <span className="font-mono tabular-nums text-[#82d474]">{activePct}%</span>
                  </div>
                );
              })()}

              {exportError && (
                <div
                  role="alert"
                  className="pointer-events-auto absolute top-20 left-1/2 z-30 flex max-w-[min(92vw,440px)] -translate-x-1/2 items-center gap-2 rounded-lg border border-[#e05d5d]/45 bg-[#1b1111]/95 px-3 py-2 text-[11.5px] text-[#f4b0b0] shadow-xl backdrop-blur-md md:top-28 lg:top-20"
                >
                  <span className="leading-snug">{exportError}</span>
                  <button
                    type="button"
                    onClick={() => setExportError(null)}
                    className="shrink-0 cursor-pointer rounded p-0.5 text-[#e08989] transition hover:bg-white/10 hover:text-white"
                    aria-label="Dismiss error"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              )}
            </>
          }
        >
          <canvas
            key={canvasKey}
            ref={canvasRef}
            width={1024}
            height={1024}
            className={[
              'block h-full w-full',
              resolution > 4096 ? 'bg-transparent' : 'rounded bg-[#0d0a07]',
              isCrispPixels && resolution <= 4096 ? '[image-rendering:pixelated]' : '',
            ].join(' ')}
          />
        </ZoomableCanvasViewport>
      </div>

      {shortcutsOpen && (
        <Suspense fallback={null}>
          <ShortcutsModal open={shortcutsOpen} onClose={() => setShortcutsOpen(false)} />
        </Suspense>
      )}
    </>
  );
};
