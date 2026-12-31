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
import { isConstrainedGpuDevice } from '../engine/webglGrassEngine';
import type {
  AnimationRenderState,
  ExportMapKey,
  PbrSnapshotSet,
  RenderHandle,
  RenderProgress,
  RenderViewOptions,
  ViewportCameraState,
} from '../engine/webglGrassEngine';
import { DIRT_BUILT_IN_PRESETS } from '../presets/dirtBuiltInPresets';
import {
  exportPresetsToJson,
  loadUserPresets,
  parseImportedPresetsJson,
  PRESET_STORAGE_FULL_MESSAGE,
  saveAllUserPresetsForTab,
  sortUserPresets,
  type UserPreset,
} from '../presets/presetStore';
import {
  formatExportFolderName,
  formatFrameIndex,
  phaseToFrameIndex,
  type AnimationExportOptions,
} from '../utils/animationExport';
import { downloadBlob } from '../utils/downloadBlob';
import { CHANNEL_PACK_BY_ID, type ExportFormatOptions } from '../utils/exportFormats';
import {
  exportFlipbookSheet,
  exportZipPack,
  getExportKeyExtension,
  getExportKeyTag,
  type ExportedMaps,
  type ExportFrameRenderer,
} from '../utils/exportPipeline';
import { randomizeParams } from '../utils/randomizer';
import { shouldIgnoreShortcut } from '../utils/shortcuts';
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

const MAX_3D_SNAPSHOT_SIZE = isConstrainedGpuDevice() ? 1024 : 2048;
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
  const { publishMaterialSnapshot, invalidateMaterial } = useMaterialLibrary();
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
  const pbrAnimFramesRef = useRef<PbrSnapshotSet[] | null>(null);
  /** Identifies the running bake; bumping it cancels that bake */
  const bakeIdRef = useRef<number>(0);
  const exportCancelRef = useRef<boolean>(false);
  const animPhaseRef = useRef<number>(0);
  const splitDragCleanupRef = useRef<(() => void) | null>(null);
  const undoStackRef = useRef<DirtHistoryEntry[]>([]);
  const redoStackRef = useRef<DirtHistoryEntry[]>([]);
  const lastHistoryTagRef = useRef<{ tag: string; ts: number }>({ tag: '', ts: 0 });
  const snapshotTimerRef = useRef<number | null>(null);
  const exportErrorTimerRef = useRef<number | null>(null);
  const viewportCameraRef = useRef<ViewportCameraState | null>(null);
  const contextLossTimesRef = useRef<number[]>([]);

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

  const showExportError = useCallback((message: string) => {
    setExportError(message);
    if (exportErrorTimerRef.current !== null) window.clearTimeout(exportErrorTimerRef.current);
    exportErrorTimerRef.current = window.setTimeout(() => {
      exportErrorTimerRef.current = null;
      setExportError(null);
    }, 6500);
  }, []);

  const saveWorkspace = useCallback(() => {
    try {
      const cur = latestRef.current;
      const payload: SavedDirtWorkspace = {
        params: cur.params,
        seed: cur.seed,
        tile: cur.tile,
        resolution: cur.resolution,
        style: cur.textureStyle,
        activePresetId: cur.activePresetId,
        lockedParams: Array.from(cur.lockedParams),
        enabledMaps: cur.enabledMaps,
      };
      localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch {
      // Ignore storage quota errors
    }
  }, []);

  // Debounced workspace persistence
  useEffect(() => {
    const timer = window.setTimeout(saveWorkspace, 250);
    return () => window.clearTimeout(timer);
  }, [
    params,
    seed,
    tile,
    resolution,
    textureStyle,
    activePresetId,
    lockedParams,
    enabledMaps,
    saveWorkspace,
  ]);

  // Flush edits made inside the debounce window when the page closes or the material tab changes
  useEffect(() => {
    window.addEventListener('pagehide', saveWorkspace);
    return () => {
      window.removeEventListener('pagehide', saveWorkspace);
      saveWorkspace();
    };
  }, [saveWorkspace]);

  /** Refresh the 5-map set shown in the 3D and Blend previews (no-op while neither is open) */
  const refresh3DSnapshots = useCallback(
    (immediate = false) => {
      const capture = () => {
        const engine = engineRef.current;
        const st = latestRef.current;
        if (!engine || st.animBaking || st.isExporting || (!st.view3D && !st.viewBlend)) return;
        const snaps = engine.capturePbrMapsFor3D(
          st.textureStyle,
          st.params,
          st.resolution,
          st.seed,
          st.tile,
          { active: st.animActive, phase: animPhaseRef.current },
          st.view3D ? Math.min(MAX_3D_SNAPSHOT_SIZE, st.resolution) : 512
        );
        if (snaps) replacePbrSnapshots(snaps);
      };

      if (snapshotTimerRef.current !== null) {
        window.clearTimeout(snapshotTimerRef.current);
        snapshotTimerRef.current = null;
      }
      if (immediate) {
        capture();
      } else {
        snapshotTimerRef.current = window.setTimeout(() => {
          snapshotTimerRef.current = null;
          capture();
        }, 65);
      }
    },
    [replacePbrSnapshots]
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
      const st = latestRef.current;
      // An export owns the GPU layers. Edits made meanwhile render as soon as it ends.
      if (!engine || st.isExporting) return;

      renderHandleRef.current = engine.renderDirty({
        scope: opts.scope,
        style: opts.style ?? st.textureStyle,
        params: opts.params ?? st.params,
        resolution: opts.resolution ?? st.resolution,
        seed: opts.seed ?? st.seed,
        tile: opts.tile ?? st.tile,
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
          refresh3DSnapshots(false);
        },
        onCancel: () => setIsGenerating(false),
      });
      // After renderDirty, which reports the superseded render as cancelled
      setIsGenerating(true);
    },
    [refresh3DSnapshots]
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
    let restoreTimer: number | null = null;

    const initEngine = () => {
      try {
        engineRef.current?.dispose();
        engineRef.current = null;
        const engine = new WebGLDirtEngine(canvas);
        engine.setViewportCamera(viewportCameraRef.current);
        engineRef.current = engine;
        setWebglError(null);
        executeRender({ scope: 'all' });
      } catch (err) {
        setWebglError(
          err instanceof Error ? err.message : 'Failed to initialize WebGL2 Dirt Engine.'
        );
      }
    };

    const onContextLost = (ev: Event) => {
      ev.preventDefault();
      bakeIdRef.current++;
      exportCancelRef.current = true;
      renderHandleRef.current?.cancel();
      setAnimPlaying(false);
      setAnimBaking(false);
      setAnimBakeProgress(null);
      setAnimBakedReady(false);
      setAnimBakeStale(false);
      const now = Date.now();
      contextLossTimesRef.current = contextLossTimesRef.current.filter((t) => now - t < 15000);
      contextLossTimesRef.current.push(now);
      setWebglError(
        contextLossTimesRef.current.length >= 2
          ? 'Graphics paused due to device memory pressure. Tap Retry Graphics or select a lower resolution to continue.'
          : 'Graphics context was paused by the browser. Recovering…'
      );
    };
    const onContextRestored = () => {
      // Don't auto-restart into a crash loop; let the user retry or lower the resolution
      if (contextLossTimesRef.current.length >= 2) return;
      restoreTimer = window.setTimeout(initEngine, 350);
    };
    canvas.addEventListener('webglcontextlost', onContextLost);
    canvas.addEventListener('webglcontextrestored', onContextRestored);
    initEngine();

    return () => {
      canvas.removeEventListener('webglcontextlost', onContextLost);
      canvas.removeEventListener('webglcontextrestored', onContextRestored);
      if (restoreTimer !== null) window.clearTimeout(restoreTimer);
      if (snapshotTimerRef.current !== null) window.clearTimeout(snapshotTimerRef.current);
      bakeIdRef.current++;
      exportCancelRef.current = true;
      renderHandleRef.current?.cancel();
      splitDragCleanupRef.current?.();

      // Hand the current look to the Blend studio of the other material tab
      const engine = engineRef.current;
      const st = latestRef.current;
      const maps = st.isExporting
        ? null
        : (engine?.capturePbrMapsFor3D(
            st.textureStyle,
            st.params,
            st.resolution,
            st.seed,
            st.tile,
            { active: st.animActive, phase: animPhaseRef.current },
            512
          ) ?? null);
      if (maps) {
        publishMaterialSnapshot({
          id: 'dirt',
          maps,
          style: st.textureStyle,
          resolution: st.resolution,
          tile: st.tile,
          seed: st.seed,
        });
        disposePbrSnapshotSet(maps);
      } else {
        invalidateMaterial('dirt');
      }
      engine?.dispose(true);
      engineRef.current = null;
    };
  }, [executeRender, canvasKey, publishMaterialSnapshot, invalidateMaterial]);

  // Release offscreen 3D PBR canvases when the tab closes
  useEffect(() => {
    return () => {
      if (exportErrorTimerRef.current !== null) window.clearTimeout(exportErrorTimerRef.current);
      disposePbrSnapshotSet(pbrSnapshotsRef.current);
      disposePbrSnapshotList(pbrAnimFramesRef.current);
      pbrSnapshotsRef.current = null;
      pbrAnimFramesRef.current = null;
    };
  }, []);

  const handleViewportCameraChange = useCallback((cam: ViewportCameraState) => {
    viewportCameraRef.current = cam;
    engineRef.current?.setViewportCamera(cam);
  }, []);

  /** Cancel a running bake, stop playback and mark finished loops as outdated. */
  const invalidateBakedAnim = useCallback(() => {
    bakeIdRef.current++;
    setAnimBaking(false);
    setAnimBakeProgress(null);
    setAnimPlaying(false);
    setAnimBakeStale(true);
    setAnimBaked3DStale(true);
    latestRef.current.animBaking = false;
    latestRef.current.animPlaying = false;
    latestRef.current.animBakeStale = true;
    latestRef.current.animBaked3DStale = true;
    // A stale loop is never played again, so return its VRAM right away
    engineRef.current?.clearBakedAnimation();
  }, []);

  const prevBakedLookRef = useRef<string>('albedo|none');

  // Re-composite when view-only flags change (channel, grid, seams, split compare)
  useEffect(() => {
    const engine = engineRef.current;
    const st = latestRef.current;
    if (!engine || st.animBaking || st.isExporting) return;

    const splitChannel = compareMode === 'pbr' ? compareChannel : null;
    const bakedLook = `${mapChannel}|${splitChannel ? `${splitChannel}@${splitPos}` : 'none'}`;
    const bakedLookChanged = prevBakedLookRef.current !== bakedLook;
    prevBakedLookRef.current = bakedLook;

    if (animActive && st.animBakedReady && !st.animBakeStale) {
      if (!bakedLookChanged) {
        const idx = phaseToFrameIndex(animPhaseRef.current, engine.getBakedFrameCount());
        engine.presentBakedFrame(idx, { tileGrid, showSeams });
        return;
      }
      // Baked frames hold the previously selected map/split: pause and show the live one instead
      invalidateBakedAnim();
    }

    const shown = engine.compositeToCanvas({
      tileGrid,
      showSeams,
      mapChannel,
      splitChannel,
      splitPos,
      anim: { active: animActive, phase: animPhaseRef.current },
    });
    if (!shown) executeRender({ scope: 'composite' });
  }, [
    tileGrid,
    showSeams,
    mapChannel,
    compareMode,
    compareChannel,
    splitPos,
    animActive,
    isExporting,
    executeRender,
    invalidateBakedAnim,
  ]);

  // Capture fresh 5-map PBR set when entering 3D or Blend mode
  useEffect(() => {
    if (view3D || viewBlend) refresh3DSnapshots(true);
  }, [view3D, viewBlend, refresh3DSnapshots]);

  // Animation playback loop (2D GPU frames & 3D 5-map frames)
  useEffect(() => {
    if (!animPlaying || viewBlend || isExporting) return;
    let raf = 0;
    let lastTs = performance.now();
    let shownIdx = -1;

    const tick = (now: number) => {
      const st = latestRef.current;
      const engine = engineRef.current;
      const count = view3D
        ? (pbrAnimFramesRef.current?.length ?? 0)
        : (engine?.getBakedFrameCount() ?? 0);
      if (count === 0) return;

      const dt = Math.min(0.1, Math.max(0, (now - lastTs) / 1000));
      lastTs = now;
      const fps = Math.max(1, st.animPlaybackFps * Math.max(0.25, st.params.animSpeed));
      animPhaseRef.current = (animPhaseRef.current + (dt * fps) / count) % 1;

      const idx = phaseToFrameIndex(animPhaseRef.current, count);
      if (idx !== shownIdx) {
        shownIdx = idx;
        if (!view3D) {
          engine?.presentBakedFrame(idx, { tileGrid: st.tileGrid, showSeams: st.showSeams });
        }
        setAnimPhase(idx / count);
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [animPlaying, view3D, viewBlend, isExporting]);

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
      invalidateBakedAnim();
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
    if (latestRef.current.isExporting) return;
    const prev = undoStackRef.current.pop();
    if (!prev) return;
    redoStackRef.current.push(captureHistoryEntry());
    setCanUndo(undoStackRef.current.length > 0);
    setCanRedo(true);
    applyHistoryEntry(prev);
  }, [applyHistoryEntry, captureHistoryEntry]);

  const handleRedo = useCallback(() => {
    if (latestRef.current.isExporting) return;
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
      // Playback speed only affects playback: baked frames stay valid
      if (key !== 'animSpeed') invalidateBakedAnim();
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

      if (st.liveUpdate && key !== 'animSpeed') {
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
    invalidateBakedAnim();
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
    invalidateBakedAnim();
    const st = latestRef.current;
    const next = randomizeParams(st.params, DIRT_SLIDER_SECTIONS, st.textureStyle, st.lockedParams) as DirtParams;
    latestRef.current.params = next;
    setParams(next);
    setActivePresetId(null);
    executeRender({ scope: 'all', params: next });
  }, [executeRender, invalidateBakedAnim, pushHistory]);

  const handleInit = useCallback(() => {
    pushHistory('init');
    invalidateBakedAnim();
    setAnimActive(false);
    latestRef.current.animActive = false;
    animPhaseRef.current = 0;
    setAnimPhase(0);
    setMapChannel('albedo');
    latestRef.current.mapChannel = 'albedo';
    setTileGrid(1);
    latestRef.current.tileGrid = 1;
    const resetMaps = { ...DEFAULT_ENABLED_MAPS };
    latestRef.current.enabledMaps = resetMaps;
    setEnabledMaps(resetMaps);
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
    bakeIdRef.current++;
    latestRef.current.animBaking = false;
    setAnimBaking(false);
    setAnimBakeProgress(null);
    // The bake reused the preview layers and discarded the previous loop
    if (engineRef.current?.getBakedFrameCount() === 0) {
      latestRef.current.animBakedReady = false;
      setAnimBakedReady(false);
      setAnimBakeStale(false);
    }
    executeRender({ scope: 'composite' });
  }, [executeRender]);

  const startBakeLoop = useCallback(
    async (opts: { autoPlay: boolean; target3D: boolean; frameCount?: number }) => {
      const engine = engineRef.current;
      const st = latestRef.current;
      if (!engine || st.isExporting) return;

      const bakeId = ++bakeIdRef.current;
      const isCancelled = () => bakeIdRef.current !== bakeId;
      const frameCount = opts.frameCount ?? st.animFrameCount;
      latestRef.current.animActive = true;
      latestRef.current.animPlaying = false;
      latestRef.current.animBaking = true;
      setAnimPlaying(false);
      setAnimBaking(true);
      setAnimActive(true);
      setAnimBakeProgress({ frame: 1, totalFrames: frameCount, pct: 0 });

      const settings = {
        style: st.textureStyle,
        params: st.params,
        resolution: st.resolution,
        frameCount,
        seed: st.seed,
        tile: st.tile,
        onProgress: (p: { frame: number; totalFrames: number; pct: number }) => {
          if (!isCancelled()) setAnimBakeProgress(p);
        },
        isCancelled,
      };
      const view: RenderViewOptions = {
        tileGrid: st.tileGrid,
        showSeams: st.showSeams,
        mapChannel: st.mapChannel,
        splitChannel: st.compareMode === 'pbr' ? st.compareChannel : null,
        splitPos: st.splitPos,
      };

      const baked3D = opts.target3D
        ? await engine.bakePbrAnimationLoop({ ...settings, restoreView: view })
        : null;
      const baked2D = opts.target3D ? null : await engine.bakeAnimationLoop({ ...settings, view });
      if (isCancelled()) {
        disposePbrSnapshotList(baked3D?.frames);
        return;
      }

      latestRef.current.animBaking = false;
      setAnimBaking(false);
      setAnimBakeProgress(null);

      if (baked3D) {
        replacePbrAnimFrames(baked3D.frames);
        latestRef.current.animBaked3DReady = true;
        latestRef.current.animBaked3DStale = false;
        setAnimBaked3DReady(true);
        setAnimBaked3DStale(false);
        setAnimBaked3DResolution(baked3D.resolution);
      } else if (baked2D) {
        latestRef.current.animBakedReady = true;
        latestRef.current.animBakeStale = false;
        setAnimBakedReady(true);
        setAnimBakeStale(false);
        setAnimBakedResolution(baked2D.resolution);
        engine.presentBakedFrame(phaseToFrameIndex(animPhaseRef.current, frameCount), view);
      } else {
        // Out of memory or lost context: go back to the live pose
        setAnimBakedReady(false);
        setAnimBakeStale(false);
        executeRender({ scope: 'composite' });
        return;
      }
      if (opts.autoPlay) setAnimPlaying(true);
    },
    [executeRender, replacePbrAnimFrames]
  );

  const handleToggleAnimPlay = useCallback(() => {
    const st = latestRef.current;
    if (st.animBaking) {
      handleCancelBake();
      return;
    }
    if (st.viewBlend) {
      latestRef.current.viewBlend = false;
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

  /** Pause on a loop phase, using a baked frame when a current one exists */
  const showAnimPhase = useCallback(
    (phase: number) => {
      const st = latestRef.current;
      const engine = engineRef.current;
      if (st.animBaking || !engine) return;
      latestRef.current.animActive = true;
      latestRef.current.animPlaying = false;
      setAnimPlaying(false);
      setAnimActive(true);
      animPhaseRef.current = phase;
      setAnimPhase(phase);

      if (st.view3D) {
        if (st.animBaked3DReady && !st.animBaked3DStale) return;
      } else if (st.animBakedReady && !st.animBakeStale) {
        const idx = phaseToFrameIndex(phase, engine.getBakedFrameCount());
        engine.presentBakedFrame(idx, { tileGrid: st.tileGrid, showSeams: st.showSeams });
        return;
      }
      executeRender({ scope: 'composite', anim: { active: true, phase } });
    },
    [executeRender]
  );

  const handleStepAnimFrame = useCallback(
    (delta: number) => {
      const count = Math.max(1, latestRef.current.animFrameCount);
      const curIdx = phaseToFrameIndex(animPhaseRef.current, count);
      showAnimPhase(((curIdx + delta + count) % count) / count);
    },
    [showAnimPhase]
  );

  const handleChangeFrameCount = useCallback(
    (count: number) => {
      const st = latestRef.current;
      if (count === st.animFrameCount) return;
      const wasPlaying = st.animPlaying;
      invalidateBakedAnim();
      latestRef.current.animFrameCount = count;
      setAnimFrameCount(count);
      if (wasPlaying) {
        void startBakeLoop({ autoPlay: true, target3D: st.view3D, frameCount: count });
      } else if (st.animActive) {
        executeRender({ scope: 'composite' });
      }
    },
    [executeRender, invalidateBakedAnim, startBakeLoop]
  );

  const handleResetAnimPose = useCallback(() => {
    invalidateBakedAnim();
    replacePbrAnimFrames(null);
    latestRef.current.animActive = false;
    latestRef.current.animBakedReady = false;
    latestRef.current.animBaked3DReady = false;
    setAnimActive(false);
    setAnimBakedReady(false);
    setAnimBakeStale(false);
    setAnimBaked3DReady(false);
    setAnimBaked3DStale(false);
    animPhaseRef.current = 0;
    setAnimPhase(0);
    executeRender({ scope: 'composite', anim: { active: false, phase: 0 } });
  }, [executeRender, invalidateBakedAnim, replacePbrAnimFrames]);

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
    const st = latestRef.current;
    const dataUrl = engineRef.current?.captureSnapshotDataUrl(1024);
    if (!dataUrl) return;
    const styleInfo = TEXTURE_STYLE_BY_KEY[st.textureStyle];
    const chInfo = PBR_MAP_CHANNEL_BY_ID[st.mapChannel];
    setSnapshotA({
      dataUrl,
      label: `${styleInfo.shortLabel} · ${formatResolutionLabel(st.resolution)} · ${chInfo.shortLabel}`,
    });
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
  const updatePresets = useCallback(
    (update: (prev: UserPreset<DirtParams>[]) => UserPreset<DirtParams>[]) => {
      setPresets((prev) => {
        const next = update(prev);
        if (!saveAllUserPresetsForTab('dirt', next)) showExportError(PRESET_STORAGE_FULL_MESSAGE);
        return next;
      });
    },
    [showExportError]
  );

  const handleSelectPreset = useCallback(
    (preset: UserPreset<DirtParams>) => {
      pushHistory('preset');
      invalidateBakedAnim();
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
    updatePresets((prev) => sortUserPresets([created, ...prev]));
    setActivePresetId(created.id);
  }, [updatePresets]);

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
      updatePresets((prev) => sortUserPresets([...imported, ...prev]));
      return { importedCount: imported.length };
    } catch (err) {
      return {
        importedCount: 0,
        error: err instanceof Error ? err.message : 'Failed to parse JSON.',
      };
    }
  }, [presets, updatePresets]);

  // Export handlers (Single map, Packed ORM, Flipbook, Multi-Res ZIP)
  const reportExportProgress = useCallback((label: string, pct: number) => {
    setExportStatus({ label, pct });
  }, []);

  /** Run an export with exclusive use of the engine, then bring the preview back up to date. */
  const runExport = useCallback(
    async (task: () => Promise<void>) => {
      if (!engineRef.current || latestRef.current.isExporting) return;
      invalidateBakedAnim();
      renderHandleRef.current?.cancel();
      exportCancelRef.current = false;
      latestRef.current.isExporting = true;
      setIsExporting(true);
      setExportError(null);
      try {
        await task();
      } catch (err) {
        if (!exportCancelRef.current) {
          showExportError(err instanceof Error ? err.message : 'Export failed.');
        }
      } finally {
        latestRef.current.isExporting = false;
        setIsExporting(false);
        setExportStatus(null);
        executeRender({ scope: 'composite' });
      }
    },
    [executeRender, invalidateBakedAnim, showExportError]
  );

  /** Freeze the current settings and expose them to the shared export pipeline */
  const createExportJob = useCallback(
    (formatOptions: ExportFormatOptions) => {
      const engine = engineRef.current!;
      const st = latestRef.current;
      const settings = {
        style: st.textureStyle,
        params: { ...st.params },
        seed: st.seed,
        tile: st.tile,
      };
      const isCancelled = () => exportCancelRef.current;
      const renderFrame: ExportFrameRenderer = async (req) => {
        const maps: ExportedMaps = {};
        for (let i = 0; i < req.keys.length; i++) {
          const key = req.keys[i];
          const blob = await engine.exportMapBlob(key, req.resolution, {
            ...settings,
            anim: req.anim,
            formatOptions: req.formatOptions,
            isCancelled,
            onProgress: (pct) => req.onProgress?.(((i + pct / 100) / req.keys.length) * 100),
          });
          if (isCancelled()) break;
          if (blob) maps[key] = blob;
        }
        return maps;
      };
      return {
        assetPrefix: 'dirt',
        style: settings.style,
        seed: settings.seed,
        tile: settings.tile,
        formatOptions,
        renderFrame,
        isCancelled,
        onProgress: reportExportProgress,
        params: settings.params,
      };
    },
    [reportExportProgress]
  );

  const exportSingleMap = useCallback(
    (key: ExportMapKey, formatOptions: ExportFormatOptions) => {
      void runExport(async () => {
        const job = createExportJob(formatOptions);
        const st = latestRef.current;
        const res = st.resolution;
        const label =
          key === 'packed'
            ? CHANNEL_PACK_BY_ID[formatOptions.channelPack].label
            : PBR_MAP_CHANNEL_BY_ID[key].label;
        const onProgress = (pct: number) =>
          reportExportProgress(`Exporting Dirt ${label}…`, Math.round(pct));
        onProgress(2);
        const maps = await job.renderFrame({
          resolution: res,
          keys: [key],
          formatOptions,
          anim: { active: st.animActive, phase: animPhaseRef.current },
          onProgress,
        });
        if (job.isCancelled()) return;
        const blob = maps[key];
        const resTag = formatResolutionLabel(res);
        if (!blob) {
          throw new Error(
            `Export failed at ${resTag}. Try PNG/TGA or a lower resolution if device memory is constrained.`
          );
        }
        downloadBlob(
          blob,
          `dirt-${job.style}-${resTag}-${getExportKeyTag(key, formatOptions)}.${getExportKeyExtension(key, formatOptions)}`
        );
      });
    },
    [createExportJob, reportExportProgress, runExport]
  );

  const handleDownloadActive = useCallback(
    (formatOptions: ExportFormatOptions) =>
      exportSingleMap(latestRef.current.mapChannel, formatOptions),
    [exportSingleMap]
  );

  const handleDownloadPacked = useCallback(
    (formatOptions: ExportFormatOptions) => {
      if (formatOptions.channelPack !== 'none') exportSingleMap('packed', formatOptions);
    },
    [exportSingleMap]
  );

  const handleDownloadFlipbook = useCallback(
    (frameCount: number, _fps: number, formatOptions: ExportFormatOptions) => {
      void runExport(async () => {
        const job = createExportJob(formatOptions);
        const { resolution: res, mapChannel: channel } = latestRef.current;
        const sheet = await exportFlipbookSheet({ ...job, resolution: res, channel, frameCount });
        if (!sheet) return;
        downloadBlob(
          sheet.blob,
          `dirt-${job.style}-${formatResolutionLabel(res)}-flipbook-${sheet.cols}x${sheet.rows}-${getExportKeyTag(channel, formatOptions)}.${sheet.ext}`
        );
      });
    },
    [createExportJob, runExport]
  );

  const handleDownloadZip = useCallback(
    (
      targets: BatchExportTarget[],
      channels: PbrMapChannel[],
      animation: AnimationExportOptions,
      formatOptions: ExportFormatOptions
    ) => {
      if (targets.length === 0) return;
      void runExport(async () => {
        const { params: jobParams, ...job } = createExportJob(formatOptions);
        const pack = await exportZipPack({
          ...job,
          resolutions: targets.map((t) => t.resolution),
          channels,
          animation,
          includeStillManifest: true,
          manifestExtras: { params: jobParams },
          formatStillPath: ({ tierIndex, resolution: res, tag }) =>
            `${formatExportFolderName(tierIndex, job.style, res)}/dirt_${tag}`,
        });
        if (!pack) return;
        downloadBlob(
          pack.blob,
          animation.enabled
            ? `dirt-${job.style}-anim-${animation.frameCount}f-seed${job.seed}.zip`
            : `dirt-pbr-pack-seed${job.seed}.zip`
        );
      });
    },
    [createExportJob, runExport]
  );

  const handleToggleTile = useCallback(() => {
    pushHistory('tile');
    invalidateBakedAnim();
    const next = !latestRef.current.tile;
    latestRef.current.tile = next;
    setTile(next);
    executeRender({ scope: 'all', tile: next });
  }, [executeRender, invalidateBakedAnim, pushHistory]);

  const applySeed = useCallback(
    (nextSeed: number) => {
      setSeedInput(String(nextSeed));
      if (nextSeed === latestRef.current.seed) return;
      pushHistory('seed');
      invalidateBakedAnim();
      latestRef.current.seed = nextSeed;
      setSeed(nextSeed);
      executeRender({ scope: 'all', seed: nextSeed });
    },
    [executeRender, invalidateBakedAnim, pushHistory]
  );

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (shouldIgnoreShortcut(e)) return;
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
          if (latestRef.current.compareMode === 'pbr' && ch.id === latestRef.current.compareChannel) {
            setCompareChannel(ch.id === 'albedo' ? 'normal' : 'albedo');
          }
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
        handleToggleTile();
      } else if (lower === 'g') {
        e.preventDefault();
        setTileGrid((g) => (g === 4 ? 1 : ((g + 1) as TileGridSize)));
      } else if (lower === 'r') {
        e.preventDefault();
        handleRandomizeParams();
      } else if (lower === 's') {
        e.preventDefault();
        applySeed(Math.floor(1 + Math.random() * 9999998));
      } else if (lower === 'b') {
        e.preventDefault();
        setSidebarOpen((v) => !v);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    applySeed,
    handleToggleTile,
    handleRandomizeParams,
    handleRedo,
    handleStepAnimFrame,
    handleToggle3D,
    handleToggleAnimPlay,
    handleToggleBlend,
    handleToggleCompare,
    handleUndo,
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
      if (st === latestRef.current.textureStyle) return;
      pushHistory('style');
      invalidateBakedAnim();
      latestRef.current.textureStyle = st;
      setTextureStyle(st);
      executeRender({ scope: 'all', style: st });
    },
    onSelectResolution: (res) => {
      pushHistory('resolution');
      invalidateBakedAnim();
      latestRef.current.resolution = res;
      setResolution(res);
      executeRender({ scope: 'all', resolution: res });
    },
    onToggleTile: handleToggleTile,
    onCycleTileGrid: () => setTileGrid((g) => (g === 4 ? 1 : ((g + 1) as TileGridSize))),
    onToggleSeams: (v) => setShowSeams(v),
    onChangeSeedInput: (v) => setSeedInput(v),
    onCommitSeed: () => {
      applySeed(Math.max(1, Math.min(9999999, Math.round(Number(seedInput) || INIT_DIRT_SEED))));
    },
    onNewSeed: () => applySeed(Math.floor(1 + Math.random() * 9999998)),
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
  const active3DAnimFrameIdx = phaseToFrameIndex(animPhase, active3DAnimCount);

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
      onScrubPhase: showAnimPhase,
      onStepFrame: handleStepAnimFrame,
      onChangeFrameCount: handleChangeFrameCount,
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
      showAnimPhase,
      handleStepAnimFrame,
      handleChangeFrameCount,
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
              phaseToFrameIndex(animPhase, animFrameCount),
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
              onClick={() => void startBakeLoop({ autoPlay: true, target3D: view3D })}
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
            updatePresets((prev) =>
              sortUserPresets(prev.map((p) => (p.id === id ? { ...p, favorite: !p.favorite } : p)))
            );
          }}
          onDeletePreset={(id) => {
            updatePresets((prev) => prev.filter((p) => p.id !== id));
            if (activePresetId === id) setActivePresetId(null);
          }}
          onRenamePreset={(id, nextName) => {
            updatePresets((prev) =>
              prev.map((p) => (p.id === id ? { ...p, name: nextName } : p))
            );
          }}
          onOverwritePreset={(id, thumbnail) => {
            const st = latestRef.current;
            updatePresets((prev) =>
              prev.map((p) =>
                p.id === id
                  ? {
                      ...p,
                      thumbnail: thumbnail || p.thumbnail,
                      params: { ...st.params },
                      seed: st.seed,
                      tile: st.tile,
                      resolution: st.resolution,
                      style: st.textureStyle,
                    }
                  : p
              )
            );
            setActivePresetId(id);
          }}
          onDuplicatePreset={(preset) => {
            const copy: UserPreset<DirtParams> = {
              ...preset,
              id: `dirt_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
              name: `${preset.name} Copy`.slice(0, 36),
              builtIn: false,
              createdAt: Date.now(),
            };
            updatePresets((prev) => sortUserPresets([copy, ...prev]));
          }}
          onExportPresetsJson={() => {
            const json = exportPresetsToJson(presets);
            downloadBlob(new Blob([json], { type: 'application/json' }), 'dirt-presets.json');
          }}
          onImportPresetsJson={handleImportPresetsJson}
          onRequestThumbnail={() =>
            engineRef.current?.captureColorThumbnail(128)?.toDataURL('image/jpeg', 0.82) ?? ''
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
                      contextLossTimesRef.current = [];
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
