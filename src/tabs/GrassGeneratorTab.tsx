import React, { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Blend,
  Box,
  Camera,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Columns2,
  Dices,
  Grid2X2,
  GripVertical,
  HelpCircle,
  Layers,
  Paintbrush,
  Pause,
  Play,
  Power,
  Redo2,
  RefreshCw,
  RotateCcw,
  Shuffle,
  SlidersHorizontal,
  Sparkles,
  Square,
  Undo2,
  Wind,
  X,
} from 'lucide-react';
import { DownloadMenu, type BatchExportTarget } from '../components/DownloadMenu';
import { StudioSidebar } from '../components/StudioSidebar';
import { ZoomableCanvasViewport } from '../components/ZoomableCanvasViewport';
import { useMaterialLibrary } from '../context/MaterialLibraryContext';
import {
  clampResolution,
  DEFAULT_PARAMS,
  DEFAULT_RESOLUTION,
  formatResolutionLabel,
  isValidResolution,
  migrateLegacyStyle,
  PBR_MAP_CHANNEL_BY_ID,
  PBR_MAP_CHANNELS,
  RESOLUTION_OPTIONS,
  SLIDER_BY_KEY,
  TEXTURE_STYLE_BY_KEY,
  TEXTURE_STYLES,
  type GrassParams,
  type LayerDirtyScope,
  type ParamKey,
  type PbrMapChannel,
  type TextureResolution,
  type TextureStyle,
  type TileGridSize,
} from '../engine/schema';
import {
  computeTimeOfDayOverrides,
  TIME_OF_DAY_CONTROLLED_KEYS,
} from '../engine/timeOfDay';
import {
  WebGLGrassEngine,
  type AnimationRenderState,
  type ExportMapKey,
  type PbrSnapshotSet,
  type RenderHandle,
  type RenderProgress,
  type ViewportCameraState,
} from '../engine/webglGrassEngine';
import { BUILT_IN_GRASS_PRESETS } from '../presets/grassBuiltInPresets';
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
  DEFAULT_EXPORT_FORMAT_OPTIONS,
  getExportExtension,
  type ExportFormatOptions,
} from '../utils/exportFormats';
import { randomizeGrassParams } from '../utils/randomizer';
import { createZipBlob, type ZipEntryInput } from '../utils/zipBuilder';
import { APP_VERSION } from '../version';

const Material3DPreview = lazy(() =>
  import('../components/Material3DPreview').then((m) => ({ default: m.Material3DPreview }))
);
const MaterialBlendPreview = lazy(() =>
  import('../components/MaterialBlendPreview').then((m) => ({ default: m.MaterialBlendPreview }))
);
const ShortcutsModal = lazy(() =>
  import('../components/ShortcutsModal').then((m) => ({ default: m.ShortcutsModal }))
);

// Storage key retained as v5 for backwards compatibility with existing user workspaces
const STORAGE_KEY = 'texture-generator-grass-v5';
const LEGACY_STORAGE_KEYS = ['texture-generator-grass-v4', 'texture-generator-grass-v3'];

const INIT_GRASS_SEED = 719341;

function buildInitGrassParams(): GrassParams {
  return {
    ...DEFAULT_PARAMS,
    // 12:00 solar noon lighting & atmospheric grading
    timeOfDay: 12,
    ...computeTimeOfDayOverrides(12),
    // Subtle natural ground contour, zero bare soil
    largeTerrainRelief: 22,
    largeTerrainScale: 1.4,
    terrainRelief: 18,
    terrainScale: 1.2,
    terrainMicroBump: 24,
    heightGrassInfluence: 55,
    soilWarmth: 0,
    soilGrit: 40,
    soilMoisture: 25,
    bareSoil: 0,
    // Lush, clean, well-proportioned meadow turf
    density: 145,
    depthSlices: 10,
    grassScale: 1.0,
    tuftClustering: 62,
    tuftSpread: 1.0,
    bladeLength: 1.05,
    lengthVar: 48,
    bladeWidth: 1.0,
    tipTaper: 85,
    bladeCurvature: 38,
    bladeSBend: 14,
    uprightness: 72,
    radialSplay: 78,
    windStrength: 0,
    windDir: 45,
    organicFlow: 12,
    flowScale: 1.1,
    dirChaos: 68,
    // Healthy sunlit meadow color balance
    rootTipContrast: 68,
    colorVar: 48,
    dryStrawMix: 4,
    emeraldMix: 12,
    // Strictly clean grass only: no extra plants, clouds, or water/weather
    cloverFlecks: 0,
    weeds: 0,
    wildflowers: 0,
    macroShade: 0,
    wetness: 0,
    rainPuddles: 0,
    dewDrops: 0,
    frostSnow: 0,
    animCloudDrift: 0,
  };
}

type CompareMode = 'off' | 'pbr' | 'snapshot';

interface PinnedSnapshotA {
  dataUrl: string;
  label: string;
  pixelated: boolean;
}

const DEFAULT_ENABLED_MAPS: Record<PbrMapChannel, boolean> = {
  albedo: true,
  normal: true,
  height: true,
  roughness: true,
  ao: true,
};

interface SavedGrassWorkspace {
  params: GrassParams;
  activePresetId: string | null;
  lockedParams?: ParamKey[];
  enabledMaps?: Partial<Record<PbrMapChannel, boolean>>;
  style?: TextureStyle;
  /** @deprecated Legacy field migrated into `style` on load */
  detailLevel?: string;
  resolution: TextureResolution;
  tile: boolean;
  seed: number;
}

interface WorkspaceHistoryEntry {
  params: GrassParams;
  style: TextureStyle;
  resolution: TextureResolution;
  tile: boolean;
  seed: number;
}

const MAX_HISTORY_ENTRIES = 50;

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

const ANIM_PARAM_KEYS = new Set<ParamKey>([
  'animWindGust',
  'animBladeFlutter',
  'animWindSwirl',
  'animWaveScale',
  'animPlantSway',
  'animCloudDrift',
  'animRippleLoop',
  'animSpeed',
]);

function getAnimationTickScope(p: GrassParams): LayerDirtyScope {
  if ((p.animWindGust ?? 0) > 0 || (p.animBladeFlutter ?? 0) > 0 || (p.animWindSwirl ?? 0) > 0) {
    return 'grass';
  }
  if (
    (p.animPlantSway ?? 0) > 0 &&
    (p.cloverFlecks > 0 || p.weeds > 0 || p.wildflowers > 0)
  ) {
    return 'clover';
  }
  return 'composite';
}

function getAnimPreviewWorkRes(
  style: TextureStyle,
  res: TextureResolution,
  maxGpuRes: number
): number {
  const capped = Math.max(512, Math.min(res, maxGpuRes));
  if (style === 'raw') return Math.min(capped, 768);
  return Math.min(capped, 1024);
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
    const style = migrateLegacyStyle(parsed.style, parsed.detailLevel);
    const validRes = isValidResolution(parsed.resolution)
      ? clampResolution(parsed.resolution)
      : DEFAULT_RESOLUTION;

    const rawLocked = Array.isArray(parsed.lockedParams)
      ? parsed.lockedParams.filter(
          (k): k is ParamKey => typeof k === 'string' && k in SLIDER_BY_KEY
        )
      : [];

    const rawEnabled: Record<PbrMapChannel, boolean> = { ...DEFAULT_ENABLED_MAPS };
    if (parsed.enabledMaps && typeof parsed.enabledMaps === 'object') {
      for (const ch of PBR_MAP_CHANNELS) {
        if (typeof parsed.enabledMaps[ch.id] === 'boolean') {
          rawEnabled[ch.id] = parsed.enabledMaps[ch.id] as boolean;
        }
      }
    }

    return {
      params: mergedParams,
      activePresetId: parsed.activePresetId ?? null,
      lockedParams: rawLocked,
      enabledMaps: rawEnabled,
      style,
      resolution: validRes,
      tile: Boolean(parsed.tile),
      seed: parsed.seed > 0 ? parsed.seed : 719341,
    };
  } catch {
    return null;
  }
}

export interface GrassToolbarState {
  assetPrefix?: string;
  initTooltip?: string;
  textureStyle: TextureStyle;
  resolution: TextureResolution;
  mapChannel: PbrMapChannel;
  enabledMaps: Record<PbrMapChannel, boolean>;
  tile: boolean;
  tileGrid: TileGridSize;
  showSeams: boolean;
  seedInput: string;
  isGenerating: boolean;
  isExporting: boolean;
  sidebarOpen: boolean;
  canUndo: boolean;
  canRedo: boolean;
  lockedCount: number;
  animFrameCount: number;
  animFps: number;
  animActive: boolean;
  onToggleSidebar: () => void;
  onUndo: () => void;
  onRedo: () => void;
  onRandomizeParams: () => void;
  onOpenShortcuts: () => void;
  onSelectStyle: (style: TextureStyle) => void;
  onSelectResolution: (res: TextureResolution) => void;
  onToggleTile: () => void;
  onCycleTileGrid: () => void;
  onToggleSeams: (v: boolean) => void;
  onChangeSeedInput: (v: string) => void;
  onCommitSeed: () => void;
  onNewSeed: () => void;
  onInit: () => void;
  onGenerate: () => void;
  onStop: () => void;
  onDownload: (formatOptions: ExportFormatOptions) => void;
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

interface GrassGeneratorTabProps {
  renderToolbar: (toolbar: GrassToolbarState) => React.ReactNode;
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
  for (const set of list) {
    disposePbrSnapshotSet(set);
  }
}

export const GrassGeneratorTab: React.FC<GrassGeneratorTabProps> = ({ renderToolbar }) => {
  const { publishMaterialSnapshot } = useMaterialLibrary();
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
  const [lockedParams, setLockedParams] = useState<Set<ParamKey>>(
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
  const [tile, setTile] = useState<boolean>(() => initialSaved.current?.tile ?? false);
  const [tileGrid, setTileGrid] = useState<TileGridSize>(1);
  const [showSeams, setShowSeams] = useState(true);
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
  const [pbrAnimFrames, setPbrAnimFrames] = useState<PbrSnapshotSet[] | null>(null);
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
  const [animPhase, setAnimPhase] = useState<number>(0);
  const [animFrameCount, setAnimFrameCount] = useState<number>(16);
  const [animPlaybackFps, setAnimPlaybackFps] = useState<number>(16);
  const [seed, setSeed] = useState<number>(() => initialSaved.current?.seed ?? 719341);
  const [seedInput, setSeedInput] = useState<string>(() =>
    String(initialSaved.current?.seed ?? 719341)
  );
  const [liveUpdate, setLiveUpdate] = useState<boolean>(true);
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(true);

  const [isGenerating, setIsGenerating] = useState(false);
  const [isExporting, setIsExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);
  const [webglError, setWebglError] = useState<string | null>(null);
  const [canvasKey, setCanvasKey] = useState(0);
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
  const exportErrorTimerRef = useRef<number | null>(null);
  const animPhaseRef = useRef<number>(0);
  const animBakeCancelledRef = useRef<boolean>(false);
  const animBakeIdRef = useRef<number>(0);
  const animRefineTimerRef = useRef<number | null>(null);
  const weatherGrassTimerRef = useRef<number | null>(null);
  const splitDragCleanupRef = useRef<(() => void) | null>(null);
  const pbrSnapshotsRef = useRef<PbrSnapshotSet | null>(null);
  const pbrAnimFramesRef = useRef<PbrSnapshotSet[] | null>(null);
  const viewportCameraRef = useRef<ViewportCameraState | null>(null);
  const displayedStagePxRef = useRef<number>(1024);
  const [isCrispPixels, setIsCrispPixels] = useState<boolean>(
    () => 1024 >= (initialSaved.current?.resolution ?? DEFAULT_RESOLUTION) * 0.96
  );
  const contextLossTimesRef = useRef<number[]>([]);
  const contextRestoreTimerRef = useRef<number | null>(null);
  const prevTiledChannelSigRef = useRef<string>('');
  const undoStackRef = useRef<WorkspaceHistoryEntry[]>([]);
  const redoStackRef = useRef<WorkspaceHistoryEntry[]>([]);
  const lastHistoryTagRef = useRef<{ tag: string; ts: number }>({ tag: '', ts: 0 });

  const showExportError = useCallback((message: string) => {
    setExportError(message);
    if (exportErrorTimerRef.current !== null) {
      window.clearTimeout(exportErrorTimerRef.current);
    }
    exportErrorTimerRef.current = window.setTimeout(() => {
      exportErrorTimerRef.current = null;
      setExportError(null);
    }, 6500);
  }, []);

  const replacePbrSnapshots = useCallback((next: PbrSnapshotSet | null) => {
    const prev = pbrSnapshotsRef.current;
    if (prev && prev !== next) {
      disposePbrSnapshotSet(prev);
    }
    pbrSnapshotsRef.current = next;
    setPbrSnapshots(next);
  }, []);

  const replacePbrAnimFrames = useCallback((next: PbrSnapshotSet[] | null) => {
    const prev = pbrAnimFramesRef.current;
    if (prev && prev !== next) {
      disposePbrSnapshotList(prev);
    }
    pbrAnimFramesRef.current = next;
    latestRef.current.pbrAnimFrames = next;
    setPbrAnimFrames(next);
  }, []);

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
    pbrAnimFrames,
    animPhase,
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
    pbrAnimFrames,
    animPhase,
    animFrameCount,
    animPlaybackFps,
  };

  const captureWorkspaceSnapshot = useCallback((): WorkspaceHistoryEntry => {
    const st = latestRef.current;
    return {
      params: { ...st.params },
      style: st.textureStyle,
      resolution: st.resolution,
      tile: st.tile,
      seed: st.seed,
    };
  }, []);

  const pushHistoryBeforeChange = useCallback(
    (tag: string, coalesceMs = 0) => {
      const now = performance.now();
      const last = lastHistoryTagRef.current;
      if (coalesceMs > 0 && last.tag === tag && now - last.ts < coalesceMs) {
        last.ts = now;
        return;
      }
      lastHistoryTagRef.current = { tag, ts: now };
      undoStackRef.current.push(captureWorkspaceSnapshot());
      if (undoStackRef.current.length > MAX_HISTORY_ENTRIES) {
        undoStackRef.current.shift();
      }
      redoStackRef.current = [];
      setCanUndo(undoStackRef.current.length > 0);
      setCanRedo(false);
    },
    [captureWorkspaceSnapshot]
  );

  const handleViewportCameraChange = useCallback((cam: ViewportCameraState) => {
    viewportCameraRef.current = cam;
    engineRef.current?.setViewportCamera(cam);
    const effDpr = Math.min(2, Math.max(1, cam.dpr || 1));
    const nextStagePx = Math.round(cam.fitSide * cam.zoom * effDpr);
    displayedStagePxRef.current = nextStagePx;
    const st = latestRef.current;
    const nextCrisp = nextStagePx / Math.max(1, st.tileGrid) >= st.resolution * 0.96;
    setIsCrispPixels((prev) => (prev === nextCrisp ? prev : nextCrisp));
  }, []);

  useEffect(() => {
    const nextCrisp = displayedStagePxRef.current / Math.max(1, tileGrid) >= resolution * 0.96;
    setIsCrispPixels((prev) => (prev === nextCrisp ? prev : nextCrisp));
  }, [resolution, tileGrid]);

  // Debounced workspace persistence (avoids synchronous JSON.stringify/disk thrashing during 120Hz slider drags)
  useEffect(() => {
    const saveNow = () => {
      try {
        const cur = latestRef.current;
        const payload: SavedGrassWorkspace = {
          params: cur.params,
          activePresetId: cur.activePresetId,
          lockedParams: Array.from(cur.lockedParams),
          enabledMaps: cur.enabledMaps,
          style: cur.textureStyle,
          resolution: cur.resolution,
          tile: cur.tile,
          seed: cur.seed,
        };
        localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
      } catch {
        // Ignore quota errors
      }
    };
    const timerId = window.setTimeout(saveNow, 280);
    window.addEventListener('pagehide', saveNow);
    return () => {
      window.clearTimeout(timerId);
      window.removeEventListener('pagehide', saveNow);
    };
  }, [params, activePresetId, lockedParams, enabledMaps, textureStyle, resolution, tile, seed]);

  // Release offscreen 3D PBR canvases & active listeners cleanly on unmount
  useEffect(() => {
    return () => {
      splitDragCleanupRef.current?.();
      splitDragCleanupRef.current = null;
      if (exportErrorTimerRef.current !== null) {
        window.clearTimeout(exportErrorTimerRef.current);
        exportErrorTimerRef.current = null;
      }
      disposePbrSnapshotSet(pbrSnapshotsRef.current);
      pbrSnapshotsRef.current = null;
      disposePbrSnapshotList(pbrAnimFramesRef.current);
      pbrAnimFramesRef.current = null;
    };
  }, []);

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
    if (animRefineTimerRef.current !== null) {
      window.clearTimeout(animRefineTimerRef.current);
      animRefineTimerRef.current = null;
    }
    if (weatherGrassTimerRef.current !== null) {
      window.clearTimeout(weatherGrassTimerRef.current);
      weatherGrassTimerRef.current = null;
    }
    pendingScopeRef.current = null;
  }, []);

  const refresh3DSnapshots = useCallback((immediate = false, forceForLibrary = false) => {
    const captureNow = () => {
      const engine = engineRef.current;
      const st = latestRef.current;
      if (
        !engine ||
        (!st.view3D && !st.viewBlend && !forceForLibrary) ||
        st.animBaking ||
        engine.getCurrentWorkResolution() === 0
      ) {
        return;
      }
      const snapSize = st.view3D ? st.resolution : Math.min(512, Math.max(256, st.resolution));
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
          anim: { active: st.animActive, phase: animPhaseRef.current },
        },
        snapSize
      );
      if (snaps) {
        replacePbrSnapshots(snaps);
        publishMaterialSnapshot({
          id: 'grass',
          maps: snaps,
          style: st.textureStyle,
          resolution: st.resolution,
          tile: st.tile,
          seed: st.seed,
        });
      }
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
  }, [publishMaterialSnapshot, replacePbrSnapshots]);

  const executeRender = useCallback(
    (opts: {
      scope: LayerDirtyScope | 'all';
      style: TextureStyle;
      params: GrassParams;
      resolution: TextureResolution;
      workResolution?: number;
      seed: number;
      tile: boolean;
      anim?: AnimationRenderState;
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
        anim: opts.anim ?? { active: curView.animActive, phase: animPhaseRef.current },
      };

      renderHandleRef.current = engine.renderDirty({
        scope: opts.scope,
        style: opts.style,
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
          if (latestRef.current.view3D || latestRef.current.viewBlend) {
            refresh3DSnapshots(false);
          } else if (opts.scope === 'all') {
            refresh3DSnapshots(false, true);
          }
          opts.onDone?.();
        },
      });
    },
    [refresh3DSnapshots]
  );

  const runFullGenerate = useCallback(
    (opts: {
      style: TextureStyle;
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
        style: opts.style,
        params: opts.params,
        resolution: opts.resolution,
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
      curStyle: TextureStyle,
      curRes: TextureResolution,
      curSeed: number,
      curTile: boolean
    ) => {
      const engine = engineRef.current;
      if (!engine) return;
      const scope = SLIDER_BY_KEY[key].scope;
      const isWindDampingWeather =
        (key === 'wetness' || key === 'rainPuddles' || key === 'frostSnow') &&
        (nextParams.windStrength > 0 || latestRef.current.animActive);

      const isTiled8k = engine.isTiled8kResolution(curRes);

      // Ultra-fast (<2ms even at 4K!) single-layer GPU updates: run immediately for <= 4K.
      // At 8K, route through the 1280px interactive scrub + debounced chunked 8K refinement
      // so transient scratch FBOs stay small and never spike unified RAM on iPad/mobile.
      if (!isTiled8k && (scope === 'composite' || scope === 'clover' || scope === 'ground')) {
        const curWorkRes =
          engine.getCurrentWorkResolution() ||
          Math.max(512, Math.min(curRes, engine.getMaxResolution()));
        executeRender({
          scope,
          style: curStyle,
          params: nextParams,
          resolution: curRes,
          workResolution: curWorkRes,
          seed: curSeed,
          tile: curTile,
          showProgressUi: false,
        });

        // Two-stage live weather scrubbing: keep dragging 60-120 FPS via instant composite,
        // then smoothly settle grass/plant wind-mobility damping 140ms after drag pauses!
        if (isWindDampingWeather) {
          if (weatherGrassTimerRef.current !== null) {
            window.clearTimeout(weatherGrassTimerRef.current);
          }
          weatherGrassTimerRef.current = window.setTimeout(() => {
            weatherGrassTimerRef.current = null;
            const st = latestRef.current;
            const eng = engineRef.current;
            if (!eng) return;
            const settleRes =
              eng.getCurrentWorkResolution() ||
              Math.max(512, Math.min(st.resolution, eng.getMaxResolution()));
            executeRender({
              scope: 'grass',
              style: st.textureStyle,
              params: st.params,
              resolution: st.resolution,
              workResolution: settleRes,
              seed: st.seed,
              tile: st.tile,
              showProgressUi: false,
            });
          }, 140);
        }
        return;
      }

      // Grass / Lighting / Terrain (and 8K interactive scrub) updates: coalesce rapid drag ticks into 1 RAF pass.
      pendingScopeRef.current = mergeScopes(pendingScopeRef.current, scope);

      if (scrubRafRef.current === null) {
        scrubRafRef.current = requestAnimationFrame(() => {
          scrubRafRef.current = null;
          const mergedScope = pendingScopeRef.current ?? 'grass';
          pendingScopeRef.current = null;
          const st = latestRef.current;
          const maxGpuRes = engine.getMaxResolution();
          const targetPreviewRes = Math.max(512, Math.min(st.resolution, maxGpuRes));
          const stIsTiled8k = engine.isTiled8kResolution(st.resolution);

          let interactiveRes: number = targetPreviewRes;
          if (stIsTiled8k) {
            interactiveRes = 1280;
          } else if (st.textureStyle === 'raw') {
            interactiveRes = Math.min(targetPreviewRes, 1280);
          } else {
            interactiveRes = targetPreviewRes > 2048 ? 1536 : targetPreviewRes;
          }

          executeRender({
            scope: mergedScope,
            style: st.textureStyle,
            params: st.params,
            resolution: st.resolution,
            workResolution: interactiveRes,
            seed: st.seed,
            tile: st.tile,
            showProgressUi: false,
          });

          if (interactiveRes < targetPreviewRes) {
            if (fullResTimerRef.current !== null) {
              window.clearTimeout(fullResTimerRef.current);
            }
            const refineDelay = stIsTiled8k ? 220 : st.textureStyle === 'raw' ? 185 : 145;
            fullResTimerRef.current = window.setTimeout(() => {
              fullResTimerRef.current = null;
              const latest = latestRef.current;
              executeRender({
                scope: 'all',
                style: latest.textureStyle,
                params: latest.params,
                resolution: latest.resolution,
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
        if (viewportCameraRef.current) {
          engine.setViewportCamera(viewportCameraRef.current);
        }
        engineRef.current = engine;
        setWebglError(null);
        const st = latestRef.current;
        executeRender({
          scope: 'all',
          style: st.textureStyle,
          params: st.params,
          resolution: st.resolution,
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
      if (contextRestoreTimerRef.current !== null) {
        window.clearTimeout(contextRestoreTimerRef.current);
        contextRestoreTimerRef.current = null;
      }
      animBakeCancelledRef.current = true;
      animBakeIdRef.current++;
      clearScheduledWork();
      renderHandleRef.current?.cancel();
      setAnimPlaying(false);
      setAnimBaking(false);
      setAnimBakeProgress(null);
      setAnimBakedReady(false);
      setAnimBakeStale(false);
      replacePbrAnimFrames(null);
      setAnimBaked3DReady(false);
      setAnimBaked3DStale(false);
      setAnimBaked3DResolution(0);
      setIsGenerating(false);
      setProgressVisible(false);

      // Circuit-breaker: prevent repeated context-loss/restore blink loops on constrained devices
      const now = Date.now();
      contextLossTimesRef.current = contextLossTimesRef.current.filter((t) => now - t < 15000);
      contextLossTimesRef.current.push(now);

      if (contextLossTimesRef.current.length >= 2) {
        setWebglError(
          'Graphics paused due to device memory pressure. Tap Retry Graphics or select a lower resolution to continue.'
        );
      } else {
        setWebglError('Graphics context was paused by the browser. Recovering…');
      }
    };
    const onContextRestored = () => {
      const now = Date.now();
      contextLossTimesRef.current = contextLossTimesRef.current.filter((t) => now - t < 15000);
      if (contextLossTimesRef.current.length >= 2) {
        // Do not auto-restart into a crash loop; let user tap Retry Graphics or lower resolution
        return;
      }
      if (contextRestoreTimerRef.current !== null) {
        window.clearTimeout(contextRestoreTimerRef.current);
      }
      contextRestoreTimerRef.current = window.setTimeout(() => {
        contextRestoreTimerRef.current = null;
        initEngine();
      }, 350);
    };

    canvas.addEventListener('webglcontextlost', onContextLost, false);
    canvas.addEventListener('webglcontextrestored', onContextRestored, false);
    initEngine();

    return () => {
      if (contextRestoreTimerRef.current !== null) {
        window.clearTimeout(contextRestoreTimerRef.current);
        contextRestoreTimerRef.current = null;
      }
      canvas.removeEventListener('webglcontextlost', onContextLost);
      canvas.removeEventListener('webglcontextrestored', onContextRestored);
      animBakeCancelledRef.current = true;
      animBakeIdRef.current++;
      clearScheduledWork();
      renderHandleRef.current?.cancel();
      engineRef.current?.dispose();
      engineRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [canvasKey]);

  // Instant <0.5ms GPU update when cycling grid or seams (works natively on baked animation frames too!)
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine) return;
    const st = latestRef.current;
    if (st.animBakedReady && !st.animBakeStale && st.animActive && engine.hasBakedAnimation()) {
      const bakedCount = engine.getBakedFrameCount();
      const idx =
        Math.floor((((animPhaseRef.current % 1) + 1) % 1) * bakedCount) % bakedCount;
      engine.presentBakedFrame(idx, { tileGrid, showSeams }, st.resolution);
      return;
    }
    if (engine.getCurrentWorkResolution() === 0) return;
    engine.compositeToCanvas(st.textureStyle, st.params, st.resolution, st.seed, st.tile, {
      tileGrid,
      showSeams,
      mapChannel: st.mapChannel,
      splitChannel: st.compareMode === 'pbr' ? st.compareChannel : null,
      splitPos: st.splitPos,
      anim: { active: st.animActive, phase: animPhaseRef.current },
    });
  }, [tileGrid, showSeams]);

  // Instant <0.5ms GPU composite update when switching PBR map channel or live split compare
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || engine.getCurrentWorkResolution() === 0) return;
    const st = latestRef.current;
    if (st.animBaking) return;
    if (st.animBakedReady && !st.animBakeStale && st.animActive) {
      // Baked frames contain the previously selected map/split; pause and show live channel until re-baked
      setAnimPlaying(false);
      latestRef.current.animPlaying = false;
      setAnimBakeStale(true);
      latestRef.current.animBakeStale = true;
    }

    const wantSplit = compareMode === 'pbr' ? compareChannel : null;
    const channelSig = `${st.resolution}|${mapChannel}|${wantSplit ?? 'none'}`;
    const channelSelectionChanged = prevTiledChannelSigRef.current !== channelSig;
    prevTiledChannelSigRef.current = channelSig;

    if (
      engine.isTiled8kResolution(st.resolution) &&
      channelSelectionChanged &&
      !engine.hasTiledAtlasFor(st.resolution, mapChannel, wantSplit)
    ) {
      executeRender({
        scope: 'all',
        style: st.textureStyle,
        params: st.params,
        resolution: st.resolution,
        seed: st.seed,
        tile: st.tile,
        showProgressUi: true,
      });
      return;
    }

    engine.compositeToCanvas(st.textureStyle, st.params, st.resolution, st.seed, st.tile, {
      tileGrid: st.tileGrid,
      showSeams: st.showSeams,
      mapChannel,
      splitChannel: wantSplit,
      splitPos,
      anim: { active: st.animActive, phase: animPhaseRef.current },
    });
  }, [mapChannel, compareMode, compareChannel, splitPos, executeRender]);

  // Cancel any in-progress bake and optionally clear cached VRAM / 3D PBR frames
  const invalidateBakedAnimation = useCallback((clearCache: boolean) => {
    animBakeCancelledRef.current = true;
    animBakeIdRef.current++;
    setAnimBaking(false);
    setAnimBakeProgress(null);
    setAnimPlaying(false);
    latestRef.current.animBaking = false;
    latestRef.current.animPlaying = false;

    if (clearCache) {
      engineRef.current?.clearBakedAnimation();
      setAnimBakedReady(false);
      setAnimBakeStale(false);
      setAnimBakedResolution(0);
      replacePbrAnimFrames(null);
      setAnimBaked3DReady(false);
      setAnimBaked3DStale(false);
      setAnimBaked3DResolution(0);
      latestRef.current.animBakedReady = false;
      latestRef.current.animBakeStale = false;
      latestRef.current.animBaked3DReady = false;
      latestRef.current.animBaked3DStale = false;
    } else {
      if (latestRef.current.animBakedReady) {
        setAnimBakeStale(true);
        latestRef.current.animBakeStale = true;
      }
      if (latestRef.current.animBaked3DReady) {
        setAnimBaked3DStale(true);
        latestRef.current.animBaked3DStale = true;
      }
    }
  }, [replacePbrAnimFrames]);

  // Off-screen GPU frame baker: renders all N loop frames to 2D VRAM textures OR 5-map 3D PBR frames
  const startBakeLoop = useCallback(
    async (overrides?: {
      frameCount?: number;
      autoPlay?: boolean;
      target3D?: boolean;
    }) => {
      const engine = engineRef.current;
      if (!engine || isExporting) return;

      const myBakeId = ++animBakeIdRef.current;
      animBakeCancelledRef.current = false;
      clearScheduledWork();
      renderHandleRef.current?.cancel();

      const st = latestRef.current;
      const frameCount = overrides?.frameCount ?? st.animFrameCount;
      const autoPlay = overrides?.autoPlay ?? true;
      const bakeFor3D = overrides?.target3D ?? st.view3D;

      setAnimPlaying(false);
      setAnimActive(true);
      setAnimBaking(true);
      setAnimBakeProgress({ frame: 1, totalFrames: frameCount, pct: 0 });
      latestRef.current.animPlaying = false;
      latestRef.current.animActive = true;
      latestRef.current.animBaking = true;

      if (bakeFor3D) {
        const frames = await engine.bakePbrAnimationLoop({
          style: st.textureStyle,
          params: { ...st.params },
          resolution: st.resolution,
          frameCount,
          seed: st.seed,
          tile: st.tile,
          tickScope: getAnimationTickScope(st.params),
          restoreView: {
            tileGrid: st.tileGrid,
            showSeams: st.showSeams,
            mapChannel: st.mapChannel,
            splitChannel: st.compareMode === 'pbr' ? st.compareChannel : null,
            splitPos: st.splitPos,
            anim: { active: true, phase: animPhaseRef.current },
          },
          onProgress: (info) => {
            if (animBakeIdRef.current !== myBakeId || animBakeCancelledRef.current) return;
            setAnimBakeProgress(info);
          },
          isCancelled: () =>
            animBakeCancelledRef.current || animBakeIdRef.current !== myBakeId,
        });

        if (animBakeIdRef.current !== myBakeId) {
          disposePbrSnapshotList(frames);
          return;
        }

        setAnimBaking(false);
        setAnimBakeProgress(null);
        latestRef.current.animBaking = false;

        if (frames && frames.length > 0 && !animBakeCancelledRef.current) {
          const bakedCount = frames.length;
          const bakedRes = frames[0].albedo.width;
          const startIdx =
            Math.floor((((animPhaseRef.current % 1) + 1) % 1) * bakedCount) % bakedCount;

          replacePbrAnimFrames(frames);
          setAnimBaked3DReady(true);
          setAnimBaked3DStale(false);
          setAnimBaked3DResolution(bakedRes);
          setAnimPhase(startIdx / bakedCount);
          animPhaseRef.current = startIdx / bakedCount;
          latestRef.current.animBaked3DReady = true;
          latestRef.current.animBaked3DStale = false;
          latestRef.current.animPhase = startIdx / bakedCount;

          if (autoPlay) {
            setAnimPlaying(true);
            latestRef.current.animPlaying = true;
          }
        } else {
          disposePbrSnapshotList(frames);
          // Bake cancelled or failed — keep current 3D static maps clean
          const cur = latestRef.current;
          const hasExisting3D = Boolean(cur.pbrAnimFrames && cur.pbrAnimFrames.length > 0);
          setAnimBaked3DReady(hasExisting3D);
          latestRef.current.animBaked3DReady = hasExisting3D;
          if (!hasExisting3D) {
            setAnimBaked3DResolution(0);
            setAnimBaked3DStale(false);
            refresh3DSnapshots(true);
          }
        }
        return;
      }

      const ok = await engine.bakeAnimationLoop({
        style: st.textureStyle,
        params: { ...st.params },
        resolution: st.resolution,
        frameCount,
        seed: st.seed,
        tile: st.tile,
        tickScope: getAnimationTickScope(st.params),
        view: {
          tileGrid: st.tileGrid,
          showSeams: st.showSeams,
          mapChannel: st.mapChannel,
          splitChannel: st.compareMode === 'pbr' ? st.compareChannel : null,
          splitPos: st.splitPos,
        },
        onProgress: (info) => {
          if (animBakeIdRef.current !== myBakeId || animBakeCancelledRef.current) return;
          setAnimBakeProgress(info);
        },
        isCancelled: () =>
          animBakeCancelledRef.current || animBakeIdRef.current !== myBakeId,
      });

      if (animBakeIdRef.current !== myBakeId) return;

      setAnimBaking(false);
      setAnimBakeProgress(null);
      latestRef.current.animBaking = false;

      if (ok && !animBakeCancelledRef.current && engine.hasBakedAnimation()) {
        const cur = latestRef.current;
        const bakedCount = engine.getBakedFrameCount();
        const bakedRes = engine.getBakedResolution();
        const startIdx =
          Math.floor((((animPhaseRef.current % 1) + 1) % 1) * bakedCount) % bakedCount;

        setAnimBakedReady(true);
        setAnimBakeStale(false);
        setAnimBakedResolution(bakedRes);
        setAnimPhase(startIdx / bakedCount);
        animPhaseRef.current = startIdx / bakedCount;
        latestRef.current.animBakedReady = true;
        latestRef.current.animBakeStale = false;
        latestRef.current.animPhase = startIdx / bakedCount;

        engine.presentBakedFrame(
          startIdx,
          { tileGrid: cur.tileGrid, showSeams: cur.showSeams },
          cur.resolution
        );

        if (autoPlay) {
          setAnimPlaying(true);
          latestRef.current.animPlaying = true;
        }
      } else {
        // Bake cancelled or failed — restore clean viewport frame
        setAnimBakedReady(engine.hasBakedAnimation());
        latestRef.current.animBakedReady = engine.hasBakedAnimation();
        if (!engine.hasBakedAnimation()) {
          setAnimBakedResolution(0);
          setAnimBakeStale(false);
          const cur = latestRef.current;
          executeRender({
            scope: 'all',
            style: cur.textureStyle,
            params: cur.params,
            resolution: cur.resolution,
            seed: cur.seed,
            tile: cur.tile,
            anim: { active: cur.animActive, phase: animPhaseRef.current },
            showProgressUi: false,
          });
        }
      }
    },
    [isExporting, clearScheduledWork, executeRender, refresh3DSnapshots, replacePbrAnimFrames]
  );

  const handleCancelBake = useCallback(() => {
    animBakeCancelledRef.current = true;
    renderHandleRef.current?.cancel();
  }, []);

  // Zero-stutter locked-FPS GPU playback loop (supports BOTH 2D VRAM cache & 3D 5-map PBR cache!)
  useEffect(() => {
    if (!animPlaying || animBaking || isExporting) {
      return;
    }
    const engine = engineRef.current;
    const is3DLoop = view3D;
    if (is3DLoop) {
      if (!animBaked3DReady || !pbrAnimFrames || pbrAnimFrames.length === 0) return;
    } else {
      if (!animBakedReady || !engine || !engine.hasBakedAnimation()) return;
    }

    let cancelled = false;
    let rafId = 0;
    let lastTs = performance.now();
    const bakedCount = is3DLoop
      ? pbrAnimFrames!.length
      : engine!.getBakedFrameCount();
    let lastPresentedIdx = -1;

    const initIdx =
      Math.floor((((animPhaseRef.current % 1) + 1) % 1) * bakedCount) % bakedCount;
    if (!is3DLoop && engine) {
      engine.presentBakedFrame(
        initIdx,
        { tileGrid: latestRef.current.tileGrid, showSeams: latestRef.current.showSeams },
        latestRef.current.resolution
      );
    } else {
      setAnimPhase(initIdx / bakedCount);
    }
    lastPresentedIdx = initIdx;

    const tick = (now: number) => {
      if (cancelled) return;
      const dt = Math.min(0.1, Math.max(0, (now - lastTs) / 1000));
      lastTs = now;

      const st = latestRef.current;
      const speed = Math.max(0.25, st.params.animSpeed ?? 1.0);
      const effectiveFps = Math.max(1, st.animPlaybackFps * speed);
      const loopSec = bakedCount / effectiveFps;

      animPhaseRef.current = (animPhaseRef.current + dt / loopSec) % 1;
      const idx = Math.floor(animPhaseRef.current * bakedCount) % bakedCount;

      if (idx !== lastPresentedIdx) {
        lastPresentedIdx = idx;
        if (!is3DLoop && engine) {
          engine.presentBakedFrame(
            idx,
            { tileGrid: st.tileGrid, showSeams: st.showSeams },
            st.resolution
          );
        }
        setAnimPhase(idx / bakedCount);
      }

      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
    };
  }, [animPlaying, animBaking, animBakedReady, animBaked3DReady, pbrAnimFrames, view3D, isExporting]);

  const renderSingleAnimPose = useCallback(
    (phase: number, active: boolean, immediateFullRes = false) => {
      const engine = engineRef.current;
      if (!engine) return;
      const st = latestRef.current;
      const maxGpu = engine.getMaxResolution();
      const targetPreview = Math.max(512, Math.min(st.resolution, maxGpu));
      const isTiled8k = engine.isTiled8kResolution(st.resolution);
      const fastWorkRes = immediateFullRes
        ? isTiled8k
          ? undefined
          : targetPreview
        : getAnimPreviewWorkRes(st.textureStyle, st.resolution, maxGpu);

      executeRender({
        scope: immediateFullRes && isTiled8k ? 'all' : getAnimationTickScope(st.params),
        style: st.textureStyle,
        params: st.params,
        resolution: st.resolution,
        workResolution: fastWorkRes,
        seed: st.seed,
        tile: st.tile,
        anim: { active, phase },
        showProgressUi: immediateFullRes,
      });

      if (!immediateFullRes && fastWorkRes !== undefined && fastWorkRes < targetPreview) {
        if (animRefineTimerRef.current !== null) {
          window.clearTimeout(animRefineTimerRef.current);
        }
        animRefineTimerRef.current = window.setTimeout(() => {
          animRefineTimerRef.current = null;
          const latest = latestRef.current;
          if (latest.animPlaying || latest.animBaking) return;
          executeRender({
            scope: 'all',
            style: latest.textureStyle,
            params: latest.params,
            resolution: latest.resolution,
            seed: latest.seed,
            tile: latest.tile,
            anim: { active: latest.animActive, phase: animPhaseRef.current },
            showProgressUi: true,
          });
        }, 160);
      }
    },
    [executeRender]
  );

  const handleToggleAnimPlay = useCallback(() => {
    const st = latestRef.current;
    const engine = engineRef.current;
    if (st.animBaking) {
      handleCancelBake();
      return;
    }
    if (st.animPlaying) {
      setAnimPlaying(false);
      latestRef.current.animPlaying = false;
      return;
    }
    if (st.view3D) {
      if (
        st.animBaked3DReady &&
        !st.animBaked3DStale &&
        st.pbrAnimFrames &&
        st.pbrAnimFrames.length > 0
      ) {
        setAnimActive(true);
        setAnimPlaying(true);
        latestRef.current.animActive = true;
        latestRef.current.animPlaying = true;
        return;
      }
      void startBakeLoop({ autoPlay: true, target3D: true });
      return;
    }
    // In 2D view: if we already have a fresh baked loop in VRAM, start zero-latency playback immediately!
    if (st.animBakedReady && !st.animBakeStale && engine?.hasBakedAnimation()) {
      setAnimActive(true);
      setAnimPlaying(true);
      latestRef.current.animActive = true;
      latestRef.current.animPlaying = true;
      return;
    }
    // Otherwise bake all frames cleanly off-screen first, then auto-play!
    void startBakeLoop({ autoPlay: true, target3D: false });
  }, [handleCancelBake, startBakeLoop]);

  const handleScrubAnimPhase = useCallback(
    (nextPhase: number) => {
      const st = latestRef.current;
      if (st.animBaking) return;
      const wrapped = ((nextPhase % 1) + 1) % 1;
      setAnimPlaying(false);
      setAnimActive(true);
      setAnimPhase(wrapped);
      animPhaseRef.current = wrapped;
      latestRef.current.animPlaying = false;
      latestRef.current.animActive = true;
      latestRef.current.animPhase = wrapped;

      if (st.view3D) {
        if (
          st.animBaked3DReady &&
          !st.animBaked3DStale &&
          st.pbrAnimFrames &&
          st.pbrAnimFrames.length > 0
        ) {
          return;
        }
        renderSingleAnimPose(wrapped, true, false);
        return;
      }

      const engine = engineRef.current;
      if (st.animBakedReady && !st.animBakeStale && engine?.hasBakedAnimation()) {
        const bakedCount = engine.getBakedFrameCount();
        const idx = Math.floor(wrapped * bakedCount) % bakedCount;
        engine.presentBakedFrame(
          idx,
          { tileGrid: st.tileGrid, showSeams: st.showSeams },
          st.resolution
        );
        return;
      }

      renderSingleAnimPose(wrapped, true, false);
    },
    [renderSingleAnimPose]
  );

  const handleStepAnimFrame = useCallback(
    (delta: number) => {
      const st = latestRef.current;
      if (st.animBaking) return;
      const engine = engineRef.current;
      const useBaked3D = Boolean(
        st.view3D &&
          st.animBaked3DReady &&
          !st.animBaked3DStale &&
          st.pbrAnimFrames &&
          st.pbrAnimFrames.length > 0
      );
      const useBaked2D = Boolean(
        !st.view3D && st.animBakedReady && !st.animBakeStale && engine?.hasBakedAnimation()
      );
      const count = useBaked3D
        ? st.pbrAnimFrames!.length
        : useBaked2D && engine
          ? engine.getBakedFrameCount()
          : Math.max(1, st.animFrameCount);
      const curIdx =
        st.animActive || useBaked2D || useBaked3D
          ? Math.floor((((animPhaseRef.current % 1) + 1) % 1) * count)
          : delta > 0
            ? -1
            : 0;
      const nextIdx = (((curIdx + delta) % count) + count) % count;
      const nextPhase = nextIdx / count;

      setAnimPlaying(false);
      setAnimActive(true);
      setAnimPhase(nextPhase);
      animPhaseRef.current = nextPhase;
      latestRef.current.animPlaying = false;
      latestRef.current.animActive = true;
      latestRef.current.animPhase = nextPhase;

      if (useBaked3D) {
        return;
      }
      if (useBaked2D && engine) {
        engine.presentBakedFrame(
          nextIdx,
          { tileGrid: st.tileGrid, showSeams: st.showSeams },
          st.resolution
        );
        return;
      }
      renderSingleAnimPose(nextPhase, true, false);
    },
    [renderSingleAnimPose]
  );

  const handleChangeAnimFrameCount = useCallback(
    (count: number) => {
      if (count === latestRef.current.animFrameCount) return;
      const wasPlaying = latestRef.current.animPlaying;
      const hadBake2D = latestRef.current.animBakedReady;
      const hadBake3D = latestRef.current.animBaked3DReady;
      setAnimFrameCount(count);
      latestRef.current.animFrameCount = count;
      if (wasPlaying) {
        void startBakeLoop({
          frameCount: count,
          autoPlay: true,
          target3D: latestRef.current.view3D,
        });
      } else {
        if (hadBake2D) {
          setAnimBakeStale(true);
          latestRef.current.animBakeStale = true;
        }
        if (hadBake3D) {
          setAnimBaked3DStale(true);
          latestRef.current.animBaked3DStale = true;
        }
      }
    },
    [startBakeLoop]
  );

  const handleResetAnimPose = useCallback(() => {
    invalidateBakedAnimation(true);
    setAnimActive(false);
    setAnimPhase(0);
    animPhaseRef.current = 0;
    latestRef.current.animActive = false;
    latestRef.current.animPhase = 0;
    const cur = latestRef.current;
    executeRender({
      scope: 'all',
      style: cur.textureStyle,
      params: cur.params,
      resolution: cur.resolution,
      seed: cur.seed,
      tile: cur.tile,
      anim: { active: false, phase: 0 },
      showProgressUi: true,
    });
  }, [invalidateBakedAnimation, executeRender]);

  const pinCurrentAsSnapshotA = useCallback(() => {
    const engine = engineRef.current;
    if (!engine || engine.getCurrentWorkResolution() === 0) return;
    const st = latestRef.current;
    if (!engine.isTiledAtlasActive()) {
      // Composite without GPU split so the pinned snapshot is a clean full-frame A reference
      engine.compositeToCanvas(st.textureStyle, st.params, st.resolution, st.seed, st.tile, {
        tileGrid: st.tileGrid,
        showSeams: st.showSeams,
        mapChannel: st.mapChannel,
        splitChannel: null,
        splitPos: 0.5,
        anim: { active: st.animActive, phase: animPhaseRef.current },
      });
    }
    try {
      const dataUrl = engine.captureSnapshotDataUrl(1024);
      if (!dataUrl) return;
      const styleInfo = TEXTURE_STYLE_BY_KEY[st.textureStyle];
      const chInfo = PBR_MAP_CHANNEL_BY_ID[st.mapChannel];
      setSnapshotA({
        dataUrl,
        label: `${styleInfo.shortLabel} · ${formatResolutionLabel(st.resolution)} · ${chInfo.shortLabel}`,
        pixelated: true,
      });
    } catch {
      // Ignore canvas readback errors
    }
  }, []);

  const handleToggleCompare = useCallback(() => {
    setView3D(false);
    setViewBlend(false);
    latestRef.current.viewBlend = false;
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
    latestRef.current.view3D = false;
    setCompareMode('off');
    setAnimPlaying(false);
    latestRef.current.animPlaying = false;
    setViewBlend((v) => {
      const next = !v;
      latestRef.current.viewBlend = next;
      return next;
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
    const pointerId = e.pointerId;
    try {
      target.setPointerCapture(pointerId);
    } catch {
      // Ignore synthetic/detached pointer capture errors
    }

    splitDragCleanupRef.current?.();

    const updateFromClientX = (clientX: number) => {
      const rect = stageWrapRef.current?.getBoundingClientRect();
      if (!rect || rect.width <= 0) return;
      const pct = Math.max(0.02, Math.min(0.98, (clientX - rect.left) / rect.width));
      setSplitPos(pct);
    };
    updateFromClientX(e.clientX);

    const onMove = (ev: PointerEvent) => {
      if (ev.pointerId !== pointerId) return;
      updateFromClientX(ev.clientX);
    };
    const cleanup = () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
      try {
        if (target.hasPointerCapture(pointerId)) {
          target.releasePointerCapture(pointerId);
        }
      } catch {
        // Ignore capture release errors
      }
      if (splitDragCleanupRef.current === cleanup) {
        splitDragCleanupRef.current = null;
      }
    };
    const onUp = (ev: PointerEvent) => {
      if (ev.pointerId !== pointerId) return;
      cleanup();
    };
    splitDragCleanupRef.current = cleanup;
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
  }, []);

  // Capture fresh 5-map PBR set immediately when entering 3D or Blend preview mode
  useEffect(() => {
    if (view3D || viewBlend) {
      refresh3DSnapshots(true);
    }
  }, [view3D, viewBlend, refresh3DSnapshots]);

  const applyHistoryEntry = useCallback(
    (entry: WorkspaceHistoryEntry) => {
      invalidateBakedAnimation(true);
      const nextParams = { ...DEFAULT_PARAMS, ...entry.params };
      latestRef.current.params = nextParams;
      latestRef.current.textureStyle = entry.style;
      latestRef.current.resolution = entry.resolution;
      latestRef.current.seed = entry.seed;
      latestRef.current.seedInput = String(entry.seed);
      latestRef.current.tile = entry.tile;
      latestRef.current.activePresetId = null;

      setParams(nextParams);
      setTextureStyle(entry.style);
      setResolution(entry.resolution);
      setSeed(entry.seed);
      setSeedInput(String(entry.seed));
      setTile(entry.tile);
      setActivePresetId(null);

      runFullGenerate({
        style: entry.style,
        params: nextParams,
        resolution: entry.resolution,
        seed: entry.seed,
        tile: entry.tile,
      });
    },
    [invalidateBakedAnimation, runFullGenerate]
  );

  const handleUndo = useCallback(() => {
    if (latestRef.current.isExporting) return;
    const prev = undoStackRef.current.pop();
    if (!prev) return;
    redoStackRef.current.push(captureWorkspaceSnapshot());
    if (redoStackRef.current.length > MAX_HISTORY_ENTRIES) {
      redoStackRef.current.shift();
    }
    lastHistoryTagRef.current = { tag: '', ts: 0 };
    setCanUndo(undoStackRef.current.length > 0);
    setCanRedo(redoStackRef.current.length > 0);
    applyHistoryEntry(prev);
  }, [applyHistoryEntry, captureWorkspaceSnapshot]);

  const handleRedo = useCallback(() => {
    if (latestRef.current.isExporting) return;
    const next = redoStackRef.current.pop();
    if (!next) return;
    undoStackRef.current.push(captureWorkspaceSnapshot());
    if (undoStackRef.current.length > MAX_HISTORY_ENTRIES) {
      undoStackRef.current.shift();
    }
    lastHistoryTagRef.current = { tag: '', ts: 0 };
    setCanUndo(undoStackRef.current.length > 0);
    setCanRedo(redoStackRef.current.length > 0);
    applyHistoryEntry(next);
  }, [applyHistoryEntry, captureWorkspaceSnapshot]);

  const handleToggleLockParam = useCallback((key: ParamKey) => {
    setLockedParams((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      latestRef.current.lockedParams = next;
      return next;
    });
  }, []);

  const handleUnlockAllParams = useCallback(() => {
    const empty = new Set<ParamKey>();
    latestRef.current.lockedParams = empty;
    setLockedParams(empty);
  }, []);

  const handleRandomizeParams = useCallback(() => {
    if (latestRef.current.isExporting) return;
    pushHistoryBeforeChange('randomize');
    invalidateBakedAnimation(true);
    const st = latestRef.current;
    const nextParams = randomizeGrassParams(st.params, st.textureStyle, st.lockedParams);
    latestRef.current.params = nextParams;
    latestRef.current.activePresetId = null;
    setParams(nextParams);
    setActivePresetId(null);
    runFullGenerate({
      style: st.textureStyle,
      params: nextParams,
      resolution: st.resolution,
      seed: st.seed,
      tile: st.tile,
    });
  }, [invalidateBakedAnimation, pushHistoryBeforeChange, runFullGenerate]);

  const handleChangeParam = useCallback(
    (key: ParamKey, value: number) => {
      const st = latestRef.current;
      pushHistoryBeforeChange(`param:${key}`, 360);
      const prev = st.params;
      let next: GrassParams;
      if (key === 'timeOfDay') {
        const todOverrides = computeTimeOfDayOverrides(value);
        next = { ...prev, timeOfDay: value };
        for (const k of TIME_OF_DAY_CONTROLLED_KEYS) {
          if (!st.lockedParams.has(k)) {
            next[k] = todOverrides[k];
          }
        }
      } else {
        next = { ...prev, [key]: value };
      }
      latestRef.current.params = next;
      latestRef.current.activePresetId = null;
      setActivePresetId(null);
      setParams(next);

      // Playback Speed adjusts baked playback live without re-baking!
      if (key === 'animSpeed') {
        return;
      }

      // Any other parameter edit pauses playback & marks existing baked loops stale
      if (
        st.animPlaying ||
        st.animBaking ||
        st.animBakedReady ||
        st.animBaked3DReady
      ) {
        invalidateBakedAnimation(false);
      }

      // Nudging a wind modulation slider while on static pose activates a visible wind pose immediately
      if (ANIM_PARAM_KEYS.has(key) && !latestRef.current.animActive) {
        const previewPhase = 0.25;
        animPhaseRef.current = previewPhase;
        latestRef.current.animActive = true;
        latestRef.current.animPhase = previewPhase;
        setAnimActive(true);
        setAnimPhase(previewPhase);
      }

      if (st.liveUpdate) {
        scheduleIncrementalUpdate(key, next, st.textureStyle, st.resolution, st.seed, st.tile);
      }
    },
    [scheduleIncrementalUpdate, invalidateBakedAnimation, pushHistoryBeforeChange]
  );

  const handleResetParam = useCallback(
    (key: ParamKey) => {
      const st = latestRef.current;
      pushHistoryBeforeChange(`reset:${key}`);
      const next: GrassParams = { ...st.params, [key]: DEFAULT_PARAMS[key] };
      if (key === 'timeOfDay') {
        for (const k of TIME_OF_DAY_CONTROLLED_KEYS) {
          if (!st.lockedParams.has(k)) {
            next[k] = DEFAULT_PARAMS[k];
          }
        }
      }
      latestRef.current.params = next;
      latestRef.current.activePresetId = null;
      setActivePresetId(null);
      setParams(next);

      if (key === 'animSpeed') {
        return;
      }
      if (
        st.animPlaying ||
        st.animBaking ||
        st.animBakedReady ||
        st.animBaked3DReady
      ) {
        invalidateBakedAnimation(false);
      }
      if (st.liveUpdate) {
        scheduleIncrementalUpdate(key, next, st.textureStyle, st.resolution, st.seed, st.tile);
      }
    },
    [scheduleIncrementalUpdate, invalidateBakedAnimation, pushHistoryBeforeChange]
  );

  const handleResetAll = useCallback(() => {
    pushHistoryBeforeChange('resetAll');
    invalidateBakedAnimation(true);
    setAnimActive(false);
    setAnimPhase(0);
    animPhaseRef.current = 0;
    latestRef.current.animActive = false;
    latestRef.current.animPhase = 0;
    const nextParams = { ...DEFAULT_PARAMS };
    latestRef.current.params = nextParams;
    latestRef.current.activePresetId = null;
    setParams(nextParams);
    setActivePresetId(null);
    const st = latestRef.current;
    runFullGenerate({
      style: st.textureStyle,
      params: nextParams,
      resolution: st.resolution,
      seed: st.seed,
      tile: st.tile,
    });
  }, [runFullGenerate, invalidateBakedAnimation, pushHistoryBeforeChange]);

  // Clean 4K Raw 12:00 studio starting point (pure grass: no plants, animation, clouds, water, or bare soil)
  const handleInit = useCallback(() => {
    pushHistoryBeforeChange('init');
    invalidateBakedAnimation(true);
    const initParams = buildInitGrassParams();
    const initStyle: TextureStyle = 'raw';
    const initRes: TextureResolution = 4096;
    const initTile = false;

    animPhaseRef.current = 0;
    latestRef.current.params = initParams;
    latestRef.current.textureStyle = initStyle;
    latestRef.current.resolution = initRes;
    latestRef.current.seed = INIT_GRASS_SEED;
    latestRef.current.tile = initTile;
    latestRef.current.tileGrid = 1;
    latestRef.current.mapChannel = 'albedo';
    latestRef.current.view3D = false;
    latestRef.current.compareMode = 'off';
    latestRef.current.animActive = false;
    latestRef.current.animPhase = 0;

    setParams(initParams);
    setTextureStyle(initStyle);
    setResolution(initRes);
    setSeed(INIT_GRASS_SEED);
    setSeedInput(String(INIT_GRASS_SEED));
    setTile(initTile);
    setTileGrid(1);
    setMapChannel('albedo');
    const resetMaps = { ...DEFAULT_ENABLED_MAPS };
    latestRef.current.enabledMaps = resetMaps;
    setEnabledMaps(resetMaps);
    setView3D(false);
    setCompareMode('off');
    setAnimActive(false);
    setAnimPhase(0);
    latestRef.current.activePresetId = null;
    setActivePresetId(null);

    runFullGenerate({
      style: initStyle,
      params: initParams,
      resolution: initRes,
      seed: INIT_GRASS_SEED,
      tile: initTile,
    });
  }, [runFullGenerate, invalidateBakedAnimation, pushHistoryBeforeChange]);

  // Direct style switcher: Raw | Painterly | Stylized
  const handleSelectStyle = useCallback(
    (nextStyle: TextureStyle) => {
      if (nextStyle === latestRef.current.textureStyle) return;
      pushHistoryBeforeChange('style');
      invalidateBakedAnimation(true);
      const st = latestRef.current;

      latestRef.current.textureStyle = nextStyle;
      latestRef.current.activePresetId = null;
      setTextureStyle(nextStyle);
      setActivePresetId(null);

      runFullGenerate({
        style: nextStyle,
        params: st.params,
        resolution: st.resolution,
        seed: st.seed,
        tile: st.tile,
      });
    },
    [runFullGenerate, invalidateBakedAnimation, pushHistoryBeforeChange]
  );

  // Custom User Preset handlers (Create, Load, Rename, Overwrite, Duplicate, Favorite, Delete, JSON Import/Export)
  const handleSavePreset = useCallback((name: string, favorite: boolean, thumbnail: string) => {
    const st = latestRef.current;
    const id = `preset_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
    const entry: UserPreset<GrassParams> = {
      id,
      tabId: 'grass',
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
      const next = sortUserPresets([entry, ...prev]);
      saveAllUserPresetsForTab('grass', next);
      return next;
    });
    latestRef.current.activePresetId = id;
    setActivePresetId(id);
  }, []);

  const handleSelectUserPreset = useCallback(
    (preset: UserPreset<GrassParams>) => {
      pushHistoryBeforeChange('preset');
      invalidateBakedAnimation(true);
      const mergedParams = { ...DEFAULT_PARAMS, ...preset.params };
      const restoredStyle = migrateLegacyStyle(preset.style, preset.detailLevel);
      const restoredRes = clampResolution(preset.resolution);

      latestRef.current.params = mergedParams;
      latestRef.current.textureStyle = restoredStyle;
      latestRef.current.resolution = restoredRes;
      latestRef.current.seed = preset.seed;
      latestRef.current.seedInput = String(preset.seed);
      latestRef.current.tile = preset.tile;
      latestRef.current.activePresetId = preset.id;

      setParams(mergedParams);
      setTextureStyle(restoredStyle);
      setResolution(restoredRes);
      setSeed(preset.seed);
      setSeedInput(String(preset.seed));
      setTile(preset.tile);
      setActivePresetId(preset.id);

      runFullGenerate({
        style: restoredStyle,
        params: mergedParams,
        resolution: restoredRes,
        seed: preset.seed,
        tile: preset.tile,
      });
    },
    [runFullGenerate, invalidateBakedAnimation, pushHistoryBeforeChange]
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
    if (latestRef.current.activePresetId === id) {
      latestRef.current.activePresetId = null;
    }
    setActivePresetId((cur) => (cur === id ? null : cur));
  }, []);

  const handleRenamePreset = useCallback((id: string, nextName: string) => {
    const cleaned = nextName.trim().slice(0, 36);
    if (!cleaned) return;
    setPresets((prev) => {
      const next = prev.map((p) => (p.id === id ? { ...p, name: cleaned } : p));
      saveAllUserPresetsForTab('grass', next);
      return next;
    });
  }, []);

  const handleOverwritePreset = useCallback((id: string, thumbnail: string) => {
    const st = latestRef.current;
    setPresets((prev) => {
      const next = prev.map((p) =>
        p.id === id
          ? {
              ...p,
              params: { ...st.params },
              style: st.textureStyle,
              resolution: st.resolution,
              seed: st.seed,
              tile: st.tile,
              thumbnail: thumbnail || p.thumbnail,
            }
          : p
      );
      saveAllUserPresetsForTab('grass', next);
      return next;
    });
    latestRef.current.activePresetId = id;
    setActivePresetId(id);
  }, []);

  const handleDuplicatePreset = useCallback((source: UserPreset<GrassParams>) => {
    const id = `preset_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
    const copyName = `${source.name.slice(0, 29)} (Copy)`;
    const copy: UserPreset<GrassParams> = {
      id,
      tabId: 'grass',
      name: copyName,
      favorite: false,
      thumbnail: source.thumbnail,
      swatchColors: source.swatchColors,
      params: { ...DEFAULT_PARAMS, ...source.params },
      seed: source.seed,
      tile: source.tile,
      resolution: source.resolution,
      style: migrateLegacyStyle(source.style, source.detailLevel),
      createdAt: Date.now(),
    };
    setPresets((prev) => {
      const next = sortUserPresets([copy, ...prev]);
      saveAllUserPresetsForTab('grass', next);
      return next;
    });
  }, []);

  const handleExportPresetsJson = useCallback(() => {
    const json = exportPresetsToJson(presets);
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.download = `grass_presets_${new Date().toISOString().slice(0, 10)}.json`;
    link.href = url;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 5000);
  }, [presets]);

  const handleImportPresetsJson = useCallback(
    (jsonText: string): { importedCount: number; error?: string } => {
      try {
        const existingIds = new Set(presets.map((p) => p.id));
        const { imported } = parseImportedPresetsJson(jsonText, 'grass', existingIds);
        if (imported.length === 0) {
          return { importedCount: 0 };
        }
        setPresets((prev) => {
          const next = sortUserPresets([...imported, ...prev]);
          saveAllUserPresetsForTab('grass', next);
          return next;
        });
        return { importedCount: imported.length };
      } catch (err) {
        return {
          importedCount: 0,
          error: err instanceof Error ? err.message : 'Invalid preset JSON file',
        };
      }
    },
    [presets]
  );

  const handleRequestThumbnail = useCallback(() => {
    const engine = engineRef.current;
    if (!engine) return '';
    const st = latestRef.current;
    return engine.withSingleTileFrame(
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
      (canvas) => captureCanvasThumbnail(canvas, 128, st.resolution <= 256)
    );
  }, []);

  const handleSelectResolution = useCallback(
    (nextRes: TextureResolution) => {
      const st = latestRef.current;
      if (nextRes === st.resolution) return;
      pushHistoryBeforeChange('resolution');
      invalidateBakedAnimation(true);
      latestRef.current.resolution = nextRes;
      setResolution(nextRes);
      runFullGenerate({
        style: st.textureStyle,
        params: st.params,
        resolution: nextRes,
        seed: st.seed,
        tile: st.tile,
        scope: 'composite',
      });
    },
    [runFullGenerate, invalidateBakedAnimation, pushHistoryBeforeChange]
  );

  const handleToggleTile = useCallback(() => {
    pushHistoryBeforeChange('tile');
    invalidateBakedAnimation(true);
    const st = latestRef.current;
    const nextTile = !st.tile;
    latestRef.current.tile = nextTile;
    setTile(nextTile);
    runFullGenerate({
      style: st.textureStyle,
      params: st.params,
      resolution: st.resolution,
      seed: st.seed,
      tile: nextTile,
    });
  }, [runFullGenerate, invalidateBakedAnimation, pushHistoryBeforeChange]);

  const handleCommitSeed = useCallback(() => {
    const st = latestRef.current;
    const parsed = parseInt(st.seedInput, 10);
    const valid = Number.isFinite(parsed) && parsed > 0 ? parsed : 719341;
    if (valid === st.seed) {
      setSeedInput(String(valid));
      return;
    }
    pushHistoryBeforeChange('seed');
    invalidateBakedAnimation(true);
    latestRef.current.seed = valid;
    latestRef.current.seedInput = String(valid);
    setSeed(valid);
    setSeedInput(String(valid));
    runFullGenerate({
      style: st.textureStyle,
      params: st.params,
      resolution: st.resolution,
      seed: valid,
      tile: st.tile,
    });
  }, [runFullGenerate, invalidateBakedAnimation, pushHistoryBeforeChange]);

  const handleNewSeed = useCallback(() => {
    pushHistoryBeforeChange('seed');
    invalidateBakedAnimation(true);
    const st = latestRef.current;
    const nextSeed = Math.floor(Math.random() * 900000) + 100000;
    latestRef.current.seed = nextSeed;
    latestRef.current.seedInput = String(nextSeed);
    setSeed(nextSeed);
    setSeedInput(String(nextSeed));
    runFullGenerate({
      style: st.textureStyle,
      params: st.params,
      resolution: st.resolution,
      seed: nextSeed,
      tile: st.tile,
    });
  }, [runFullGenerate, invalidateBakedAnimation, pushHistoryBeforeChange]);

  const handleStop = useCallback(() => {
    invalidateBakedAnimation(false);
    clearScheduledWork();
    renderHandleRef.current?.cancel();
    setIsGenerating(false);
    setProgressVisible(false);
  }, [clearScheduledWork, invalidateBakedAnimation]);

  const triggerSingleMapDownload = useCallback(
    (
      formatOptions: ExportFormatOptions = DEFAULT_EXPORT_FORMAT_OPTIONS,
      exportKeyOverride?: ExportMapKey
    ) => {
      const engine = engineRef.current;
      const st = latestRef.current;
      if (!engine || st.isExporting) return;
      invalidateBakedAnimation(false);

      const snapStyle = st.textureStyle;
      const snapParams = { ...st.params };
      const snapRes = st.resolution;
      const snapSeed = st.seed;
      const snapTile = st.tile;

      const triggerBlobDownload = async () => {
        exportCancelledRef.current = false;
        setExportError(null);
        setIsExporting(true);
        latestRef.current.isExporting = true;
        const activeCh = latestRef.current.mapChannel;
        const exportKey: ExportMapKey = exportKeyOverride ?? activeCh;
        const showExportProgress =
          snapRes >= 2048 ||
          engine.isTiled8kResolution(snapRes) ||
          formatOptions.format === 'png16' ||
          formatOptions.format === 'tga' ||
          exportKey === 'packed';
        const resTag = formatResolutionLabel(snapRes);
        const packInfo = CHANNEL_PACK_BY_ID[formatOptions.channelPack];
        const needsAlpha = exportKey === 'packed' && packInfo.needsAlpha;
        const ext = getExportExtension(formatOptions.format, needsAlpha);

        if (showExportProgress) {
          setProgressVisible(true);
          setProgress({
            label: `Exporting ${resTag} ${ext.toUpperCase()}`,
            pct: 5,
            renderedBlades: 0,
            totalBlades: 0,
          });
        }

        try {
          const tileTag = snapTile ? '_tile' : '';
          let chTag = '';
          if (exportKey === 'packed') {
            chTag = `_${packInfo.fileSuffix || 'ORM'}`;
          } else if (exportKey === 'normal') {
            chTag = formatOptions.normalConvention === 'directx' ? '_normal_dx' : '_normal';
          } else if (exportKey !== 'albedo') {
            chTag = `_${exportKey}`;
          }
          const bitTag = formatOptions.format === 'png16' ? '_16bit' : '';
          const filename = `grass_${snapStyle}_${resTag}${chTag}${bitTag}${tileTag}_seed${snapSeed}.${ext}`;

          const blob = await engine.exportPNGBlob(
            snapStyle,
            snapParams,
            snapRes,
            snapSeed,
            snapTile,
            {
              tileGrid: latestRef.current.tileGrid,
              showSeams: latestRef.current.showSeams,
              mapChannel: activeCh,
              splitChannel: null,
              splitPos: latestRef.current.splitPos,
              anim: { active: latestRef.current.animActive, phase: animPhaseRef.current },
            },
            (pct) => {
              setProgress({
                label: `Exporting ${resTag} ${ext.toUpperCase()}`,
                pct,
                renderedBlades: 0,
                totalBlades: 0,
              });
            },
            () => exportCancelledRef.current,
            formatOptions,
            exportKeyOverride
          );
          if (exportCancelledRef.current) return;
          if (!blob) {
            showExportError(
              `Export failed at ${resTag}. Try PNG/TGA or a lower resolution if device memory is constrained.`
            );
            return;
          }
          const url = URL.createObjectURL(blob);
          const link = document.createElement('a');
          link.download = filename;
          link.href = url;
          document.body.appendChild(link);
          link.click();
          link.remove();
          window.setTimeout(() => URL.revokeObjectURL(url), 5000);
        } catch (err) {
          if (!exportCancelledRef.current) {
            showExportError(
              err instanceof Error ? err.message : 'Export failed due to memory limits.'
            );
          }
        } finally {
          setIsExporting(false);
          latestRef.current.isExporting = false;
          exportCancelledRef.current = false;
          if (showExportProgress) {
            hideProgressTimerRef.current = window.setTimeout(() => {
              setProgressVisible(false);
            }, 400);
          }
        }
      };

      const expectedWorkRes = Math.max(512, Math.min(snapRes, engine.getMaxResolution()));

      if (
        !engine.isTiled8kResolution(snapRes) &&
        snapRes <= engine.getMaxResolution() &&
        engine.getCurrentWorkResolution() < expectedWorkRes
      ) {
        runFullGenerate({
          style: snapStyle,
          params: snapParams,
          resolution: snapRes,
          seed: snapSeed,
          tile: snapTile,
          onDone: () => {
            void triggerBlobDownload();
          },
        });
      } else {
        void triggerBlobDownload();
      }
    },
    [runFullGenerate, invalidateBakedAnimation, showExportError]
  );

  const handleDownload = useCallback(
    (formatOptions: ExportFormatOptions = DEFAULT_EXPORT_FORMAT_OPTIONS) => {
      triggerSingleMapDownload(formatOptions);
    },
    [triggerSingleMapDownload]
  );

  const handleDownloadPacked = useCallback(
    (formatOptions: ExportFormatOptions = DEFAULT_EXPORT_FORMAT_OPTIONS) => {
      if (formatOptions.channelPack === 'none') return;
      triggerSingleMapDownload(formatOptions, 'packed');
    },
    [triggerSingleMapDownload]
  );

  const handleCancelExport = useCallback(() => {
    exportCancelledRef.current = true;
    renderHandleRef.current?.cancel();
  }, []);

  const handleDownloadFlipbook = useCallback(
    async (
      frameCount: number,
      _fps: number,
      formatOptions: ExportFormatOptions = DEFAULT_EXPORT_FORMAT_OPTIONS
    ) => {
      const engine = engineRef.current;
      if (!engine || latestRef.current.isExporting) return;

      const totalFrames = Math.max(2, Math.round(frameCount));
      invalidateBakedAnimation(false);
      clearScheduledWork();
      renderHandleRef.current?.cancel();
      exportCancelledRef.current = false;
      setExportError(null);
      setIsExporting(true);
      latestRef.current.isExporting = true;
      setProgressVisible(true);

      const snap = {
        params: { ...latestRef.current.params },
        style: latestRef.current.textureStyle,
        resolution: latestRef.current.resolution,
        seed: latestRef.current.seed,
        tile: latestRef.current.tile,
        mapChannel: latestRef.current.mapChannel,
      };
      const animTickScope = getAnimationTickScope(snap.params);
      const resTag = formatResolutionLabel(snap.resolution);
      const tileTag = snap.tile ? '_tile' : '';
      const chTag =
        snap.mapChannel === 'albedo'
          ? ''
          : snap.mapChannel === 'normal' && formatOptions.normalConvention === 'directx'
            ? '_normal_dx'
            : `_${snap.mapChannel}`;
      // Use PNG8 for intermediate flipbook frame bitmaps (respecting DirectX normal convention)
      const frameOpts: ExportFormatOptions = {
        ...formatOptions,
        format: 'png8',
      };

      let assembler: FlipbookSheetAssembler | null = null;
      try {
        assembler = new FlipbookSheetAssembler(
          snap.resolution,
          totalFrames,
          snap.resolution <= 256
        );
        const { cols, rows } = assembler.layout;

        for (let f = 0; f < totalFrames; f++) {
          if (exportCancelledRef.current) break;
          const phase = f / totalFrames;
          const label = `Flipbook ${f + 1}/${totalFrames} · ${TEXTURE_STYLE_BY_KEY[snap.style].shortLabel} ${resTag}`;
          setProgress({
            label,
            pct: Math.round((f / totalFrames) * 95),
            renderedBlades: 0,
            totalBlades: 0,
          });

          const maps = await engine.renderAndExportPbrMaps(
            snap.style,
            snap.params,
            snap.resolution,
            snap.seed,
            snap.tile,
            [snap.mapChannel],
            (itemPct) => {
              const overall = Math.min(
                96,
                Math.round(((f + itemPct / 100) / totalFrames) * 95)
              );
              setProgress({
                label,
                pct: overall,
                renderedBlades: 0,
                totalBlades: 0,
              });
            },
            () => exportCancelledRef.current,
            { active: true, phase },
            f > 0,
            animTickScope,
            frameOpts
          );

          if (exportCancelledRef.current) break;
          const frameBlob = maps[snap.mapChannel];
          if (frameBlob) {
            await assembler.drawFrameBlob(f, frameBlob);
          }
        }

        if (!exportCancelledRef.current) {
          setProgress({
            label: `Encoding ${cols}×${rows} flipbook…`,
            pct: 98,
            renderedBlades: 0,
            totalBlades: 0,
          });
          const sheetBlob = await assembler.toPngBlob();
          if (sheetBlob) {
            const filename = `grass_${snap.style}_${resTag}_flipbook_${cols}x${rows}_${totalFrames}f${chTag}${tileTag}_seed${snap.seed}.png`;
            const url = URL.createObjectURL(sheetBlob);
            const link = document.createElement('a');
            link.download = filename;
            link.href = url;
            document.body.appendChild(link);
            link.click();
            link.remove();
            window.setTimeout(() => URL.revokeObjectURL(url), 10000);
            setProgress({
              label: `Saved ${cols}×${rows} flipbook`,
              pct: 100,
              renderedBlades: 0,
              totalBlades: 0,
            });
          } else {
            showExportError(
              'Flipbook sheet exceeded browser canvas limits. Try fewer frames or a lower resolution.'
            );
          }
        }
      } catch (err) {
        if (!exportCancelledRef.current) {
          showExportError(
            err instanceof Error
              ? err.message
              : 'Flipbook export failed due to browser canvas/memory limits.'
          );
        }
      } finally {
        assembler?.dispose();
        setIsExporting(false);
        latestRef.current.isExporting = false;
        exportCancelledRef.current = false;
        const cur = latestRef.current;
        executeRender({
          scope: 'all',
          style: cur.textureStyle,
          params: cur.params,
          resolution: cur.resolution,
          seed: cur.seed,
          tile: cur.tile,
          anim: { active: cur.animActive, phase: animPhaseRef.current },
          showProgressUi: false,
          onDone: () => {
            hideProgressTimerRef.current = window.setTimeout(() => {
              setProgressVisible(false);
            }, 500);
          },
        });
      }
    },
    [clearScheduledWork, executeRender, invalidateBakedAnimation, showExportError]
  );

  const handleDownloadZip = useCallback(
    async (
      targets: BatchExportTarget[],
      channels: PbrMapChannel[],
      animation: AnimationExportOptions,
      formatOptions: ExportFormatOptions = DEFAULT_EXPORT_FORMAT_OPTIONS
    ) => {
      const engine = engineRef.current;
      if (!engine || latestRef.current.isExporting || targets.length === 0) return;

      const includePacked = formatOptions.channelPack !== 'none';
      const packInfo = CHANNEL_PACK_BY_ID[formatOptions.channelPack];
      const exportKeys: ExportMapKey[] = [
        ...(channels.length > 0 ? channels : includePacked ? [] : (['albedo'] as PbrMapChannel[])),
        ...(includePacked ? (['packed'] as const) : []),
      ];
      if (exportKeys.length === 0) return;

      const includeMapSuffix = exportKeys.length > 1 || exportKeys[0] !== 'albedo';
      const keyFileTag = (key: ExportMapKey): string => {
        if (key === 'packed') return packInfo.fileSuffix || 'ORM';
        if (key === 'normal' && formatOptions.normalConvention === 'directx') {
          return 'normal_dx';
        }
        return key;
      };
      const keyNeedsAlpha = (key: ExportMapKey): boolean =>
        key === 'packed' && packInfo.needsAlpha;
      const keyExt = (key: ExportMapKey): string =>
        getExportExtension(formatOptions.format, keyNeedsAlpha(key));

      invalidateBakedAnimation(false);
      clearScheduledWork();
      renderHandleRef.current?.cancel();
      exportCancelledRef.current = false;
      setExportError(null);
      setIsExporting(true);
      latestRef.current.isExporting = true;
      setProgressVisible(true);

      const snapshot = {
        params: { ...latestRef.current.params },
        style: latestRef.current.textureStyle,
        resolution: latestRef.current.resolution,
        seed: latestRef.current.seed,
        tile: latestRef.current.tile,
      };
      const animTickScope = getAnimationTickScope(snapshot.params);
      const styleInfo = TEXTURE_STYLE_BY_KEY[snapshot.style];
      const tileTag = snapshot.tile ? '_tile' : '';
      const bitTag = formatOptions.format === 'png16' ? '_16bit' : '';
      const entries: ZipEntryInput[] = [];

      try {
        if (!animation.enabled) {
          for (let i = 0; i < targets.length; i++) {
            if (exportCancelledRef.current) break;
            const t = targets[i];
            const resTag = formatResolutionLabel(t.resolution);
            const mapTag = exportKeys.length > 1 ? ` (${exportKeys.length} maps)` : '';
            const itemPrefix = `ZIP ${i + 1}/${targets.length} · ${styleInfo.shortLabel} ${resTag}${mapTag}`;

            setProgress({
              label: itemPrefix,
              pct: Math.round((i / targets.length) * 100),
              renderedBlades: 0,
              totalBlades: 0,
            });

            const mapBlobs = await engine.renderAndExportPbrMaps(
              snapshot.style,
              snapshot.params,
              t.resolution,
              snapshot.seed,
              snapshot.tile,
              exportKeys,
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
              () => exportCancelledRef.current,
              undefined,
              false,
              'grass',
              formatOptions
            );

            if (exportCancelledRef.current) break;

            for (const key of exportKeys) {
              const blob = mapBlobs[key];
              if (!blob) continue;
              const bytes = new Uint8Array(await blob.arrayBuffer());
              const tag = keyFileTag(key);
              const chSuffix = includeMapSuffix ? `_${tag}` : '';
              const ext = keyExt(key);
              const filename = `T${i}_grass_${snapshot.style}_${resTag}${chSuffix}${bitTag}${tileTag}_seed${snapshot.seed}.${ext}`;
              entries.push({ name: filename, data: bytes });
            }
          }
        } else {
          const totalFrames = Math.max(2, Math.round(animation.frameCount));
          const wantSequence = animation.format === 'sequence' || animation.format === 'both';
          const wantFlipbook = animation.format === 'flipbook' || animation.format === 'both';
          const needsBrowserDecode =
            wantSequence && wantFlipbook && formatOptions.format === 'tga';
          const grid = computeFlipbookGrid(totalFrames);
          const totalSteps = targets.length * totalFrames;
          let completedSteps = 0;

          const manifestTiers: Array<{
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
          }> = [];

          for (let i = 0; i < targets.length; i++) {
            if (exportCancelledRef.current) break;
            const t = targets[i];
            const resTag = formatResolutionLabel(t.resolution);
            const tierFolder = formatExportFolderName(i, snapshot.style, t.resolution);

            const assemblers: Partial<Record<ExportMapKey, FlipbookSheetAssembler>> = {};
            const seqFilesByChannel: Record<string, string[]> = {};
            for (const key of exportKeys) {
              const tag = keyFileTag(key);
              if (wantSequence) seqFilesByChannel[tag] = [];
              if (wantFlipbook) {
                assemblers[key] = new FlipbookSheetAssembler(
                  t.resolution,
                  totalFrames,
                  t.resolution <= 256,
                  keyNeedsAlpha(key)
                );
              }
            }

            try {
              for (let f = 0; f < totalFrames; f++) {
                if (exportCancelledRef.current) break;
                const phase = f / totalFrames;
                const stepLabel = `Res ${i + 1}/${targets.length} (${styleInfo.shortLabel} ${resTag}) · Frame ${f + 1}/${totalFrames}`;

                setProgress({
                  label: stepLabel,
                  pct: Math.min(98, Math.round((completedSteps / totalSteps) * 97)),
                  renderedBlades: 0,
                  totalBlades: 0,
                });

                const frameFormatOpts: ExportFormatOptions =
                  !wantSequence && wantFlipbook
                    ? { ...formatOptions, format: 'png8' }
                    : formatOptions;

                const mapBlobs = await engine.renderAndExportPbrMaps(
                  snapshot.style,
                  snapshot.params,
                  t.resolution,
                  snapshot.seed,
                  snapshot.tile,
                  exportKeys,
                  (itemPct) => {
                    const overall = Math.min(
                      98,
                      Math.round(((completedSteps + itemPct / 100) / totalSteps) * 97)
                    );
                    setProgress({
                      label: stepLabel,
                      pct: overall,
                      renderedBlades: 0,
                      totalBlades: 0,
                    });
                  },
                  () => exportCancelledRef.current,
                  { active: true, phase },
                  f > 0,
                  animTickScope,
                  frameFormatOpts
                );

                // If user requested BOTH TGA sequence AND PNG flipbook, extract browser-decodable PNG8 frames for flipbook
                const flipbookBlobs = needsBrowserDecode
                  ? await engine.renderAndExportPbrMaps(
                      snapshot.style,
                      snapshot.params,
                      t.resolution,
                      snapshot.seed,
                      snapshot.tile,
                      exportKeys,
                      undefined,
                      () => exportCancelledRef.current,
                      { active: true, phase },
                      true,
                      'composite',
                      { ...formatOptions, format: 'png8' }
                    )
                  : mapBlobs;

                if (exportCancelledRef.current) break;

                for (const key of exportKeys) {
                  const blob = mapBlobs[key];
                  const tag = keyFileTag(key);

                  if (wantSequence && blob) {
                    const bytes = new Uint8Array(await blob.arrayBuffer());
                    const framePath = formatSequenceFramePath({
                      tierFolder,
                      assetPrefix: 'grass',
                      channel: tag,
                      includeChannelSubfolder: exportKeys.length > 1,
                      frameIndex: f,
                      totalFrames,
                      ext: keyExt(key),
                    });
                    entries.push({ name: framePath, data: bytes });
                    seqFilesByChannel[tag].push(framePath);
                  }

                  const fbBlob = flipbookBlobs[key];
                  if (wantFlipbook && assemblers[key] && fbBlob) {
                    await assemblers[key]!.drawFrameBlob(f, fbBlob);
                  }
                }

                completedSteps++;
              }

              if (!exportCancelledRef.current) {
                const flipbookFiles: Record<string, string> = {};
                let sampleLayout: FlipbookSheetAssembler['layout'] | null = null;

                if (wantFlipbook) {
                  for (const key of exportKeys) {
                    const asm = assemblers[key];
                    if (!asm) continue;
                    const tag = keyFileTag(key);
                    sampleLayout = asm.layout;
                    const sheetBlob = await asm.toPngBlob();
                    if (!sheetBlob) continue;
                    const sheetBytes = new Uint8Array(await sheetBlob.arrayBuffer());
                    const sheetPath = formatFlipbookPath({
                      tierFolder,
                      assetPrefix: 'grass',
                      channel: tag,
                      includeChannelSuffix: includeMapSuffix,
                      cols: asm.layout.cols,
                      rows: asm.layout.rows,
                    });
                    entries.push({ name: sheetPath, data: sheetBytes });
                    flipbookFiles[tag] = sheetPath;
                  }
                }

                manifestTiers.push({
                  folder: tierFolder,
                  style: snapshot.style,
                  resolution: t.resolution,
                  frameCount: totalFrames,
                  ...(wantFlipbook && sampleLayout
                    ? {
                        flipbook: {
                          cols: sampleLayout.cols,
                          rows: sampleLayout.rows,
                          frameSize: sampleLayout.frameSize,
                          sheetWidth: sampleLayout.sheetWidth,
                          sheetHeight: sampleLayout.sheetHeight,
                          files: flipbookFiles,
                        },
                      }
                    : {}),
                  ...(wantSequence ? { sequence: seqFilesByChannel } : {}),
                });
              }
            } finally {
              for (const key of exportKeys) {
                assemblers[key]?.dispose();
              }
            }
          }

          if (!exportCancelledRef.current && entries.length > 0) {
            const manifest = {
              generator: 'Texture Generator',
              version: APP_VERSION,
              type: 'grass-wind-animation',
              style: snapshot.style,
              seamlessLoop: true,
              tileable: snapshot.tile,
              seed: snapshot.seed,
              frames: totalFrames,
              fps: animation.fps,
              format: animation.format,
              imageFormat: formatOptions.format,
              normalConvention: formatOptions.normalConvention,
              channelPack: formatOptions.channelPack,
              grid,
              pbrMaps: exportKeys.map(keyFileTag),
              resolutions: manifestTiers,
            };
            const manifestBytes = new TextEncoder().encode(
              `${JSON.stringify(manifest, null, 2)}\n`
            );
            entries.unshift({ name: 'manifest.json', data: manifestBytes });
          }
        }

        if (!exportCancelledRef.current && entries.length > 0) {
          const imgCount = animation.enabled ? entries.length - 1 : entries.length;
          setProgress({
            label: `Packing ${imgCount} files…`,
            pct: 99,
            renderedBlades: 0,
            totalBlades: 0,
          });
          const zipBlob = createZipBlob(entries);
          const pbrTag = exportKeys.length > 1 ? '_PBR' : '';
          const packTag = includePacked ? `_${packInfo.fileSuffix}` : '';
          const zipName = animation.enabled
            ? `grass_${snapshot.style}_anim_${animation.frameCount}f${pbrTag}${packTag}_${targets.length}Res${tileTag}_seed${snapshot.seed}.zip`
            : `grass_${snapshot.style}${pbrTag}${packTag}_${imgCount}x${tileTag}_seed${snapshot.seed}.zip`;
          const url = URL.createObjectURL(zipBlob);
          const link = document.createElement('a');
          link.download = zipName;
          link.href = url;
          document.body.appendChild(link);
          link.click();
          link.remove();
          window.setTimeout(() => URL.revokeObjectURL(url), 10000);
          setProgress({
            label: animation.enabled
              ? `Saved ${imgCount} animated textures`
              : `Saved ${imgCount} textures`,
            pct: 100,
            renderedBlades: 0,
            totalBlades: 0,
          });
        }
      } catch (err) {
        if (!exportCancelledRef.current) {
          showExportError(
            err instanceof Error
              ? err.message
              : 'ZIP pack export failed due to browser memory limits.'
          );
        }
      } finally {
        setIsExporting(false);
        latestRef.current.isExporting = false;
        exportCancelledRef.current = false;
        const cur = latestRef.current;
        executeRender({
          scope: 'all',
          style: cur.textureStyle,
          params: cur.params,
          resolution: cur.resolution,
          seed: cur.seed,
          tile: cur.tile,
          anim: { active: cur.animActive, phase: animPhaseRef.current },
          showProgressUi: false,
          onDone: () => {
            hideProgressTimerRef.current = window.setTimeout(() => {
              setProgressVisible(false);
            }, 500);
          },
        });
      }
    },
    [clearScheduledWork, executeRender, invalidateBakedAnimation, showExportError]
  );

  const handleCycleTileGrid = useCallback(() => {
    setTileGrid((cur) => {
      const next: TileGridSize = cur === 1 ? 2 : cur === 2 ? 3 : cur === 3 ? 4 : 1;
      latestRef.current.tileGrid = next;
      return next;
    });
  }, []);

  const handleToggle3D = useCallback(() => {
    const st = latestRef.current;
    const entering3D = !st.view3D;
    const wasPlaying = st.animPlaying;
    if (st.animBaking) handleCancelBake();
    setCompareMode('off');
    setViewBlend(false);
    latestRef.current.viewBlend = false;
    setView3D(entering3D);
    latestRef.current.view3D = entering3D;

    if (entering3D) {
      if (wasPlaying) {
        if (
          st.animBaked3DReady &&
          !st.animBaked3DStale &&
          st.pbrAnimFrames &&
          st.pbrAnimFrames.length > 0
        ) {
          return;
        }
        setAnimPlaying(false);
        latestRef.current.animPlaying = false;
        void startBakeLoop({ autoPlay: true, target3D: true });
      }
    } else if (wasPlaying) {
      if (
        st.animBakedReady &&
        !st.animBakeStale &&
        engineRef.current?.hasBakedAnimation()
      ) {
        return;
      }
      setAnimPlaying(false);
      latestRef.current.animPlaying = false;
    }
  }, [handleCancelBake, startBakeLoop]);

  // Global non-clashing keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target) {
        const tag = target.tagName;
        if (
          tag === 'INPUT' ||
          tag === 'TEXTAREA' ||
          tag === 'SELECT' ||
          target.isContentEditable
        ) {
          return;
        }
      }

      const mod = e.metaKey || e.ctrlKey;
      const key = e.key;
      const lower = key.toLowerCase();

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

      if (key === '?' || (e.shiftKey && key === '/')) {
        e.preventDefault();
        setShortcutsOpen((v) => !v);
        return;
      }

      if (key === 'Escape') {
        if (latestRef.current.shortcutsOpen) {
          setShortcutsOpen(false);
        } else if (latestRef.current.viewBlend) {
          setViewBlend(false);
          latestRef.current.viewBlend = false;
        } else if (latestRef.current.compareMode !== 'off') {
          setCompareMode('off');
        }
        return;
      }

      if (latestRef.current.shortcutsOpen) return;

      // Ignore single-key viewport shortcuts while any modal, dropdown menu, or preset picker is open
      if (document.querySelector('[role="dialog"], [role="menu"], [role="listbox"]')) {
        return;
      }

      if (key === 'Tab') {
        e.preventDefault();
        handleToggle3D();
        return;
      }

      if (e.shiftKey) return;

      if (key >= '1' && key <= '5') {
        const idx = Number(key) - 1;
        const ch = PBR_MAP_CHANNELS[idx];
        if (ch) {
          e.preventDefault();
          setView3D(false);
          latestRef.current.view3D = false;
          setViewBlend(false);
          latestRef.current.viewBlend = false;
          setMapChannel(ch.id);
          if (
            latestRef.current.compareMode === 'pbr' &&
            ch.id === latestRef.current.compareChannel
          ) {
            const fallback: PbrMapChannel = ch.id === 'albedo' ? 'normal' : 'albedo';
            setCompareChannel(fallback);
            latestRef.current.compareChannel = fallback;
          }
        }
        return;
      }

      if (key === ' ') {
        e.preventDefault();
        handleToggleAnimPlay();
        return;
      }

      if (key === '[') {
        e.preventDefault();
        handleStepAnimFrame(-1);
        return;
      }

      if (key === ']') {
        e.preventDefault();
        handleStepAnimFrame(1);
        return;
      }

      if (lower === 'c') {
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
        handleCycleTileGrid();
      } else if (lower === 'r') {
        e.preventDefault();
        handleRandomizeParams();
      } else if (lower === 's') {
        e.preventDefault();
        handleNewSeed();
      } else if (lower === 'b') {
        e.preventDefault();
        setSidebarOpen((v) => !v);
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    handleUndo,
    handleRedo,
    handleToggle3D,
    handleToggleAnimPlay,
    handleStepAnimFrame,
    handleToggleCompare,
    handleToggleBlend,
    handleToggleTile,
    handleCycleTileGrid,
    handleRandomizeParams,
    handleNewSeed,
  ]);

  const activeBakedReady = view3D ? animBaked3DReady : animBakedReady;
  const activeBakeStale = view3D ? animBaked3DStale : animBakeStale;
  const activeBakedResolution = view3D ? animBaked3DResolution : animBakedResolution;
  const active3DAnimCount =
    pbrAnimFrames && pbrAnimFrames.length > 0 ? pbrAnimFrames.length : animFrameCount;
  const active3DAnimFrameIdx =
    Math.floor((((animPhase % 1) + 1) % 1) * active3DAnimCount) % Math.max(1, active3DAnimCount);

  const animTransportBar = (
    <div
      data-no-pan="true"
      className="pointer-events-auto flex items-center gap-1.5 rounded-[9px] border border-[#223028] bg-[#0e1411]/92 px-2.5 py-1.5 shadow-[0_12px_32px_rgba(0,0,0,0.65)] backdrop-blur-md"
    >
      {animBaking ? (
        <>
          <span className="whitespace-nowrap text-[11px] font-medium text-[#e3ebe5]">
            {view3D ? 'Baking 3D' : 'Baking'}{' '}
            <span className="font-mono tabular-nums text-[#82d474]">
              {animBakeProgress?.frame ?? 1}/
              {animBakeProgress?.totalFrames ?? animFrameCount}
            </span>
          </span>
          <span className="hidden font-mono text-[10.5px] tabular-nums text-[#8a9b90] sm:inline">
            · {formatResolutionLabel(resolution)}
          </span>
          <div className="h-1.5 w-24 overflow-hidden rounded-full bg-white/12 sm:w-32">
            <div
              className="h-full rounded-full bg-gradient-to-r from-[#4b8f40] to-[#82d474] transition-[width] duration-100"
              style={{ width: `${animBakeProgress?.pct ?? 2}%` }}
            />
          </div>
          <span className="min-w-[30px] text-right font-mono text-[10.5px] tabular-nums text-[#82d474]">
            {animBakeProgress?.pct ?? 0}%
          </span>
          <button
            type="button"
            onClick={handleCancelBake}
            className="inline-flex h-6 cursor-pointer items-center gap-1 rounded-[5px] border border-[#e05d5d]/50 bg-[#e05d5d]/16 px-2 text-[11px] font-medium text-[#f08787] transition hover:bg-[#e05d5d]/24 whitespace-nowrap"
            title="Cancel animation bake"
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
            className={[
              'inline-flex h-6 cursor-pointer items-center gap-1 rounded-[5px] px-2 text-[11px] font-semibold transition whitespace-nowrap',
              animPlaying
                ? 'bg-[#66b858]/20 text-[#92e084] hover:bg-[#66b858]/30'
                : 'bg-[#66b858] text-[#081207] hover:bg-[#82d474]',
            ].join(' ')}
            title={
              animPlaying
                ? 'Pause baked loop'
                : activeBakedReady && !activeBakeStale
                  ? view3D
                    ? 'Play baked 3D PBR loop'
                    : 'Play baked loop'
                  : view3D
                    ? 'Bake 5-map 3D PBR loop & play'
                    : 'Bake loop frames & play'
            }
          >
            {animPlaying ? (
              <Pause className="h-3 w-3 fill-current" />
            ) : (
              <Play className="h-3 w-3 fill-current" />
            )}
            <span className="hidden sm:inline">
              {animPlaying
                ? 'Pause'
                : activeBakedReady && !activeBakeStale
                  ? 'Play'
                  : activeBakeStale
                    ? 'Re-bake'
                    : view3D
                      ? 'Bake 3D'
                      : 'Bake'}
            </span>
          </button>

          {activeBakedReady && activeBakeStale && (
            <button
              type="button"
              onClick={() => {
                void startBakeLoop({ autoPlay: true, target3D: view3D });
              }}
              className="inline-flex h-6 w-6 cursor-pointer items-center justify-center rounded-[5px] text-[#e6c97a] transition hover:bg-white/[0.06] sm:hidden"
              title="Re-bake loop with updated settings"
              aria-label="Re-bake loop"
            >
              <RefreshCw className="h-3 w-3" />
            </button>
          )}

          <button
            type="button"
            onClick={() => handleStepAnimFrame(-1)}
            className="inline-flex h-6 w-6 cursor-pointer items-center justify-center rounded-[5px] text-[#98a89d] transition hover:bg-white/[0.06] hover:text-[#e3ebe5]"
            title="Previous frame"
            aria-label="Previous frame"
          >
            <ChevronLeft className="h-3.5 w-3.5" />
          </button>

          <input
            type="range"
            min={0}
            max={Math.max(1, animFrameCount - 1)}
            step={1}
            value={Math.min(
              animFrameCount - 1,
              Math.floor((((animPhase % 1) + 1) % 1) * animFrameCount)
            )}
            onChange={(e) => {
              const f = parseInt(e.target.value, 10);
              handleScrubAnimPhase(f / Math.max(1, animFrameCount));
            }}
            aria-label="Scrub animation frame"
            className="studio-range w-24 sm:w-32"
          />

          <button
            type="button"
            onClick={() => handleStepAnimFrame(1)}
            className="inline-flex h-6 w-6 cursor-pointer items-center justify-center rounded-[5px] text-[#98a89d] transition hover:bg-white/[0.06] hover:text-[#e3ebe5]"
            title="Next frame"
            aria-label="Next frame"
          >
            <ChevronRight className="h-3.5 w-3.5" />
          </button>

          <span className="min-w-[44px] text-center font-mono text-[10.5px] tabular-nums text-[#82d474]">
            {formatFrameIndex(
              Math.min(
                animFrameCount - 1,
                Math.floor((((animPhase % 1) + 1) % 1) * animFrameCount)
              ),
              animFrameCount
            )}
            /{animFrameCount}
          </span>

          {activeBakedReady && !activeBakeStale && activeBakedResolution > 0 && (
            <span className="hidden font-mono text-[10px] tabular-nums text-[#7f9286] md:inline">
              · {formatResolutionLabel(activeBakedResolution as TextureResolution)}
            </span>
          )}

          <button
            type="button"
            onClick={handleResetAnimPose}
            className="inline-flex h-6 w-6 cursor-pointer items-center justify-center rounded-[5px] text-[#8a9b90] transition hover:bg-white/[0.06] hover:text-[#e3ebe5]"
            title="Exit animation & restore full-res static pose"
            aria-label="Reset animation pose"
          >
            <RotateCcw className="h-3 w-3" />
          </button>
        </>
      )}
    </div>
  );

  const handleToggleSidebar = useCallback(() => setSidebarOpen((v) => !v), []);
  const handleCloseSidebar = useCallback(() => setSidebarOpen(false), []);
  const handleToggleMapEnabled = useCallback((ch: PbrMapChannel) => {
    setEnabledMaps((prev) => {
      const next = { ...prev, [ch]: !prev[ch] };
      latestRef.current.enabledMaps = next;
      return next;
    });
  }, []);
  const handleGenerate = useCallback(() => {
    invalidateBakedAnimation(true);
    const st = latestRef.current;
    runFullGenerate({
      style: st.textureStyle,
      params: st.params,
      resolution: st.resolution,
      seed: st.seed,
      tile: st.tile,
    });
  }, [invalidateBakedAnimation, runFullGenerate]);
  const handleBakeLoop = useCallback(() => {
    void startBakeLoop({ autoPlay: true, target3D: latestRef.current.view3D });
  }, [startBakeLoop]);
  const handleOpenShortcuts = useCallback(() => setShortcutsOpen(true), []);
  const handleCloseShortcuts = useCallback(() => setShortcutsOpen(false), []);

  const handleDownloadFlipbookCb = useCallback(
    (frameCount: number, fps: number, formatOptions: ExportFormatOptions) => {
      void handleDownloadFlipbook(frameCount, fps, formatOptions);
    },
    [handleDownloadFlipbook]
  );
  const handleDownloadZipCb = useCallback(
    (
      targets: BatchExportTarget[],
      channels: PbrMapChannel[],
      animation: AnimationExportOptions,
      formatOptions: ExportFormatOptions
    ) => {
      void handleDownloadZip(targets, channels, animation, formatOptions);
    },
    [handleDownloadZip]
  );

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
      onBakeLoop: handleBakeLoop,
      onCancelBake: handleCancelBake,
      onScrubPhase: handleScrubAnimPhase,
      onStepFrame: handleStepAnimFrame,
      onChangeFrameCount: handleChangeAnimFrameCount,
      onChangePlaybackFps: setAnimPlaybackFps,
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
      handleBakeLoop,
      handleCancelBake,
      handleScrubAnimPhase,
      handleStepAnimFrame,
      handleChangeAnimFrameCount,
      handleResetAnimPose,
    ]
  );

  const toolbarState: GrassToolbarState = {
    textureStyle,
    resolution,
    mapChannel,
    enabledMaps,
    tile,
    tileGrid,
    showSeams,
    seedInput,
    isGenerating,
    isExporting,
    sidebarOpen,
    canUndo,
    canRedo,
    lockedCount: lockedParams.size,
    animFrameCount,
    animFps: animPlaybackFps,
    animActive: animActive || animBakedReady || animBaked3DReady,
    onToggleSidebar: handleToggleSidebar,
    onUndo: handleUndo,
    onRedo: handleRedo,
    onRandomizeParams: handleRandomizeParams,
    onOpenShortcuts: handleOpenShortcuts,
    onSelectStyle: handleSelectStyle,
    onSelectResolution: handleSelectResolution,
    onToggleTile: handleToggleTile,
    onCycleTileGrid: handleCycleTileGrid,
    onToggleSeams: setShowSeams,
    onChangeSeedInput: setSeedInput,
    onCommitSeed: handleCommitSeed,
    onNewSeed: handleNewSeed,
    onInit: handleInit,
    onGenerate: handleGenerate,
    onStop: handleStop,
    onDownload: handleDownload,
    onDownloadPacked: handleDownloadPacked,
    onDownloadFlipbook: handleDownloadFlipbookCb,
    onDownloadZip: handleDownloadZipCb,
    onCancelExport: handleCancelExport,
  };

  const isVoxel3DPixelated = resolution <= 512;

  return (
    <>
      {renderToolbar(toolbarState)}
      {shortcutsOpen && (
        <Suspense fallback={null}>
          <ShortcutsModal open={shortcutsOpen} onClose={handleCloseShortcuts} />
        </Suspense>
      )}

      <div className="relative flex min-h-0 flex-1 flex-col-reverse overflow-hidden md:flex-row">
        <StudioSidebar
          open={sidebarOpen}
          onClose={handleCloseSidebar}
          textureStyle={textureStyle}
          params={params}
          presets={presets}
          builtInPresets={BUILT_IN_GRASS_PRESETS}
          activePresetId={activePresetId}
          lockedParams={lockedParams}
          liveUpdate={liveUpdate}
          animationControls={sidebarAnimControls}
          onToggleLiveUpdate={setLiveUpdate}
          onToggleLockParam={handleToggleLockParam}
          onUnlockAllParams={handleUnlockAllParams}
          onSelectPreset={handleSelectUserPreset}
          onToggleFavoritePreset={handleToggleFavoritePreset}
          onDeletePreset={handleDeletePreset}
          onRenamePreset={handleRenamePreset}
          onOverwritePreset={handleOverwritePreset}
          onDuplicatePreset={handleDuplicatePreset}
          onExportPresetsJson={handleExportPresetsJson}
          onImportPresetsJson={handleImportPresetsJson}
          onRequestThumbnail={handleRequestThumbnail}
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
              {/* Pinned A/B Snapshot Left Overlay (inherits exact stage zoom & pan) */}
              {!view3D && compareMode === 'snapshot' && snapshotA && (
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

              {/* Disabled Map Diagonal Red Cross Overlay (2D single map & split-compare halves) */}
              {!view3D && compareMode === 'off' && !enabledMaps[mapChannel] && (
                <div
                  className="pointer-events-none absolute inset-0 z-12 overflow-hidden rounded bg-[#160606]/36"
                  aria-label={`${PBR_MAP_CHANNEL_BY_ID[mapChannel].label} map disabled`}
                >
                  <svg
                    viewBox="0 0 100 100"
                    preserveAspectRatio="none"
                    className="h-full w-full drop-shadow-[0_0_8px_rgba(239,68,68,0.55)]"
                  >
                    <line
                      x1="0"
                      y1="0"
                      x2="100"
                      y2="100"
                      stroke="#ef4444"
                      strokeWidth="3.5"
                      strokeOpacity="0.9"
                      vectorEffect="non-scaling-stroke"
                    />
                    <line
                      x1="100"
                      y1="0"
                      x2="0"
                      y2="100"
                      stroke="#ef4444"
                      strokeWidth="3.5"
                      strokeOpacity="0.9"
                      vectorEffect="non-scaling-stroke"
                    />
                  </svg>
                </div>
              )}

              {!view3D && compareMode === 'pbr' && !enabledMaps[mapChannel] && (
                <div
                  className="pointer-events-none absolute inset-0 z-12 overflow-hidden rounded bg-[#160606]/36"
                  style={{ clipPath: `inset(0 ${(1 - splitPos) * 100}% 0 0)` }}
                  aria-label={`${PBR_MAP_CHANNEL_BY_ID[mapChannel].label} map disabled`}
                >
                  <svg
                    viewBox="0 0 100 100"
                    preserveAspectRatio="none"
                    className="h-full w-full drop-shadow-[0_0_8px_rgba(239,68,68,0.55)]"
                  >
                    <line
                      x1="0"
                      y1="0"
                      x2="100"
                      y2="100"
                      stroke="#ef4444"
                      strokeWidth="3.5"
                      strokeOpacity="0.9"
                      vectorEffect="non-scaling-stroke"
                    />
                    <line
                      x1="100"
                      y1="0"
                      x2="0"
                      y2="100"
                      stroke="#ef4444"
                      strokeWidth="3.5"
                      strokeOpacity="0.9"
                      vectorEffect="non-scaling-stroke"
                    />
                  </svg>
                </div>
              )}

              {!view3D &&
                ((compareMode === 'pbr' && !enabledMaps[compareChannel]) ||
                  (compareMode === 'snapshot' && !enabledMaps[mapChannel])) && (
                  <div
                    className="pointer-events-none absolute inset-0 z-12 overflow-hidden rounded bg-[#160606]/36"
                    style={{ clipPath: `inset(0 0 0 ${splitPos * 100}%)` }}
                    aria-label="Compared map disabled"
                  >
                    <svg
                      viewBox="0 0 100 100"
                      preserveAspectRatio="none"
                      className="h-full w-full drop-shadow-[0_0_8px_rgba(239,68,68,0.55)]"
                    >
                      <line
                        x1="0"
                        y1="0"
                        x2="100"
                        y2="100"
                        stroke="#ef4444"
                        strokeWidth="3.5"
                        strokeOpacity="0.9"
                        vectorEffect="non-scaling-stroke"
                      />
                      <line
                        x1="100"
                        y1="0"
                        x2="0"
                        y2="100"
                        stroke="#ef4444"
                        strokeWidth="3.5"
                        strokeOpacity="0.9"
                        vectorEffect="non-scaling-stroke"
                      />
                    </svg>
                  </div>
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
                          latestRef.current.viewBlend = false;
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
                        onClick={() => handleToggleMapEnabled(ch.id)}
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
                    title="Split-Screen Material Compare (Live PBR Channel Wipe or Pinned A/B Snapshot)"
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
                    onClick={() => {
                      if (viewBlend) {
                        setViewBlend(false);
                        latestRef.current.viewBlend = false;
                      }
                      handleToggleAnimPlay();
                    }}
                    title={
                      animBaking
                        ? 'Cancel animation bake'
                        : animPlaying
                          ? view3D
                            ? 'Pause baked 3D wind loop'
                            : 'Pause baked wind loop'
                          : activeBakedReady && !activeBakeStale
                            ? view3D
                              ? 'Play baked 3D wind loop'
                              : 'Play baked wind loop'
                            : view3D
                              ? 'Bake & play seamless 3D PBR wind loop'
                              : 'Bake & play seamless wind loop'
                    }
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
                  activeTabId="grass"
                  activeTabMaps={pbrSnapshots}
                  activeTabTile={tile}
                  sunAngle={params.sunAngle}
                  sunElevation={params.sunElevation}
                  onExitBlend={() => {
                    setViewBlend(false);
                    latestRef.current.viewBlend = false;
                  }}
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
                  pixelated={isVoxel3DPixelated}
                  pixelGridRes={resolution}
                  sunAngle={params.sunAngle}
                  sunElevation={params.sunElevation}
                  frostSnow={params.frostSnow / 100}
                  animFrames={animBaked3DReady && !animBaked3DStale ? pbrAnimFrames : null}
                  animFrameIndex={active3DAnimFrameIdx}
                  animActive={Boolean(
                    animActive && animBaked3DReady && !animBaked3DStale && pbrAnimFrames
                  )}
                  hudOverlaySlot={
                    animActive || animBaking || animBaked3DReady ? animTransportBar : null
                  }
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

              {/* Render & Export Progress Indicator */}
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

              {exportError && (
                <div
                  role="alert"
                  className="pointer-events-auto absolute top-20 left-1/2 z-30 flex max-w-[min(92vw,440px)] -translate-x-1/2 items-center gap-2 rounded-lg border border-[#e05d5d]/45 bg-[#1b1111]/95 px-3 py-2 text-[11.5px] text-[#f4b0b0] shadow-xl backdrop-blur-md md:top-28 lg:top-20"
                >
                  <span className="leading-snug">{exportError}</span>
                  <button
                    type="button"
                    onClick={() => setExportError(null)}
                    className="shrink-0 rounded p-0.5 text-[#e08989] transition hover:bg-white/10 hover:text-white cursor-pointer"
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
              resolution > 4096 ? 'bg-transparent' : 'rounded bg-[#0a1206]',
              isCrispPixels && resolution <= 4096 ? '[image-rendering:pixelated]' : '',
            ].join(' ')}
          />
        </ZoomableCanvasViewport>
      </div>
    </>
  );
};

function renderResolutionControl(t: GrassToolbarState) {
  return (
    <div className="relative inline-flex shrink-0 items-center">
      <select
        value={t.resolution}
        onChange={(e) => t.onSelectResolution(Number(e.target.value) as TextureResolution)}
        aria-label="Resolution"
        title="Texture resolution (16px to 8K)"
        className="h-[26px] appearance-none rounded-[7px] border border-[#1f2b24] bg-[#131917] py-0.5 pr-5.5 pl-2 font-mono text-[11px] font-medium tabular-nums text-[#82d474] outline-none transition hover:border-[#2d3e34] hover:bg-[#19221e] focus:border-[#66b858]/60 sm:h-[30px] sm:py-1 sm:pr-6 sm:pl-2.5 sm:text-xs cursor-pointer"
      >
        {RESOLUTION_OPTIONS.map((r) => (
          <option
            key={r.value}
            value={r.value}
            className="bg-[#0d1110] text-[#e3ebe5]"
          >
            {r.label}
          </option>
        ))}
      </select>
      <ChevronDown className="pointer-events-none absolute right-1.5 h-3 w-3 text-[#8a9b90] sm:h-3.5 sm:w-3.5" />
    </div>
  );
}

function renderStyleButtons(t: GrassToolbarState) {
  return (
    <div
      className="inline-flex shrink-0 items-center gap-0.5 rounded-[7px] border border-[#1f2b24] bg-[#131917] p-0.5"
      role="group"
      aria-label="Texture Style"
    >
      {TEXTURE_STYLES.map((st) => {
        const active = t.textureStyle === st.value;
        const activeClasses =
          st.value === 'painterly'
            ? 'bg-[#d4a858]/18 text-[#edd08c]'
            : st.value === 'stylized'
              ? 'bg-[#48c9b0]/18 text-[#7ee8d8]'
              : 'bg-[#66b858]/18 text-[#82d474]';
        return (
          <button
            key={st.value}
            type="button"
            onClick={() => t.onSelectStyle(st.value)}
            title={`${st.label} — ${st.subtitle}`}
            aria-pressed={active}
            className={[
              'inline-flex cursor-pointer items-center gap-1 rounded-[5px] px-1.5 py-0.5 text-[11px] font-medium transition whitespace-nowrap shrink-0 sm:px-2 sm:py-1 sm:text-xs',
              active
                ? activeClasses
                : 'text-[#8a9b90] hover:bg-white/[0.04] hover:text-[#e3ebe5]',
            ].join(' ')}
          >
            {st.value === 'raw' && <Layers className="h-3 w-3 shrink-0" />}
            {st.value === 'painterly' && <Paintbrush className="h-3 w-3 shrink-0" />}
            {st.value === 'stylized' && <Sparkles className="h-3 w-3 shrink-0" />}
            <span>{st.shortLabel}</span>
          </button>
        );
      })}
    </div>
  );
}

export function renderGrassToolbarControls(t: GrassToolbarState) {
  const btnBase =
    'inline-flex items-center justify-center gap-1 rounded-[7px] border border-[#1f2b24] bg-[#131917] px-2 py-1 text-[11px] font-medium text-[#e3ebe5] transition hover:border-[#2d3e34] hover:bg-[#19221e] active:translate-y-px whitespace-nowrap shrink-0 cursor-pointer sm:gap-1.5 sm:px-2.5 sm:py-1.5 sm:text-xs';
  const btnIcon =
    'inline-flex h-[26px] w-[26px] items-center justify-center rounded-[7px] border border-[#1f2b24] bg-[#131917] text-[#c5d4c9] transition hover:border-[#2d3e34] hover:bg-[#19221e] hover:text-[#e3ebe5] active:translate-y-px shrink-0 cursor-pointer disabled:cursor-not-allowed disabled:opacity-35 sm:h-[30px] sm:w-[30px]';
  const btnActive = '!border-[#66b858]/45 !bg-[#66b858]/15 !text-[#82d474]';

  const styleSwitcher = renderStyleButtons(t);
  const randomizeTitle =
    t.lockedCount > 0
      ? `Randomize unlocked parameters (R) · ${t.lockedCount} locked`
      : 'Randomize unlocked parameters (R)';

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
        {styleSwitcher}
        {renderResolutionControl(t)}

        <button
          type="button"
          onClick={t.onToggleTile}
          className={`${btnBase} ${t.tile ? btnActive : ''}`}
          title="Seamless tiling (T)"
        >
          Tile
        </button>

        <button
          type="button"
          onClick={t.onCycleTileGrid}
          className={`${btnBase} ${t.tileGrid > 1 ? btnActive : ''}`}
          title="Cycle tile preview grid (G)"
        >
          <Grid2X2 className="h-3.5 w-3.5" />
          <span className="font-mono tabular-nums">
            {t.tileGrid}×{t.tileGrid}
          </span>
        </button>

        <label className="inline-flex cursor-pointer select-none items-center gap-1 px-1 text-[11px] text-[#8a9b90]">
          <input
            type="checkbox"
            checked={t.showSeams}
            onChange={(e) => t.onToggleSeams(e.target.checked)}
            className="h-3.5 w-3.5 cursor-pointer accent-[#66b858]"
          />
          <span>Seams</span>
        </label>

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
            title="New random seed (S)"
            aria-label="New random seed"
          >
            <Shuffle className="h-3.5 w-3.5" />
          </button>
        </div>

        <button
          type="button"
          onClick={t.onRandomizeParams}
          disabled={t.isExporting}
          className={`${btnIcon} !border-[#66b858]/35 !text-[#92e084] hover:!border-[#66b858]/60 hover:!bg-[#66b858]/15`}
          title={randomizeTitle}
          aria-label="Randomize unlocked parameters"
        >
          <Dices className="h-3.5 w-3.5" />
        </button>

        <div className="inline-flex items-center gap-0.5">
          <button
            type="button"
            onClick={t.onUndo}
            disabled={!t.canUndo || t.isExporting}
            className={btnIcon}
            title="Undo (Ctrl/⌘+Z)"
            aria-label="Undo"
          >
            <Undo2 className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={t.onRedo}
            disabled={!t.canRedo || t.isExporting}
            className={btnIcon}
            title="Redo (Ctrl/⌘+Shift+Z)"
            aria-label="Redo"
          >
            <Redo2 className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    ),
    primaryActions: (
      <>
        <button
          type="button"
          onClick={t.onRandomizeParams}
          disabled={t.isExporting}
          className={`${btnIcon} !border-[#66b858]/35 !text-[#92e084] hover:!border-[#66b858]/60 hover:!bg-[#66b858]/15 lg:hidden`}
          title={randomizeTitle}
          aria-label="Randomize unlocked parameters"
        >
          <Dices className="h-3.5 w-3.5" />
        </button>

        <button
          type="button"
          onClick={t.onInit}
          disabled={t.isExporting}
          className={`${btnBase} hidden font-mono text-[11px] font-semibold tracking-wider text-[#b7cabd] hover:border-[#66b858]/45 hover:text-[#92e084] disabled:cursor-not-allowed disabled:opacity-45 sm:inline-flex`}
          title={
            t.initTooltip ??
            'Initialize clean starting point: 4K Raw grass, 12:00 noon, no flowers/weeds/water/clouds/bare soil/animation'
          }
        >
          INIT
        </button>

        {!t.isGenerating ? (
          <button
            type="button"
            onClick={t.onGenerate}
            className="inline-flex items-center gap-1 rounded-[7px] border border-[#82d474] bg-[#66b858] px-2.5 py-1 text-[11.5px] font-semibold text-[#081207] transition hover:bg-[#82d474] active:translate-y-px whitespace-nowrap shrink-0 cursor-pointer sm:gap-1.5 sm:px-3 sm:py-1.5 sm:text-xs"
          >
            <Play className="h-3 w-3 fill-current" />
            <span>Generate</span>
          </button>
        ) : (
          <button
            type="button"
            onClick={t.onStop}
            className="inline-flex items-center gap-1 rounded-[7px] border border-[#d95c5c]/50 bg-[#d95c5c]/20 px-2.5 py-1 text-[11.5px] font-semibold text-[#f08a8a] transition hover:bg-[#d95c5c]/30 whitespace-nowrap shrink-0 cursor-pointer sm:gap-1.5 sm:px-3 sm:py-1.5 sm:text-xs"
          >
            <Square className="h-3 w-3 fill-current" />
            <span>Stop</span>
          </button>
        )}

        <DownloadMenu
          assetPrefix={t.assetPrefix ?? 'grass'}
          activeStyle={t.textureStyle}
          activeResolution={t.resolution}
          activeMapChannel={t.mapChannel}
          enabledMaps={t.enabledMaps}
          animFrameCount={t.animFrameCount}
          animFps={t.animFps}
          animActive={t.animActive}
          isExporting={t.isExporting}
          onDownloadActive={t.onDownload}
          onDownloadPacked={t.onDownloadPacked}
          onDownloadFlipbook={t.onDownloadFlipbook}
          onDownloadZip={t.onDownloadZip}
          onCancelExport={t.onCancelExport}
        />

        <button
          type="button"
          onClick={t.onOpenShortcuts}
          className={`${btnIcon} hidden sm:inline-flex`}
          title="Keyboard Shortcuts (?)"
          aria-label="Keyboard Shortcuts"
        >
          <HelpCircle className="h-3.5 w-3.5" />
        </button>
      </>
    ),
    mobileSubStrip: (
      <div className="no-scrollbar flex items-center gap-1 overflow-x-auto border-t border-[#1f2b24] px-2 py-1 sm:gap-1.5 sm:px-3 sm:py-1.5 lg:hidden">
        <button
          type="button"
          onClick={t.onUndo}
          disabled={!t.canUndo || t.isExporting}
          className={btnIcon}
          title="Undo"
          aria-label="Undo"
        >
          <Undo2 className="h-3 w-3 sm:h-3.5 sm:w-3.5" />
        </button>
        <button
          type="button"
          onClick={t.onRedo}
          disabled={!t.canRedo || t.isExporting}
          className={btnIcon}
          title="Redo"
          aria-label="Redo"
        >
          <Redo2 className="h-3 w-3 sm:h-3.5 sm:w-3.5" />
        </button>

        <button
          type="button"
          onClick={t.onInit}
          disabled={t.isExporting}
          className={`${btnBase} font-mono text-[10.5px] font-semibold tracking-wider text-[#b7cabd] hover:border-[#66b858]/45 hover:text-[#92e084] disabled:cursor-not-allowed disabled:opacity-45 sm:hidden`}
          title="Initialize clean starting point: 4K Raw grass, 12:00 noon, no flowers/weeds/water/clouds/bare soil/animation"
        >
          INIT
        </button>
        {styleSwitcher}
        {renderResolutionControl(t)}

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
          <Grid2X2 className="h-3 w-3 sm:h-3.5 sm:w-3.5" />
          <span className="font-mono tabular-nums">
            {t.tileGrid}×{t.tileGrid}
          </span>
        </button>

        <label className="inline-flex shrink-0 cursor-pointer select-none items-center gap-1 rounded-[7px] border border-[#1f2b24] bg-[#131917] px-2 py-1 text-[11px] text-[#8a9b90] sm:py-1.5 sm:text-xs">
          <input
            type="checkbox"
            checked={t.showSeams}
            onChange={(e) => t.onToggleSeams(e.target.checked)}
            className="h-3 w-3 accent-[#66b858] sm:h-3.5 sm:w-3.5"
          />
          <span>Seams</span>
        </label>

        <div className="inline-flex shrink-0 items-center gap-1 rounded-[7px] border border-[#1f2b24] bg-[#131917] py-0.5 pr-1.5 pl-2 text-[11px] text-[#8a9b90] sm:py-1">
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
            className="w-13 bg-transparent text-right font-mono text-[11px] text-[#e3ebe5] outline-none sm:w-14 sm:text-xs"
          />
          <button
            type="button"
            onClick={t.onNewSeed}
            className="rounded p-0.5 text-[#8a9b90] hover:text-[#e3ebe5] cursor-pointer"
            aria-label="New seed"
          >
            <Shuffle className="h-3 w-3 sm:h-3.5 sm:w-3.5" />
          </button>
        </div>

        <button
          type="button"
          onClick={t.onOpenShortcuts}
          className={`${btnIcon} sm:hidden`}
          title="Keyboard Shortcuts"
          aria-label="Keyboard Shortcuts"
        >
          <HelpCircle className="h-3 w-3" />
        </button>
      </div>
    ),
  };
}
