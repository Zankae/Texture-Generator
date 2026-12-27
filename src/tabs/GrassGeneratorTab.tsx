import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Box,
  Camera,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Columns2,
  Dices,
  Grid2X2,
  GripVertical,
  Layers,
  Paintbrush,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Square,
  Wind,
  X,
} from 'lucide-react';
import { DownloadMenu, type BatchExportTarget } from '../components/DownloadMenu';
import { Material3DPreview } from '../components/Material3DPreview';
import { StudioSidebar } from '../components/StudioSidebar';
import { ZoomableCanvasViewport } from '../components/ZoomableCanvasViewport';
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
  type PbrSnapshotSet,
  type RenderHandle,
  type RenderProgress,
  type ViewportCameraState,
} from '../engine/webglGrassEngine';
import {
  captureCanvasThumbnail,
  loadUserPresets,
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
import { createZipBlob, type ZipEntryInput } from '../utils/zipBuilder';
import { APP_VERSION } from '../version';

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

interface SavedGrassWorkspace {
  params: GrassParams;
  activePresetId: string | null;
  style?: TextureStyle;
  /** @deprecated Legacy field migrated into `style` on load */
  detailLevel?: string;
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

    return {
      params: mergedParams,
      activePresetId: parsed.activePresetId ?? null,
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
  textureStyle: TextureStyle;
  resolution: TextureResolution;
  mapChannel: PbrMapChannel;
  tile: boolean;
  tileGrid: TileGridSize;
  showSeams: boolean;
  seedInput: string;
  isGenerating: boolean;
  isExporting: boolean;
  sidebarOpen: boolean;
  animFrameCount: number;
  animFps: number;
  animActive: boolean;
  onToggleSidebar: () => void;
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
  onDownload: () => void;
  onDownloadFlipbook: (frameCount: number, fps: number) => void;
  onDownloadZip: (
    targets: BatchExportTarget[],
    channels: PbrMapChannel[],
    animation: AnimationExportOptions
  ) => void;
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
  const [view3D, setView3D] = useState<boolean>(false);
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
  const animPhaseRef = useRef<number>(0);
  const animBakeCancelledRef = useRef<boolean>(false);
  const animBakeIdRef = useRef<number>(0);
  const animRefineTimerRef = useRef<number | null>(null);
  const weatherGrassTimerRef = useRef<number | null>(null);
  const viewportCameraRef = useRef<ViewportCameraState | null>(null);
  const [displayedStagePx, setDisplayedStagePx] = useState<number>(1024);
  const contextLossTimesRef = useRef<number[]>([]);
  const contextRestoreTimerRef = useRef<number | null>(null);
  const prevTiledChannelSigRef = useRef<string>('');

  const handleViewportCameraChange = useCallback((cam: ViewportCameraState) => {
    viewportCameraRef.current = cam;
    engineRef.current?.setViewportCamera(cam);
    const effDpr = Math.min(2, Math.max(1, cam.dpr || 1));
    const nextStagePx = Math.round(cam.fitSide * cam.zoom * effDpr);
    setDisplayedStagePx((prev) => (Math.abs(prev - nextStagePx) >= 12 ? nextStagePx : prev));
  }, []);

  const latestRef = useRef({
    params,
    textureStyle,
    resolution,
    seed,
    tile,
    tileGrid,
    showSeams,
    mapChannel,
    view3D,
    compareMode,
    compareChannel,
    splitPos,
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
    textureStyle,
    resolution,
    seed,
    tile,
    tileGrid,
    showSeams,
    mapChannel,
    view3D,
    compareMode,
    compareChannel,
    splitPos,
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

  useEffect(() => {
    try {
      const payload: SavedGrassWorkspace = {
        params,
        activePresetId,
        style: textureStyle,
        resolution,
        tile,
        seed,
      };
      localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch {
      // Ignore quota errors
    }
  }, [params, activePresetId, textureStyle, resolution, tile, seed]);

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

  const refresh3DSnapshots = useCallback((immediate = false) => {
    const captureNow = () => {
      const engine = engineRef.current;
      const st = latestRef.current;
      if (!engine || !st.view3D || st.animBaking || engine.getCurrentWorkResolution() === 0) return;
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
        st.resolution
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
      setPbrAnimFrames(null);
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
      setPbrAnimFrames(null);
      setAnimBaked3DReady(false);
      setAnimBaked3DStale(false);
      setAnimBaked3DResolution(0);
      latestRef.current.animBakedReady = false;
      latestRef.current.animBakeStale = false;
      latestRef.current.pbrAnimFrames = null;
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
  }, []);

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

        if (animBakeIdRef.current !== myBakeId) return;

        setAnimBaking(false);
        setAnimBakeProgress(null);
        latestRef.current.animBaking = false;

        if (frames && frames.length > 0 && !animBakeCancelledRef.current) {
          const bakedCount = frames.length;
          const bakedRes = frames[0].albedo.width;
          const startIdx =
            Math.floor((((animPhaseRef.current % 1) + 1) % 1) * bakedCount) % bakedCount;

          setPbrAnimFrames(frames);
          setAnimBaked3DReady(true);
          setAnimBaked3DStale(false);
          setAnimBaked3DResolution(bakedRes);
          setAnimPhase(startIdx / bakedCount);
          animPhaseRef.current = startIdx / bakedCount;
          latestRef.current.pbrAnimFrames = frames;
          latestRef.current.animBaked3DReady = true;
          latestRef.current.animBaked3DStale = false;
          latestRef.current.animPhase = startIdx / bakedCount;

          if (autoPlay) {
            setAnimPlaying(true);
            latestRef.current.animPlaying = true;
          }
        } else {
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
    [isExporting, clearScheduledWork, executeRender, refresh3DSnapshots]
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

        // Playback Speed adjusts baked playback live without re-baking!
        if (key === 'animSpeed') {
          return next;
        }

        // Any other parameter edit pauses playback & marks existing baked loops stale
        if (
          latestRef.current.animPlaying ||
          latestRef.current.animBaking ||
          latestRef.current.animBakedReady ||
          latestRef.current.animBaked3DReady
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

        if (liveUpdate) {
          scheduleIncrementalUpdate(key, next, textureStyle, resolution, seed, tile);
        }
        return next;
      });
    },
    [
      liveUpdate,
      scheduleIncrementalUpdate,
      invalidateBakedAnimation,
      textureStyle,
      resolution,
      seed,
      tile,
    ]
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
        if (key === 'animSpeed') {
          return next;
        }
        if (
          latestRef.current.animPlaying ||
          latestRef.current.animBaking ||
          latestRef.current.animBakedReady ||
          latestRef.current.animBaked3DReady
        ) {
          invalidateBakedAnimation(false);
        }
        if (liveUpdate) {
          scheduleIncrementalUpdate(key, next, textureStyle, resolution, seed, tile);
        }
        return next;
      });
    },
    [
      liveUpdate,
      scheduleIncrementalUpdate,
      invalidateBakedAnimation,
      textureStyle,
      resolution,
      seed,
      tile,
    ]
  );

  const handleResetAll = useCallback(() => {
    invalidateBakedAnimation(true);
    setAnimActive(false);
    setAnimPhase(0);
    animPhaseRef.current = 0;
    latestRef.current.animActive = false;
    latestRef.current.animPhase = 0;
    const nextParams = { ...DEFAULT_PARAMS };
    setParams(nextParams);
    setActivePresetId(null);
    runFullGenerate({ style: textureStyle, params: nextParams, resolution, seed, tile });
  }, [textureStyle, resolution, seed, tile, runFullGenerate, invalidateBakedAnimation]);

  // Clean 4K Raw 12:00 studio starting point (pure grass: no plants, animation, clouds, water, or bare soil)
  const handleInit = useCallback(() => {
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
    setView3D(false);
    setCompareMode('off');
    setAnimActive(false);
    setAnimPhase(0);
    setActivePresetId(null);

    runFullGenerate({
      style: initStyle,
      params: initParams,
      resolution: initRes,
      seed: INIT_GRASS_SEED,
      tile: initTile,
    });
  }, [runFullGenerate, invalidateBakedAnimation]);

  // Direct style switcher: Raw | Painterly | Stylized
  const handleSelectStyle = useCallback(
    (nextStyle: TextureStyle) => {
      if (nextStyle === latestRef.current.textureStyle) return;
      invalidateBakedAnimation(true);
      const st = latestRef.current;

      latestRef.current.textureStyle = nextStyle;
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
    [runFullGenerate, invalidateBakedAnimation]
  );

  // Custom User Preset handlers (remember & restore Style + Resolution!)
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
        style: textureStyle,
        createdAt: Date.now(),
      };
      setPresets((prev) => {
        const next = sortUserPresets([entry, ...prev]);
        saveAllUserPresetsForTab('grass', next);
        return next;
      });
      setActivePresetId(id);
    },
    [params, seed, tile, resolution, textureStyle]
  );

  const handleSelectUserPreset = useCallback(
    (preset: UserPreset<GrassParams>) => {
      invalidateBakedAnimation(true);
      const mergedParams = { ...DEFAULT_PARAMS, ...preset.params };
      const restoredStyle = migrateLegacyStyle(preset.style, preset.detailLevel);
      const restoredRes = clampResolution(preset.resolution);

      latestRef.current.params = mergedParams;
      latestRef.current.textureStyle = restoredStyle;
      latestRef.current.resolution = restoredRes;
      latestRef.current.seed = preset.seed;
      latestRef.current.tile = preset.tile;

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
    [runFullGenerate, invalidateBakedAnimation]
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
      textureStyle,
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
        anim: { active: animActive, phase: animPhaseRef.current },
      },
      (canvas) => captureCanvasThumbnail(canvas, 128, resolution <= 256)
    );
  }, [
    textureStyle,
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
    animActive,
  ]);

  const handleSelectResolution = useCallback(
    (nextRes: TextureResolution) => {
      if (nextRes === resolution) return;
      invalidateBakedAnimation(true);
      latestRef.current.resolution = nextRes;
      setResolution(nextRes);
      // Using scope: 'composite' makes stepping between 512px -> 16px instant (<1ms mipmap downsample)
      // while automatically re-rendering full layers whenever internal FBO size changes (512 <-> 1K..4K)!
      runFullGenerate({
        style: textureStyle,
        params,
        resolution: nextRes,
        seed,
        tile,
        scope: 'composite',
      });
    },
    [textureStyle, resolution, params, seed, tile, runFullGenerate, invalidateBakedAnimation]
  );

  const handleToggleTile = useCallback(() => {
    invalidateBakedAnimation(true);
    const nextTile = !tile;
    latestRef.current.tile = nextTile;
    setTile(nextTile);
    runFullGenerate({ style: textureStyle, params, resolution, seed, tile: nextTile });
  }, [textureStyle, tile, params, resolution, seed, runFullGenerate, invalidateBakedAnimation]);

  const handleCommitSeed = useCallback(() => {
    invalidateBakedAnimation(true);
    const parsed = parseInt(seedInput, 10);
    const valid = Number.isFinite(parsed) && parsed > 0 ? parsed : 719341;
    latestRef.current.seed = valid;
    setSeed(valid);
    setSeedInput(String(valid));
    runFullGenerate({ style: textureStyle, params, resolution, seed: valid, tile });
  }, [textureStyle, seedInput, params, resolution, tile, runFullGenerate, invalidateBakedAnimation]);

  const handleNewSeed = useCallback(() => {
    invalidateBakedAnimation(true);
    const nextSeed = Math.floor(Math.random() * 900000) + 100000;
    latestRef.current.seed = nextSeed;
    setSeed(nextSeed);
    setSeedInput(String(nextSeed));
    runFullGenerate({ style: textureStyle, params, resolution, seed: nextSeed, tile });
  }, [textureStyle, params, resolution, tile, runFullGenerate, invalidateBakedAnimation]);

  const handleStop = useCallback(() => {
    invalidateBakedAnimation(false);
    clearScheduledWork();
    renderHandleRef.current?.cancel();
    setIsGenerating(false);
    setProgressVisible(false);
  }, [clearScheduledWork, invalidateBakedAnimation]);

  const handleDownload = useCallback(() => {
    const engine = engineRef.current;
    if (!engine || isExporting) return;
    invalidateBakedAnimation(false);

    const triggerBlobDownload = async () => {
      setIsExporting(true);
      const showExportProgress =
        resolution >= 4096 || resolution > engine.getMaxResolution();
      const activeCh = latestRef.current.mapChannel;
      if (showExportProgress) {
        setProgressVisible(true);
        setProgress({
          label: `Exporting ${formatResolutionLabel(resolution)}`,
          pct: 5,
          renderedBlades: 0,
          totalBlades: 0,
        });
      }

      try {
        const resTag = formatResolutionLabel(resolution);
        const tileTag = tile ? '_tile' : '';
        const chTag = activeCh === 'albedo' ? '' : `_${activeCh}`;
        const filename = `grass_${textureStyle}_${resTag}${chTag}${tileTag}_seed${seed}.png`;
        const blob = await engine.exportPNGBlob(
          textureStyle,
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
            anim: { active: latestRef.current.animActive, phase: animPhaseRef.current },
          },
          (pct) => {
            setProgress({
              label: `Exporting ${resTag}`,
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
        if (showExportProgress) {
          hideProgressTimerRef.current = window.setTimeout(() => {
            setProgressVisible(false);
          }, 400);
        }
      }
    };

    const expectedWorkRes = Math.max(512, Math.min(resolution, engine.getMaxResolution()));

    if (
      !engine.isTiled8kResolution(resolution) &&
      resolution <= engine.getMaxResolution() &&
      engine.getCurrentWorkResolution() < expectedWorkRes
    ) {
      runFullGenerate({
        style: textureStyle,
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
  }, [textureStyle, params, resolution, seed, tile, isExporting, runFullGenerate, invalidateBakedAnimation]);

  const handleCancelExport = useCallback(() => {
    exportCancelledRef.current = true;
    renderHandleRef.current?.cancel();
  }, []);

  const handleDownloadFlipbook = useCallback(
    async (frameCount: number, _fps: number) => {
      const engine = engineRef.current;
      if (!engine || isExporting) return;

      const totalFrames = Math.max(2, Math.round(frameCount));
      invalidateBakedAnimation(false);
      clearScheduledWork();
      renderHandleRef.current?.cancel();
      exportCancelledRef.current = false;
      setIsExporting(true);
      setProgressVisible(true);

      const snap = {
        params: { ...latestRef.current.params },
        style: latestRef.current.textureStyle,
        resolution: latestRef.current.resolution,
        seed: latestRef.current.seed,
        tile: latestRef.current.tile,
        mapChannel: latestRef.current.mapChannel,
      };
      const resTag = formatResolutionLabel(snap.resolution);
      const tileTag = snap.tile ? '_tile' : '';
      const chTag = snap.mapChannel === 'albedo' ? '' : `_${snap.mapChannel}`;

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
            f > 0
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
          }
        }
      } finally {
        assembler?.dispose();
        setIsExporting(false);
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
    [isExporting, clearScheduledWork, executeRender, invalidateBakedAnimation]
  );

  const handleDownloadZip = useCallback(
    async (
      targets: BatchExportTarget[],
      channels: PbrMapChannel[],
      animation: AnimationExportOptions
    ) => {
      const engine = engineRef.current;
      if (!engine || isExporting || targets.length === 0) return;

      const exportChannels: PbrMapChannel[] =
        channels.length > 0 ? channels : ['albedo'];
      const includeMapSuffix =
        exportChannels.length > 1 || exportChannels[0] !== 'albedo';

      invalidateBakedAnimation(false);
      clearScheduledWork();
      renderHandleRef.current?.cancel();
      exportCancelledRef.current = false;
      setIsExporting(true);
      setProgressVisible(true);

      const snapshot = {
        params: { ...latestRef.current.params },
        style: latestRef.current.textureStyle,
        resolution: latestRef.current.resolution,
        seed: latestRef.current.seed,
        tile: latestRef.current.tile,
      };
      const styleInfo = TEXTURE_STYLE_BY_KEY[snapshot.style];
      const tileTag = snapshot.tile ? '_tile' : '';
      const entries: ZipEntryInput[] = [];

      try {
        if (!animation.enabled) {
          // Static Multi-Resolution PBR ZIP export
          for (let i = 0; i < targets.length; i++) {
            if (exportCancelledRef.current) break;
            const t = targets[i];
            const resTag = formatResolutionLabel(t.resolution);
            const mapTag =
              exportChannels.length > 1 ? ` (${exportChannels.length} maps)` : '';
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
              const filename = `T${i}_grass_${snapshot.style}_${resTag}${chSuffix}${tileTag}_seed${snapshot.seed}.png`;
              entries.push({ name: filename, data: bytes });
            }
          }
        } else {
          // Animated Multi-Resolution ZIP export: clean per-resolution folders with numbered frames and/or flipbook sheets
          const totalFrames = Math.max(2, Math.round(animation.frameCount));
          const wantSequence = animation.format === 'sequence' || animation.format === 'both';
          const wantFlipbook = animation.format === 'flipbook' || animation.format === 'both';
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

            const assemblers: Partial<Record<PbrMapChannel, FlipbookSheetAssembler>> = {};
            const seqFilesByChannel: Record<string, string[]> = {};
            for (const ch of exportChannels) {
              if (wantSequence) seqFilesByChannel[ch] = [];
              if (wantFlipbook) {
                assemblers[ch] = new FlipbookSheetAssembler(
                  t.resolution,
                  totalFrames,
                  t.resolution <= 256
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

                const mapBlobs = await engine.renderAndExportPbrMaps(
                  snapshot.style,
                  snapshot.params,
                  t.resolution,
                  snapshot.seed,
                  snapshot.tile,
                  exportChannels,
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
                  f > 0
                );

                if (exportCancelledRef.current) break;

                for (const ch of exportChannels) {
                  const blob = mapBlobs[ch];
                  if (!blob) continue;

                  if (wantSequence) {
                    const bytes = new Uint8Array(await blob.arrayBuffer());
                    const framePath = formatSequenceFramePath({
                      tierFolder,
                      assetPrefix: 'grass',
                      channel: ch,
                      includeChannelSubfolder: exportChannels.length > 1,
                      frameIndex: f,
                      totalFrames,
                    });
                    entries.push({ name: framePath, data: bytes });
                    seqFilesByChannel[ch].push(framePath);
                  }

                  if (wantFlipbook && assemblers[ch]) {
                    await assemblers[ch]!.drawFrameBlob(f, blob);
                  }
                }

                completedSteps++;
              }

              if (!exportCancelledRef.current) {
                const flipbookFiles: Record<string, string> = {};
                let sampleLayout: FlipbookSheetAssembler['layout'] | null = null;

                if (wantFlipbook) {
                  for (const ch of exportChannels) {
                    const asm = assemblers[ch];
                    if (!asm) continue;
                    sampleLayout = asm.layout;
                    const sheetBlob = await asm.toPngBlob();
                    if (!sheetBlob) continue;
                    const sheetBytes = new Uint8Array(await sheetBlob.arrayBuffer());
                    const sheetPath = formatFlipbookPath({
                      tierFolder,
                      assetPrefix: 'grass',
                      channel: ch,
                      includeChannelSuffix: includeMapSuffix,
                      cols: asm.layout.cols,
                      rows: asm.layout.rows,
                    });
                    entries.push({ name: sheetPath, data: sheetBytes });
                    flipbookFiles[ch] = sheetPath;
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
              for (const ch of exportChannels) {
                assemblers[ch]?.dispose();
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
              grid,
              pbrMaps: exportChannels,
              resolutions: manifestTiers,
            };
            const manifestBytes = new TextEncoder().encode(
              `${JSON.stringify(manifest, null, 2)}\n`
            );
            entries.unshift({ name: 'manifest.json', data: manifestBytes });
          }
        }

        if (!exportCancelledRef.current && entries.length > 0) {
          const pngCount = animation.enabled ? entries.length - 1 : entries.length;
          setProgress({
            label: `Packing ${pngCount} PNGs…`,
            pct: 99,
            renderedBlades: 0,
            totalBlades: 0,
          });
          const zipBlob = createZipBlob(entries);
          const pbrTag = exportChannels.length > 1 ? '_PBR' : '';
          const zipName = animation.enabled
            ? `grass_${snapshot.style}_anim_${animation.frameCount}f${pbrTag}_${targets.length}Res${tileTag}_seed${snapshot.seed}.zip`
            : `grass_${snapshot.style}${pbrTag}_${pngCount}x${tileTag}_seed${snapshot.seed}.zip`;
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
              ? `Saved ${pngCount} animated PNGs`
              : `Saved ${pngCount} textures`,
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
    [isExporting, clearScheduledWork, executeRender, invalidateBakedAnimation]
  );

  const handleCycleTileGrid = useCallback(() => {
    setTileGrid((cur) => {
      const next: TileGridSize = cur === 1 ? 2 : cur === 2 ? 3 : cur === 3 ? 4 : 1;
      latestRef.current.tileGrid = next;
      return next;
    });
  }, []);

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

  const toolbarState: GrassToolbarState = {
    textureStyle,
    resolution,
    mapChannel,
    tile,
    tileGrid,
    showSeams,
    seedInput,
    isGenerating,
    isExporting,
    sidebarOpen,
    animFrameCount,
    animFps: animPlaybackFps,
    animActive: animActive || animBakedReady || animBaked3DReady,
    onToggleSidebar: () => setSidebarOpen((v) => !v),
    onSelectStyle: handleSelectStyle,
    onSelectResolution: handleSelectResolution,
    onToggleTile: handleToggleTile,
    onCycleTileGrid: handleCycleTileGrid,
    onToggleSeams: setShowSeams,
    onChangeSeedInput: setSeedInput,
    onCommitSeed: handleCommitSeed,
    onNewSeed: handleNewSeed,
    onInit: handleInit,
    onGenerate: () => {
      invalidateBakedAnimation(true);
      runFullGenerate({ style: textureStyle, params, resolution, seed, tile });
    },
    onStop: handleStop,
    onDownload: handleDownload,
    onDownloadFlipbook: (frameCount, fps) => {
      void handleDownloadFlipbook(frameCount, fps);
    },
    onDownloadZip: (targets, channels, animation) => {
      void handleDownloadZip(targets, channels, animation);
    },
    onCancelExport: handleCancelExport,
  };

  // Coherent crisp pixels across all resolutions (16px..8K) whenever magnified at or above 1:1
  const displayedTilePx = displayedStagePx / Math.max(1, tileGrid);
  const isCrispPixels = displayedTilePx >= resolution * 0.96;
  const isVoxel3DPixelated = resolution <= 512;

  return (
    <>
      {renderToolbar(toolbarState)}

      <div className="relative flex min-h-0 flex-1 flex-col-reverse overflow-hidden md:flex-row">
        <StudioSidebar
          open={sidebarOpen}
          onClose={() => setSidebarOpen(false)}
          textureStyle={textureStyle}
          params={params}
          presets={presets}
          activePresetId={activePresetId}
          liveUpdate={liveUpdate}
          animationControls={{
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
            onBakeLoop: () => {
              void startBakeLoop({ autoPlay: true, target3D: view3D });
            },
            onCancelBake: handleCancelBake,
            onScrubPhase: handleScrubAnimPhase,
            onStepFrame: handleStepAnimFrame,
            onChangeFrameCount: handleChangeAnimFrameCount,
            onChangePlaybackFps: setAnimPlaybackFps,
            onResetPose: handleResetAnimPose,
          }}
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
          hasBottomHud={
            !view3D && (compareMode !== 'off' || animActive || animBaking || animBakedReady)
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
                'absolute left-1/2 z-20 flex max-w-[calc(100%-12px)] -translate-x-1/2 items-center sm:max-w-[calc(100%-16px)]',
                view3D ? 'top-1.5 md:top-2.5' : 'top-1.5 md:top-12 lg:top-2.5',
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
                        'cursor-pointer whitespace-nowrap rounded-[5px] px-1.5 py-1 text-[10.5px] font-medium transition sm:px-2 sm:text-[11px]',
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
                    const st = latestRef.current;
                    const entering3D = !st.view3D;
                    const wasPlaying = st.animPlaying;
                    if (st.animBaking) handleCancelBake();
                    setCompareMode('off');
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
                          // Keep playing seamlessly using fresh 3D baked frames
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
                        // Keep playing seamlessly using fresh 2D baked frames
                        return;
                      }
                      setAnimPlaying(false);
                      latestRef.current.animPlaying = false;
                    }
                  }}
                  title="Interactive 3D PBR Material Preview (Terrain, Sphere, Plane with real height displacement, lighting & 3D animation playback)"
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
                    !view3D && compareMode !== 'off'
                      ? 'bg-[#66b858] text-[#081207]'
                      : 'text-[#a8c5b1] hover:bg-white/[0.06] hover:text-[#e3ebe5]',
                  ].join(' ')}
                >
                  <Columns2 className="h-3 w-3" />
                  <span className="hidden sm:inline">Compare</span>
                </button>
                <button
                  type="button"
                  onClick={handleToggleAnimPlay}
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
          }
          overlaySlot={
            view3D ? (
              <Material3DPreview
                maps={pbrSnapshots}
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
            ) : null
          }
          bottomSlot={
            <>
              {/* Floating Bottom Control Stack (Compare + Animation Transport, zero overlap) */}
              {!view3D && (compareMode !== 'off' || animActive || animBaking || animBakedReady) && (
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
            </>
          }
        >
          <canvas
            key={canvasKey}
            ref={canvasRef}
            width={1024}
            height={1024}
            className={[
              'block h-full w-full bg-[#0a1206]',
              resolution > 4096 ? '' : 'rounded',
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
  const btnActive = '!border-[#66b858]/45 !bg-[#66b858]/15 !text-[#82d474]';

  const styleSwitcher = renderStyleButtons(t);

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
        <button
          type="button"
          onClick={t.onInit}
          disabled={t.isExporting}
          className={`${btnBase} hidden font-mono text-[11px] font-semibold tracking-wider text-[#b7cabd] hover:border-[#66b858]/45 hover:text-[#92e084] disabled:cursor-not-allowed disabled:opacity-45 sm:inline-flex`}
          title="Initialize clean starting point: 4K Raw grass, 12:00 noon, no flowers/weeds/water/clouds/bare soil/animation"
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
          assetPrefix="grass"
          activeStyle={t.textureStyle}
          activeResolution={t.resolution}
          activeMapChannel={t.mapChannel}
          animFrameCount={t.animFrameCount}
          animFps={t.animFps}
          animActive={t.animActive}
          isExporting={t.isExporting}
          onDownloadActive={t.onDownload}
          onDownloadFlipbook={t.onDownloadFlipbook}
          onDownloadZip={t.onDownloadZip}
          onCancelExport={t.onCancelExport}
        />
      </>
    ),
    mobileSubStrip: (
      <div className="no-scrollbar flex items-center gap-1 overflow-x-auto border-t border-[#1f2b24] px-2 py-1 sm:gap-1.5 sm:px-3 sm:py-1.5 lg:hidden">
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
          <span className="font-mono tabular-nums">{t.tileGrid}×{t.tileGrid}</span>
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
            <Dices className="h-3 w-3 sm:h-3.5 sm:w-3.5" />
          </button>
        </div>
      </div>
    ),
  };
}
