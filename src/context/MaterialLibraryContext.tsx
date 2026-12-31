import React, { createContext, useCallback, useContext, useMemo, useRef, useState } from 'react';
import type { DirtParams } from '../engine/dirtSchema';
import {
  clampResolution,
  DEFAULT_PARAMS,
  DEFAULT_RESOLUTION,
  migrateLegacyStyle,
  type GrassParams,
  type TextureResolution,
  type TextureStyle,
} from '../engine/schema';
import { WebGLGrassEngine, type PbrSnapshotSet } from '../engine/webglGrassEngine';
import type { TextureTabId } from '../tabs/registry';

export interface MaterialSnapshotEntry {
  id: TextureTabId;
  maps: PbrSnapshotSet;
  style: TextureStyle;
  resolution: TextureResolution;
  tile: boolean;
  seed: number;
  updatedAt: number;
}

interface MaterialLibraryContextValue {
  materials: Partial<Record<TextureTabId, MaterialSnapshotEntry>>;
  publishMaterialSnapshot: (entry: Omit<MaterialSnapshotEntry, 'updatedAt'>) => void;
  /** Forget a snapshot so the next request re-synthesizes it from the saved workspace */
  invalidateMaterial: (id: TextureTabId) => void;
  ensureMaterialAvailable: (id: TextureTabId) => Promise<MaterialSnapshotEntry | null>;
}

const MaterialLibraryContext = createContext<MaterialLibraryContextValue | null>(null);

const GRASS_WORKSPACE_KEY = 'texture-generator-grass-v5';
const DIRT_WORKSPACE_KEY = 'texture-generator-dirt-v1';

function cloneCanvas(src: HTMLCanvasElement, maxSize = 512): HTMLCanvasElement {
  const size = Math.min(maxSize, Math.max(64, src.width || maxSize));
  const copy = document.createElement('canvas');
  copy.width = size;
  copy.height = size;
  const ctx = copy.getContext('2d');
  if (ctx && src.width > 0 && src.height > 0) {
    ctx.imageSmoothingEnabled = size > 192;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(src, 0, 0, size, size);
  }
  return copy;
}

function clonePbrSnapshotSet(maps: PbrSnapshotSet, maxSize = 512): PbrSnapshotSet {
  return {
    albedo: cloneCanvas(maps.albedo, maxSize),
    normal: cloneCanvas(maps.normal, maxSize),
    height: cloneCanvas(maps.height, maxSize),
    roughness: cloneCanvas(maps.roughness, maxSize),
    ao: cloneCanvas(maps.ao, maxSize),
  };
}

function readSavedDirtWorkspace(defaultParams: DirtParams): {
  params: DirtParams;
  style: TextureStyle;
  seed: number;
  tile: boolean;
  resolution: TextureResolution;
} {
  try {
    const raw = localStorage.getItem(DIRT_WORKSPACE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as {
        params?: Partial<DirtParams>;
        style?: unknown;
        seed?: number;
        tile?: boolean;
        resolution?: TextureResolution;
      };
      return {
        params: { ...defaultParams, ...(parsed.params ?? {}) },
        style: migrateLegacyStyle(parsed.style),
        seed: typeof parsed.seed === 'number' && Number.isFinite(parsed.seed) ? parsed.seed : 318421,
        tile: parsed.tile ?? true,
        resolution: clampResolution(Number(parsed.resolution) || DEFAULT_RESOLUTION),
      };
    }
  } catch {
    // Ignore storage read failures
  }
  return {
    params: { ...defaultParams },
    style: 'raw',
    seed: 318421,
    tile: true,
    resolution: 1024,
  };
}

function readSavedGrassWorkspace(): {
  params: GrassParams;
  style: TextureStyle;
  seed: number;
  tile: boolean;
  resolution: TextureResolution;
} {
  try {
    const raw = localStorage.getItem(GRASS_WORKSPACE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as {
        params?: Partial<GrassParams>;
        style?: unknown;
        detailLevel?: unknown;
        seed?: number;
        tile?: boolean;
        resolution?: TextureResolution;
      };
      return {
        params: { ...DEFAULT_PARAMS, ...(parsed.params ?? {}) },
        style: migrateLegacyStyle(parsed.style, parsed.detailLevel),
        seed: typeof parsed.seed === 'number' && Number.isFinite(parsed.seed) ? parsed.seed : 719341,
        tile: parsed.tile ?? true,
        resolution: clampResolution(Number(parsed.resolution) || DEFAULT_RESOLUTION),
      };
    }
  } catch {
    // Ignore storage read failures
  }
  return {
    params: { ...DEFAULT_PARAMS },
    style: 'raw',
    seed: 719341,
    tile: true,
    resolution: 1024,
  };
}

async function synthesizeGrassSnapshotAsync(): Promise<MaterialSnapshotEntry | null> {
  const saved = readSavedGrassWorkspace();
  const snapSize = 512;
  const offCanvas = document.createElement('canvas');
  offCanvas.width = snapSize;
  offCanvas.height = snapSize;
  let engine: WebGLGrassEngine | null = null;
  try {
    engine = new WebGLGrassEngine(offCanvas);
    await new Promise<void>((resolve, reject) => {
      engine!.renderDirty({
        scope: 'all',
        style: saved.style,
        params: saved.params,
        resolution: 512,
        workResolution: snapSize,
        seed: saved.seed,
        tile: saved.tile,
        view: { tileGrid: 1, showSeams: false, mapChannel: 'albedo' },
        suppressCanvasComposite: true,
        onComplete: () => resolve(),
        onCancel: () => reject(new Error('Cancelled')),
      });
    });
    const maps = engine.capturePbrMapsFor3D(
      saved.style,
      saved.params,
      512,
      saved.seed,
      saved.tile,
      { tileGrid: 1, showSeams: false, mapChannel: 'albedo' },
      snapSize
    );
    if (!maps) return null;
    return {
      id: 'grass',
      maps: clonePbrSnapshotSet(maps, snapSize),
      style: saved.style,
      resolution: saved.resolution,
      tile: saved.tile,
      seed: saved.seed,
      updatedAt: Date.now(),
    };
  } catch {
    return null;
  } finally {
    engine?.dispose(true);
  }
}

export const MaterialLibraryProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [materials, setMaterials] = useState<Partial<Record<TextureTabId, MaterialSnapshotEntry>>>({});
  const materialsRef = useRef(materials);
  materialsRef.current = materials;
  const inflightRef = useRef<Partial<Record<TextureTabId, Promise<MaterialSnapshotEntry | null>>>>({});

  const publishMaterialSnapshot = useCallback(
    (entry: Omit<MaterialSnapshotEntry, 'updatedAt'>) => {
      const full: MaterialSnapshotEntry = {
        ...entry,
        maps: clonePbrSnapshotSet(entry.maps, 512),
        updatedAt: Date.now(),
      };
      setMaterials((prev) => ({
        ...prev,
        [entry.id]: full,
      }));
    },
    []
  );

  const invalidateMaterial = useCallback((id: TextureTabId) => {
    setMaterials((prev) => {
      if (!prev[id]) return prev;
      const next = { ...prev };
      delete next[id];
      return next;
    });
  }, []);

  const ensureMaterialAvailable = useCallback(
    async (id: TextureTabId): Promise<MaterialSnapshotEntry | null> => {
      const existing = materialsRef.current[id];
      if (existing) return existing;

      const inflight = inflightRef.current[id];
      if (inflight) return inflight;

      const task = (async (): Promise<MaterialSnapshotEntry | null> => {
        try {
          if (id === 'dirt') {
            const [{ DEFAULT_DIRT_PARAMS }, { synthesizeDefaultDirtPbrSnapshot }] =
              await Promise.all([
                import('../engine/dirtSchema'),
                import('../engine/webglDirtEngine'),
              ]);
            const saved = readSavedDirtWorkspace(DEFAULT_DIRT_PARAMS);
            const maps = synthesizeDefaultDirtPbrSnapshot(
              saved.params,
              saved.style,
              saved.seed,
              saved.tile,
              512
            );
            if (!maps) return null;
            const entry: MaterialSnapshotEntry = {
              id: 'dirt',
              maps,
              style: saved.style,
              resolution: saved.resolution,
              tile: saved.tile,
              seed: saved.seed,
              updatedAt: Date.now(),
            };
            setMaterials((prev) => (prev.dirt ? prev : { ...prev, dirt: entry }));
            return entry;
          }
          if (id === 'grass') {
            const entry = await synthesizeGrassSnapshotAsync();
            if (entry) {
              setMaterials((prev) => (prev.grass ? prev : { ...prev, grass: entry }));
            }
            return entry;
          }
          return null;
        } finally {
          delete inflightRef.current[id];
        }
      })();

      inflightRef.current[id] = task;
      return task;
    },
    []
  );

  const value = useMemo(
    () => ({
      materials,
      publishMaterialSnapshot,
      invalidateMaterial,
      ensureMaterialAvailable,
    }),
    [materials, publishMaterialSnapshot, invalidateMaterial, ensureMaterialAvailable]
  );

  return (
    <MaterialLibraryContext.Provider value={value}>
      {children}
    </MaterialLibraryContext.Provider>
  );
};

export function useMaterialLibrary(): MaterialLibraryContextValue {
  const ctx = useContext(MaterialLibraryContext);
  if (!ctx) {
    throw new Error('useMaterialLibrary must be used within MaterialLibraryProvider');
  }
  return ctx;
}
