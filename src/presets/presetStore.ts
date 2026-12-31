import {
  clampResolution,
  DEFAULT_PARAMS,
  DEFAULT_RESOLUTION,
  isValidResolution,
  migrateLegacyStyle,
  type GrassParams,
  type TextureResolution,
  type TextureStyle,
} from '../engine/schema';
import type { TextureTabId } from '../tabs/registry';

export interface UserPreset<TParams = GrassParams> {
  id: string;
  tabId: TextureTabId;
  name: string;
  favorite: boolean;
  thumbnail: string;
  params: TParams;
  seed: number;
  tile: boolean;
  resolution: TextureResolution;
  style?: TextureStyle;
  /** True for bundled read-only starter biome presets */
  builtIn?: boolean;
  /** Optional 3-stop swatch colors used for built-in preset previews */
  swatchColors?: [string, string, string];
  /** @deprecated Legacy field kept optional only for migrating older saved presets */
  detailLevel?: string;
  createdAt: number;
}

const PRESETS_STORAGE_KEY = 'texture-generator-user-presets-v1';

export const PRESET_STORAGE_FULL_MESSAGE =
  'Browser storage is full, so this preset change was not saved. Export your presets to JSON, then delete some.';

export function sortUserPresets<T>(list: UserPreset<T>[]): UserPreset<T>[] {
  return [...list].sort((a, b) => {
    if (a.favorite !== b.favorite) return a.favorite ? -1 : 1;
    return b.createdAt - a.createdAt;
  });
}

export function loadUserPresets<T = GrassParams>(tabId: TextureTabId): UserPreset<T>[] {
  try {
    const raw = localStorage.getItem(PRESETS_STORAGE_KEY);
    if (!raw) return [];
    const all = JSON.parse(raw) as UserPreset<T>[];
    if (!Array.isArray(all)) return [];
    return sortUserPresets(all.filter((p) => p && p.tabId === tabId && !p.builtIn));
  } catch {
    return [];
  }
}

/** Returns false when the browser refused the write (usually the storage quota). */
export function saveAllUserPresetsForTab<T = GrassParams>(
  tabId: TextureTabId,
  tabPresets: UserPreset<T>[]
): boolean {
  let others: UserPreset<unknown>[] = [];
  try {
    const existing: unknown = JSON.parse(localStorage.getItem(PRESETS_STORAGE_KEY) ?? '[]');
    if (Array.isArray(existing)) others = existing.filter((p) => p && p.tabId !== tabId);
  } catch {
    // Unreadable data: replace it instead of blocking every future save
  }
  try {
    const merged = [...others, ...tabPresets.filter((p) => !p.builtIn)];
    localStorage.setItem(PRESETS_STORAGE_KEY, JSON.stringify(merged));
    return true;
  } catch {
    return false;
  }
}

export function exportPresetsToJson<T>(presets: UserPreset<T>[]): string {
  const payload = {
    format: 'texture-generator-presets',
    version: 1,
    exportedAt: new Date().toISOString(),
    presets: presets
      .filter((p) => !p.builtIn)
      .map(({ builtIn: _b, swatchColors: _s, ...rest }) => rest),
  };
  return `${JSON.stringify(payload, null, 2)}\n`;
}

export function parseImportedPresetsJson<TParams extends Record<string, number> = GrassParams>(
  jsonText: string,
  tabId: TextureTabId,
  existingIds: Set<string>,
  defaultParams: TParams = DEFAULT_PARAMS as unknown as TParams
): { imported: UserPreset<TParams>[]; skipped: number } {
  const parsed = JSON.parse(jsonText) as unknown;
  let rawList: unknown[] = [];
  if (Array.isArray(parsed)) {
    rawList = parsed;
  } else if (
    parsed &&
    typeof parsed === 'object' &&
    Array.isArray((parsed as { presets?: unknown }).presets)
  ) {
    rawList = (parsed as { presets: unknown[] }).presets;
  } else {
    throw new Error('Unrecognized preset file format.');
  }

  const imported: UserPreset<TParams>[] = [];
  let skipped = 0;
  const usedIds = new Set(existingIds);

  for (let i = 0; i < rawList.length; i++) {
    const item = rawList[i];
    if (!item || typeof item !== 'object') {
      skipped++;
      continue;
    }
    const rec = item as Record<string, unknown>;
    if (!rec.params || typeof rec.params !== 'object' || Array.isArray(rec.params)) {
      skipped++;
      continue;
    }
    const rawName = typeof rec.name === 'string' ? rec.name.trim() : '';
    const name = (rawName || `Imported Preset ${i + 1}`).slice(0, 36);

    const mergedParams = { ...defaultParams } as Record<string, number>;
    const srcParams = rec.params as Record<string, unknown>;
    for (const key of Object.keys(defaultParams)) {
      const val = srcParams[key];
      if (typeof val === 'number' && Number.isFinite(val)) {
        mergedParams[key] = val;
      }
    }

    const rawId = typeof rec.id === 'string' && rec.id.trim() ? rec.id.trim() : '';
    let id = rawId && !usedIds.has(rawId) && !rawId.startsWith('builtin_')
      ? rawId
      : `preset_${Date.now()}_${i}_${Math.random().toString(36).slice(2, 6)}`;
    while (usedIds.has(id)) {
      id = `preset_${Date.now()}_${i}_${Math.random().toString(36).slice(2, 7)}`;
    }
    usedIds.add(id);

    const style = migrateLegacyStyle(rec.style, rec.detailLevel);
    const resolution = isValidResolution(rec.resolution)
      ? clampResolution(Number(rec.resolution))
      : DEFAULT_RESOLUTION;
    const rawSeed = typeof rec.seed === 'number' && Number.isFinite(rec.seed) ? Math.round(rec.seed) : 719341;
    const seed = rawSeed > 0 ? Math.min(9999999, rawSeed) : 719341;
    const thumb =
      typeof rec.thumbnail === 'string' && rec.thumbnail.startsWith('data:image/')
        ? rec.thumbnail
        : '';

    imported.push({
      id,
      tabId,
      name,
      favorite: Boolean(rec.favorite),
      thumbnail: thumb,
      params: mergedParams as TParams,
      seed,
      tile: Boolean(rec.tile),
      resolution,
      style,
      createdAt:
        typeof rec.createdAt === 'number' && Number.isFinite(rec.createdAt)
          ? rec.createdAt
          : Date.now() - i,
    });
  }

  return { imported, skipped };
}

export function captureCanvasThumbnail(
  source: HTMLCanvasElement | null,
  size = 128,
  pixelated = false
): string {
  if (!source || source.width === 0 || source.height === 0) return '';
  const thumb = document.createElement('canvas');
  thumb.width = size;
  thumb.height = size;
  const ctx = thumb.getContext('2d', { alpha: false });
  if (!ctx) return '';
  ctx.imageSmoothingEnabled = !pixelated;
  ctx.drawImage(source, 0, 0, size, size);
  try {
    return pixelated ? thumb.toDataURL('image/png') : thumb.toDataURL('image/jpeg', 0.82);
  } catch {
    return '';
  }
}
