import type { GrassParams, TextureResolution, TextureStyle } from '../engine/schema';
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
  /** @deprecated Legacy field kept optional only for migrating older saved presets */
  detailLevel?: string;
  createdAt: number;
}

const PRESETS_STORAGE_KEY = 'texture-generator-user-presets-v1';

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
    return sortUserPresets(all.filter((p) => p && p.tabId === tabId));
  } catch {
    return [];
  }
}

export function saveAllUserPresetsForTab<T = GrassParams>(
  tabId: TextureTabId,
  tabPresets: UserPreset<T>[]
): void {
  try {
    const raw = localStorage.getItem(PRESETS_STORAGE_KEY);
    const existing: UserPreset<unknown>[] = raw ? (JSON.parse(raw) as UserPreset<unknown>[]) : [];
    const others = Array.isArray(existing) ? existing.filter((p) => p && p.tabId !== tabId) : [];
    const merged = [...others, ...tabPresets];
    localStorage.setItem(PRESETS_STORAGE_KEY, JSON.stringify(merged));
  } catch {
    // Ignore storage quota errors
  }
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
