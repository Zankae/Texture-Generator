import {
  SLIDER_SECTIONS,
  type GrassParams,
  type ParamKey,
  type TextureStyle,
} from '../engine/schema';

export interface RandomizableSliderDef<TKey extends string = string> {
  key: TKey;
  min: number;
  max: number;
  step: number;
  styles?: TextureStyle[];
}

export interface RandomizableSection<TKey extends string = string> {
  styles?: TextureStyle[];
  sliders: RandomizableSliderDef<TKey>[];
}

/**
 * Picks a uniformly distributed step value across the entire inclusive [min, max] span
 * of a slider, giving every discrete step — including both endpoints — equal probability.
 */
function pickUniformSliderValue<TKey extends string>(def: RandomizableSliderDef<TKey>): number {
  const span = def.max - def.min;
  if (span <= 0 || def.step <= 0) return def.min;

  const numSteps = Math.max(0, Math.round(span / def.step));
  const stepIndex = Math.floor(Math.random() * (numSteps + 1));
  const raw = def.min + stepIndex * def.step;
  const clamped = Math.max(def.min, Math.min(def.max, raw));
  const decimals = def.step < 1 ? Math.max(2, String(def.step).split('.')[1]?.length ?? 2) : 0;
  return Number(clamped.toFixed(decimals));
}

/**
 * Generic uniform full-range parameter randomizer for any material schema (Grass, Dirt, etc.).
 */
export function randomizeParams<TKey extends string>(
  current: Record<TKey, number>,
  sections: RandomizableSection<TKey>[],
  style: TextureStyle,
  lockedParams: ReadonlySet<TKey>
): Record<TKey, number> {
  const next = { ...current };

  for (const section of sections) {
    if (section.styles && !section.styles.includes(style)) continue;

    for (const slider of section.sliders) {
      if (slider.styles && !slider.styles.includes(style)) continue;
      if (lockedParams.has(slider.key)) continue;

      next[slider.key] = pickUniformSliderValue(slider);
    }
  }

  return next;
}

/**
 * Grass convenience wrapper preserving existing imports.
 */
export function randomizeGrassParams(
  current: GrassParams,
  style: TextureStyle,
  lockedParams: ReadonlySet<ParamKey>
): GrassParams {
  return randomizeParams(current, SLIDER_SECTIONS, style, lockedParams) as GrassParams;
}
