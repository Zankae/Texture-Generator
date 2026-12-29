import {
  SLIDER_SECTIONS,
  type GrassParams,
  type ParamKey,
  type SliderDef,
  type TextureStyle,
} from '../engine/schema';

/**
 * Picks a uniformly distributed step value across the entire inclusive [min, max] span
 * of a slider, giving every discrete step — including both endpoints — equal probability.
 */
function pickUniformSliderValue(def: SliderDef): number {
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
 * Uniform full-range parameter randomizer.
 * Randomizes every unlocked parameter applicable to the active style equally across its
 * full [min, max] span. Locked parameters always keep their exact current values.
 */
export function randomizeGrassParams(
  current: GrassParams,
  style: TextureStyle,
  lockedParams: ReadonlySet<ParamKey>
): GrassParams {
  const next: GrassParams = { ...current };

  for (const section of SLIDER_SECTIONS) {
    if (section.styles && !section.styles.includes(style)) continue;

    for (const slider of section.sliders) {
      if (slider.styles && !slider.styles.includes(style)) continue;
      if (lockedParams.has(slider.key)) continue;

      next[slider.key] = pickUniformSliderValue(slider);
    }
  }

  return next;
}
