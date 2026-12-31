import {
  OIL_BRUSH_TYPE_LABELS,
  OIL_PAINT_STYLE_LABELS,
  type TextureStyle,
} from './schema';
import { formatTimeOfDay } from './timeOfDay';

export type DirtParamKey =
  // Painterly Oil (Painterly style — shared with Grass)
  | 'oilBrushType'
  | 'oilPaintStyle'
  | 'oilBrushScale'
  | 'oilBlend'
  | 'oilWetness'
  | 'oilSmudge'
  | 'oilImpasto'
  | 'oilToneSteps'
  | 'oilColorJitter'
  // Stylized Art (Stylized style — shared with Grass)
  | 'stylizedLook'
  | 'stylizedBands'
  | 'stylizedBandSoftness'
  | 'stylizedOutline'
  | 'stylizedHueShift'
  | 'stylizedSimplify'
  | 'stylizedRimPop'
  | 'stylizedChunkiness'
  // Ground & Terrain Height (shared with Grass)
  | 'largeTerrainRelief'
  | 'largeTerrainScale'
  | 'terrainRelief'
  | 'terrainScale'
  | 'terrainMicroBump'
  | 'terrainShadow'
  | 'soilBrightness'
  | 'soilWarmth'
  | 'soilGrit'
  | 'soilMoisture'
  // Soil Composition & Structure (Dirt-specific)
  | 'soilType'
  | 'clodDensity'
  | 'clodScale'
  | 'clodRelief'
  | 'soilStrata'
  | 'moisturePatches'
  | 'mineralSparkle'
  // Cracks & Erosion (Dirt-specific)
  | 'crackAmount'
  | 'crackScale'
  | 'crackDepth'
  | 'erosionRills'
  | 'trailRuts'
  | 'compaction'
  // Stones & Gravel (Dirt-specific)
  | 'pebbleDensity'
  | 'pebbleScale'
  | 'rockDensity'
  | 'rockScale'
  | 'stoneAngularity'
  | 'stoneColorVar'
  | 'stoneEmbed'
  | 'depthSlices'
  // Debris & Sparse Growth (Dirt-specific)
  | 'twigsRoots'
  | 'leafLitter'
  | 'sparseMoss'
  | 'sparseGrass'
  | 'debrisScale'
  | 'debrisClustering'
  | 'debrisShadow'
  // Color & Mix (shared core + dirt pigments)
  | 'hueShift'
  | 'saturation'
  | 'brightness'
  | 'creviceContrast'
  | 'tipClamp'
  | 'colorVar'
  | 'humusMix'
  | 'ochreMix'
  // Lighting & Shadows (shared with Grass for Time of Day compatibility)
  | 'timeOfDay'
  | 'sunAngle'
  | 'sunElevation'
  | 'shadowOpacity'
  | 'shadowLength'
  | 'rootAO'
  | 'tipSpecular'
  | 'macroShade'
  // Weather & Surface Conditions (shared with Grass)
  | 'wetness'
  | 'rainPuddles'
  | 'puddleRipples'
  | 'dewDrops'
  | 'frostSnow'
  // Animation (adapted for Dirt & Bare Ground)
  | 'animDustDrift'
  | 'animDustDir'
  | 'animDebrisSway'
  | 'animCloudDrift'
  | 'animRippleLoop'
  | 'animSpeed';

/**
 * Minimal GPU layer invalidation scopes for the procedural Dirt engine:
 * - 'composite': fullscreen post/weather/grading/painterly/stylized + PBR output
 * - 'debris':    twigs, fallen leaves & sparse sprouts FBO + composite
 * - 'stones':    pebbles, gravel & rocks FBO (and debris: both share one contact-AO buffer)
 * - 'ground':    soil base, clods, strata, moss & cracks FBO + stones & debris (they sample the soil)
 * - 'all-lit':   ground + stones + debris (reuses cached terrain heightmap)
 * - 'terrain':   terrain heightmap + erosion/ruts/cracks + ground + stones + debris
 */
export type DirtDirtyScope =
  | 'composite'
  | 'debris'
  | 'stones'
  | 'ground'
  | 'all-lit'
  | 'terrain';

export type DirtParams = Record<DirtParamKey, number>;

export interface DirtSliderDef {
  key: DirtParamKey;
  label: string;
  min: number;
  max: number;
  step: number;
  fineStep?: number;
  def: number;
  scope: DirtDirtyScope;
  fmt: (v: number) => string;
  options?: string[];
  styles?: TextureStyle[];
}

export interface DirtSliderSection {
  id: string;
  title: string;
  defaultOpen: boolean;
  styles?: TextureStyle[];
  sliders: DirtSliderDef[];
}

export const SOIL_TYPE_LABELS = [
  'Rich Loam',
  'Red Clay',
  'Dry Silt',
  'Gravel Path',
  'Forest Humus',
  'Muddy Earth',
];

export const DIRT_STYLIZED_LOOK_LABELS = [
  'Storybook Earth',
  'Cel Cartoon',
  'Ghibli Path',
  'Comic Ink',
  'Pastel Ground',
];

export const DIRT_SLIDER_SECTIONS: DirtSliderSection[] = [
  {
    id: 'painterlyOil',
    title: 'Painterly',
    defaultOpen: true,
    styles: ['painterly'],
    sliders: [
      {
        key: 'oilBrushType',
        label: 'Brush Type',
        min: 0,
        max: 4,
        step: 1,
        def: 0,
        scope: 'composite',
        options: OIL_BRUSH_TYPE_LABELS,
        fmt: (v) => OIL_BRUSH_TYPE_LABELS[Math.round(v)] ?? 'Flat Hog',
      },
      {
        key: 'oilPaintStyle',
        label: 'Paint Style',
        min: 0,
        max: 4,
        step: 1,
        def: 0,
        scope: 'composite',
        options: OIL_PAINT_STYLE_LABELS,
        fmt: (v) => OIL_PAINT_STYLE_LABELS[Math.round(v)] ?? 'Classic Oil',
      },
      {
        key: 'oilBrushScale',
        label: 'Brush Size',
        min: 0.6,
        max: 4.5,
        step: 0.05,
        fineStep: 0.01,
        def: 1.5,
        scope: 'composite',
        fmt: (v) => `${v.toFixed(2)}×`,
      },
      {
        key: 'oilBlend',
        label: 'Oil Blend',
        min: 0,
        max: 100,
        step: 1,
        def: 65,
        scope: 'composite',
        fmt: (v) => `${v}%`,
      },
      {
        key: 'oilWetness',
        label: 'Wet Paint',
        min: 0,
        max: 100,
        step: 1,
        def: 32,
        scope: 'composite',
        fmt: (v) => `${v}%`,
      },
      {
        key: 'oilSmudge',
        label: 'Paint Smudge',
        min: 0,
        max: 100,
        step: 1,
        def: 28,
        scope: 'composite',
        fmt: (v) => `${v}%`,
      },
      {
        key: 'oilImpasto',
        label: 'Impasto Relief',
        min: 0,
        max: 100,
        step: 1,
        def: 58,
        scope: 'composite',
        fmt: (v) => `${v}%`,
      },
      {
        key: 'oilToneSteps',
        label: 'Stylized Shading',
        min: 0,
        max: 100,
        step: 1,
        def: 36,
        scope: 'composite',
        fmt: (v) => `${v}%`,
      },
      {
        key: 'oilColorJitter',
        label: 'Pigment Mix',
        min: 0,
        max: 100,
        step: 1,
        def: 42,
        scope: 'composite',
        fmt: (v) => `${v}%`,
      },
    ],
  },
  {
    id: 'stylizedArt',
    title: 'Stylized',
    defaultOpen: true,
    styles: ['stylized'],
    sliders: [
      {
        key: 'stylizedLook',
        label: 'Art Direction',
        min: 0,
        max: 4,
        step: 1,
        def: 0,
        scope: 'composite',
        options: DIRT_STYLIZED_LOOK_LABELS,
        fmt: (v) => DIRT_STYLIZED_LOOK_LABELS[Math.round(v)] ?? 'Storybook Earth',
      },
      {
        key: 'stylizedBands',
        label: 'Cel Tone Bands',
        min: 2,
        max: 10,
        step: 1,
        def: 5,
        scope: 'composite',
        fmt: (v) => `${v}`,
      },
      {
        key: 'stylizedBandSoftness',
        label: 'Shade Softness',
        min: 0,
        max: 100,
        step: 1,
        def: 24,
        scope: 'composite',
        fmt: (v) => `${v}%`,
      },
      {
        key: 'stylizedOutline',
        label: 'Ink Outline',
        min: 0,
        max: 100,
        step: 1,
        def: 44,
        scope: 'composite',
        fmt: (v) => `${v}%`,
      },
      {
        key: 'stylizedHueShift',
        label: 'Warm/Cool Ramp',
        min: 0,
        max: 100,
        step: 1,
        def: 58,
        scope: 'composite',
        fmt: (v) => `${v}%`,
      },
      {
        key: 'stylizedSimplify',
        label: 'Surface Simplify',
        min: 0,
        max: 100,
        step: 1,
        def: 56,
        scope: 'composite',
        fmt: (v) => `${v}%`,
      },
      {
        key: 'stylizedRimPop',
        label: 'Rim & Specular',
        min: 0,
        max: 100,
        step: 1,
        def: 48,
        scope: 'composite',
        fmt: (v) => `${v}%`,
      },
      {
        key: 'stylizedChunkiness',
        label: 'Clod Boldness',
        min: 0,
        max: 100,
        step: 1,
        def: 54,
        scope: 'terrain',
        fmt: (v) => `${v}%`,
      },
    ],
  },
  {
    id: 'soilComposition',
    title: 'Soil Composition',
    defaultOpen: true,
    sliders: [
      {
        key: 'soilType',
        label: 'Soil Type',
        min: 0,
        max: 5,
        step: 1,
        def: 0,
        scope: 'ground',
        options: SOIL_TYPE_LABELS,
        fmt: (v) => SOIL_TYPE_LABELS[Math.round(v)] ?? 'Rich Loam',
      },
      { key: 'clodDensity', label: 'Soil Clods', min: 0, max: 100, step: 1, def: 58, scope: 'terrain', fmt: (v) => `${v}%` },
      { key: 'clodScale', label: 'Clod Scale', min: 0.4, max: 2.6, step: 0.05, fineStep: 0.01, def: 1.0, scope: 'terrain', fmt: (v) => `${v.toFixed(2)}×` },
      { key: 'clodRelief', label: 'Clod Depth', min: 0, max: 100, step: 1, def: 52, scope: 'terrain', fmt: (v) => `${v}%` },
      { key: 'soilStrata', label: 'Mineral Bands', min: 0, max: 100, step: 1, def: 24, scope: 'ground', fmt: (v) => `${v}%` },
      { key: 'moisturePatches', label: 'Moisture Patches', min: 0, max: 100, step: 1, def: 34, scope: 'ground', fmt: (v) => `${v}%` },
      { key: 'mineralSparkle', label: 'Quartz & Sand Flecks', min: 0, max: 100, step: 1, def: 28, scope: 'ground', fmt: (v) => `${v}%` },
    ],
  },
  {
    id: 'ground',
    title: 'Ground & Terrain',
    defaultOpen: true,
    sliders: [
      { key: 'largeTerrainRelief', label: 'Large Mounds', min: 0, max: 100, step: 1, def: 38, scope: 'terrain', fmt: (v) => `${v}%` },
      { key: 'largeTerrainScale', label: 'Large Scale', min: 0.5, max: 3.0, step: 0.1, def: 1.4, scope: 'terrain', fmt: (v) => `${v.toFixed(1)}×` },
      { key: 'terrainRelief', label: 'Small Bumps', min: 0, max: 100, step: 1, def: 42, scope: 'terrain', fmt: (v) => `${v}%` },
      { key: 'terrainScale', label: 'Small Scale', min: 0.5, max: 3.0, step: 0.1, def: 1.3, scope: 'terrain', fmt: (v) => `${v.toFixed(1)}×` },
      { key: 'terrainMicroBump', label: 'Micro Grit', min: 0, max: 100, step: 1, def: 54, scope: 'terrain', fmt: (v) => `${v}%` },
      { key: 'terrainShadow', label: 'Terrain Shadows', min: 0, max: 100, step: 1, def: 62, scope: 'all-lit', fmt: (v) => `${v}%` },
      { key: 'soilBrightness', label: 'Base Brightness', min: 0, max: 100, step: 1, def: 34, scope: 'ground', fmt: (v) => `${v}%` },
      { key: 'soilWarmth', label: 'Clay Warmth', min: -50, max: 50, step: 1, def: 4, scope: 'ground', fmt: (v) => `${v > 0 ? '+' : ''}${v}` },
      { key: 'soilGrit', label: 'Grain & Silt', min: 0, max: 100, step: 1, def: 64, scope: 'ground', fmt: (v) => `${v}%` },
      { key: 'soilMoisture', label: 'Crevice Dampness', min: 0, max: 100, step: 1, def: 36, scope: 'ground', fmt: (v) => `${v}%` },
    ],
  },
  {
    id: 'cracksErosion',
    title: 'Cracks & Erosion',
    defaultOpen: false,
    sliders: [
      { key: 'crackAmount', label: 'Dry Cracks', min: 0, max: 100, step: 1, def: 14, scope: 'terrain', fmt: (v) => `${v}%` },
      { key: 'crackScale', label: 'Crack Cell Size', min: 0.4, max: 2.6, step: 0.05, fineStep: 0.01, def: 1.0, scope: 'terrain', fmt: (v) => `${v.toFixed(2)}×` },
      { key: 'crackDepth', label: 'Crack Depth', min: 0, max: 100, step: 1, def: 62, scope: 'terrain', fmt: (v) => `${v}%` },
      { key: 'erosionRills', label: 'Erosion Rills', min: 0, max: 100, step: 1, def: 18, scope: 'terrain', fmt: (v) => `${v}%` },
      { key: 'trailRuts', label: 'Trail / Wheel Ruts', min: 0, max: 100, step: 1, def: 0, scope: 'terrain', fmt: (v) => `${v}%` },
      { key: 'compaction', label: 'Surface Compaction', min: 0, max: 100, step: 1, def: 22, scope: 'terrain', fmt: (v) => `${v}%` },
    ],
  },
  {
    id: 'stonesGravel',
    title: 'Stones & Gravel',
    defaultOpen: false,
    sliders: [
      { key: 'pebbleDensity', label: 'Pebble Density', min: 0, max: 250, step: 5, fineStep: 1, def: 70, scope: 'stones', fmt: (v) => `${v}%` },
      { key: 'pebbleScale', label: 'Pebble Scale', min: 0.4, max: 2.4, step: 0.05, fineStep: 0.01, def: 1.0, scope: 'stones', fmt: (v) => `${v.toFixed(2)}×` },
      { key: 'rockDensity', label: 'Larger Stones', min: 0, max: 150, step: 5, fineStep: 1, def: 28, scope: 'stones', fmt: (v) => `${v}%` },
      { key: 'rockScale', label: 'Stone Scale', min: 0.4, max: 2.4, step: 0.05, fineStep: 0.01, def: 1.0, scope: 'stones', fmt: (v) => `${v.toFixed(2)}×` },
      { key: 'stoneAngularity', label: 'Stone Angularity', min: 0, max: 100, step: 1, def: 46, scope: 'stones', fmt: (v) => `${v}%` },
      { key: 'stoneColorVar', label: 'Mineral Variety', min: 0, max: 100, step: 1, def: 58, scope: 'stones', fmt: (v) => `${v}%` },
      { key: 'stoneEmbed', label: 'Soil Embedding', min: 0, max: 100, step: 1, def: 48, scope: 'stones', fmt: (v) => `${v}%` },
      { key: 'depthSlices', label: 'Scatter Layers', min: 3, max: 12, step: 1, def: 6, scope: 'stones', fmt: (v) => `${v}` },
    ],
  },
  {
    id: 'debrisGrowth',
    title: 'Debris & Sparse Growth',
    defaultOpen: false,
    sliders: [
      { key: 'twigsRoots', label: 'Twigs & Roots', min: 0, max: 100, step: 1, def: 22, scope: 'debris', fmt: (v) => `${v}%` },
      { key: 'leafLitter', label: 'Dry Leaf Litter', min: 0, max: 100, step: 1, def: 16, scope: 'debris', fmt: (v) => `${v}%` },
      { key: 'sparseMoss', label: 'Crevice Moss', min: 0, max: 100, step: 1, def: 8, scope: 'ground', fmt: (v) => `${v}%` },
      { key: 'sparseGrass', label: 'Sparse Sprouts', min: 0, max: 100, step: 1, def: 6, scope: 'debris', fmt: (v) => `${v}%` },
      { key: 'debrisScale', label: 'Debris Scale', min: 0.5, max: 2.2, step: 0.05, fineStep: 0.01, def: 1.0, scope: 'debris', fmt: (v) => `${v.toFixed(2)}×` },
      { key: 'debrisClustering', label: 'Patch Clustering', min: 0, max: 100, step: 1, def: 52, scope: 'debris', fmt: (v) => `${v}%` },
      { key: 'debrisShadow', label: 'Debris Shadows', min: 0, max: 100, step: 1, def: 85, scope: 'debris', fmt: (v) => `${v}%` },
    ],
  },
  {
    id: 'color',
    title: 'Color & Mix',
    defaultOpen: false,
    sliders: [
      { key: 'hueShift', label: 'Hue Shift', min: -45, max: 45, step: 1, def: 0, scope: 'composite', fmt: (v) => `${v > 0 ? '+' : ''}${v}°` },
      { key: 'saturation', label: 'Saturation', min: 20, max: 180, step: 1, def: 100, scope: 'composite', fmt: (v) => `${v}%` },
      { key: 'brightness', label: 'Brightness', min: 30, max: 140, step: 1, def: 100, scope: 'composite', fmt: (v) => `${v}%` },
      { key: 'creviceContrast', label: 'Crevice Contrast', min: 0, max: 100, step: 1, def: 58, scope: 'ground', fmt: (v) => `${v}%` },
      { key: 'tipClamp', label: 'Peak Highlights', min: 0, max: 100, step: 1, def: 32, scope: 'composite', fmt: (v) => `${v}%` },
      { key: 'colorVar', label: 'Earth Variation', min: 0, max: 100, step: 1, def: 54, scope: 'ground', fmt: (v) => `${v}%` },
      { key: 'humusMix', label: 'Dark Humus', min: 0, max: 100, step: 1, def: 28, scope: 'ground', fmt: (v) => `${v}%` },
      { key: 'ochreMix', label: 'Ochre / Iron Mix', min: 0, max: 100, step: 1, def: 18, scope: 'ground', fmt: (v) => `${v}%` },
    ],
  },
  {
    id: 'lighting',
    title: 'Lighting & Shadows',
    defaultOpen: false,
    sliders: [
      { key: 'timeOfDay', label: 'Time of Day', min: 0, max: 24, step: 0.25, fineStep: 1 / 60, def: 13.5, scope: 'all-lit', fmt: (v) => formatTimeOfDay(v) },
      { key: 'sunAngle', label: 'Sun Angle', min: 0, max: 360, step: 1, def: 315, scope: 'all-lit', fmt: (v) => `${v}°` },
      { key: 'sunElevation', label: 'Sun Elevation', min: 15, max: 85, step: 1, def: 55, scope: 'all-lit', fmt: (v) => `${v}°` },
      { key: 'shadowOpacity', label: 'Stone Shadows', min: 0, max: 100, step: 1, def: 62, scope: 'all-lit', fmt: (v) => `${v}%` },
      { key: 'shadowLength', label: 'Shadow Length', min: 0.3, max: 2.5, step: 0.05, fineStep: 0.01, def: 1.0, scope: 'all-lit', fmt: (v) => `${v.toFixed(2)}×` },
      { key: 'rootAO', label: 'Cavity AO', min: 0, max: 100, step: 1, def: 64, scope: 'all-lit', fmt: (v) => `${v}%` },
      { key: 'tipSpecular', label: 'Mineral Sheen', min: 0, max: 100, step: 1, def: 14, scope: 'all-lit', fmt: (v) => `${v}%` },
      { key: 'macroShade', label: 'Cloud Shade', min: 0, max: 100, step: 1, def: 0, scope: 'composite', fmt: (v) => `${v}%` },
    ],
  },
  {
    id: 'weather',
    title: 'Weather & Surface',
    defaultOpen: false,
    sliders: [
      { key: 'wetness', label: 'Surface Wetness', min: 0, max: 100, step: 1, def: 0, scope: 'stones', fmt: (v) => `${v}%` },
      { key: 'rainPuddles', label: 'Rain Puddles', min: 0, max: 100, step: 1, def: 0, scope: 'composite', fmt: (v) => `${v}%` },
      { key: 'puddleRipples', label: 'Rain Ripples', min: 0, max: 100, step: 1, def: 35, scope: 'composite', fmt: (v) => `${v}%` },
      { key: 'dewDrops', label: 'Morning Dew', min: 0, max: 100, step: 1, def: 0, scope: 'composite', fmt: (v) => `${v}%` },
      { key: 'frostSnow', label: 'Frost & Snow', min: 0, max: 100, step: 1, def: 0, scope: 'composite', fmt: (v) => `${v}%` },
    ],
  },
  {
    id: 'animation',
    title: 'Animation',
    defaultOpen: false,
    sliders: [
      { key: 'animDustDrift', label: 'Dust & Sand Drift', min: 0, max: 100, step: 1, def: 38, scope: 'composite', fmt: (v) => `${v}%` },
      { key: 'animDustDir', label: 'Wind Direction', min: 0, max: 360, step: 1, def: 45, scope: 'composite', fmt: (v) => `${v}°` },
      { key: 'animDebrisSway', label: 'Sprout & Leaf Sway', min: 0, max: 100, step: 1, def: 42, scope: 'debris', fmt: (v) => `${v}%` },
      { key: 'animCloudDrift', label: 'Cloud Drift', min: 0, max: 100, step: 1, def: 20, scope: 'composite', fmt: (v) => `${v}%` },
      { key: 'animRippleLoop', label: 'Rain Ripple Motion', min: 0, max: 100, step: 1, def: 64, scope: 'composite', fmt: (v) => `${v}%` },
      { key: 'animSpeed', label: 'Playback Speed', min: 0.25, max: 3.0, step: 0.05, fineStep: 0.01, def: 1.0, scope: 'composite', fmt: (v) => `${v.toFixed(2)}×` },
    ],
  },
];

export const DIRT_SLIDER_BY_KEY: Record<DirtParamKey, DirtSliderDef> = DIRT_SLIDER_SECTIONS.reduce(
  (acc, sec) => {
    for (const s of sec.sliders) acc[s.key] = s;
    return acc;
  },
  {} as Record<DirtParamKey, DirtSliderDef>
);

export const DEFAULT_DIRT_PARAMS: DirtParams = DIRT_SLIDER_SECTIONS.reduce((acc, sec) => {
  for (const s of sec.sliders) {
    acc[s.key] = s.def;
  }
  return acc;
}, {} as DirtParams);
