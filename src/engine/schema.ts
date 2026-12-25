import { formatTimeOfDay } from './timeOfDay';

export type DetailLevel = 'low' | 'medium' | 'high' | 'max';

export type PbrMapChannel = 'albedo' | 'normal' | 'height' | 'roughness' | 'ao';

export interface PbrMapChannelInfo {
  id: PbrMapChannel;
  label: string;
  shortLabel: string;
  fileSuffix: string;
  description: string;
}

export const PBR_MAP_CHANNELS: PbrMapChannelInfo[] = [
  {
    id: 'albedo',
    label: 'Color',
    shortLabel: 'Color',
    fileSuffix: 'albedo',
    description: 'Full color base texture (Albedo)',
  },
  {
    id: 'normal',
    label: 'Normal',
    shortLabel: 'Normal',
    fileSuffix: 'normal',
    description: 'Tangent-space surface normal map (OpenGL)',
  },
  {
    id: 'height',
    label: 'Height',
    shortLabel: 'Height',
    fileSuffix: 'height',
    description: 'Grayscale height map with level water puddles & emergent turf (for POM & displacement)',
  },
  {
    id: 'roughness',
    label: 'Roughness',
    shortLabel: 'Rough',
    fileSuffix: 'roughness',
    description: 'Surface micro-roughness (blade sheen & moisture)',
  },
  {
    id: 'ao',
    label: 'Ambient Occlusion',
    shortLabel: 'AO',
    fileSuffix: 'ao',
    description: 'Crevice and root cavity shadowing',
  },
];

export const PBR_MAP_CHANNEL_BY_ID: Record<PbrMapChannel, PbrMapChannelInfo> = {
  albedo: PBR_MAP_CHANNELS[0],
  normal: PBR_MAP_CHANNELS[1],
  height: PBR_MAP_CHANNELS[2],
  roughness: PBR_MAP_CHANNELS[3],
  ao: PBR_MAP_CHANNELS[4],
};

export interface DetailLevelInfo {
  value: DetailLevel;
  label: string;
  shortLabel: string;
  subtitle: string;
}

export const DETAIL_LEVELS: DetailLevelInfo[] = [
  { value: 'low', label: 'Low', shortLabel: 'Low', subtitle: 'Pixel Art' },
  { value: 'medium', label: 'Medium', shortLabel: 'Med', subtitle: 'Painterly Oil' },
  { value: 'high', label: 'High', shortLabel: 'High', subtitle: 'Detailed 3D' },
  { value: 'max', label: 'Max', shortLabel: 'Max', subtitle: 'Ultra Botanical' },
];

export const DETAIL_LEVEL_BY_KEY: Record<DetailLevel, DetailLevelInfo> = {
  low: DETAIL_LEVELS[0],
  medium: DETAIL_LEVELS[1],
  high: DETAIL_LEVELS[2],
  max: DETAIL_LEVELS[3],
};

export function getNextDetailLevel(cur: DetailLevel): DetailLevel {
  if (cur === 'low') return 'medium';
  if (cur === 'medium') return 'high';
  if (cur === 'high') return 'max';
  return 'low';
}

export function isValidDetailLevel(v: unknown): v is DetailLevel {
  return v === 'low' || v === 'medium' || v === 'high' || v === 'max';
}

export type ParamKey =
  // Pixel Art (Low LOD)
  | 'pixelSize'
  | 'pixelPaletteStyle'
  | 'pixelPaletteColors'
  | 'pixelHueRamp'
  | 'pixelDitherPattern'
  | 'pixelDitherAmount'
  | 'pixelOutline'
  | 'pixelClusterSimplify'
  | 'pixelContrast'
  // Painterly Oil (Medium LOD)
  | 'oilBrushType'
  | 'oilPaintStyle'
  | 'oilBrushScale'
  | 'oilBlend'
  | 'oilWetness'
  | 'oilSmudge'
  | 'oilImpasto'
  | 'oilToneSteps'
  | 'oilColorJitter'
  // Botanical Realism (Max LOD)
  | 'maxSubsurface'
  | 'maxLeafVeins'
  | 'maxGroundThatch'
  // Ground & Terrain Height
  | 'largeTerrainRelief'
  | 'largeTerrainScale'
  | 'terrainRelief'
  | 'terrainScale'
  | 'terrainMicroBump'
  | 'terrainShadow'
  | 'heightGrassInfluence'
  | 'soilBrightness'
  | 'soilWarmth'
  | 'soilGrit'
  | 'soilMoisture'
  // Amount & Turf
  | 'density'
  | 'depthSlices'
  | 'grassScale'
  | 'tuftClustering'
  | 'tuftSpread'
  | 'bareSoil'
  // Blade Shape
  | 'bladeLength'
  | 'lengthVar'
  | 'bladeWidth'
  | 'tipTaper'
  | 'bladeCurvature'
  | 'bladeSBend'
  | 'uprightness'
  // Growth & Wind
  | 'radialSplay'
  | 'windStrength'
  | 'windDir'
  | 'organicFlow'
  | 'flowScale'
  | 'dirChaos'
  // Color & Mix
  | 'hueShift'
  | 'saturation'
  | 'brightness'
  | 'rootTipContrast'
  | 'tipClamp'
  | 'colorVar'
  | 'dryStrawMix'
  | 'emeraldMix'
  // Other Plants (Clover, Weeds & Small Flowers)
  | 'cloverFlecks'
  | 'weeds'
  | 'weedVariety'
  | 'wildflowers'
  | 'flowerPalette'
  | 'plantScale'
  | 'plantClustering'
  | 'plantShadow'
  // Lighting & Shadows
  | 'timeOfDay'
  | 'sunAngle'
  | 'sunElevation'
  | 'shadowOpacity'
  | 'shadowLength'
  | 'rootAO'
  | 'tipSpecular'
  | 'macroShade'
  // Weather & Surface Conditions
  | 'wetness'
  | 'rainPuddles'
  | 'puddleRipples'
  | 'dewDrops'
  | 'frostSnow'
  // Animation & Wind Modulation
  | 'animWindGust'
  | 'animBladeFlutter'
  | 'animWindSwirl'
  | 'animWaveScale'
  | 'animPlantSway'
  | 'animCloudDrift'
  | 'animRippleLoop'
  | 'animSpeed';

/**
 * Exact minimal GPU layer set invalidated when a parameter changes:
 * - 'composite': <0.5ms fullscreen shader only (color grading, cloud shade, weather/surface, pixel art & oil post)
 * - 'clover':    <1ms other-plants FBO (clovers, weeds & wildflowers) + composite only (zero grass/ground redraw!)
 * - 'ground':    ~1ms ground/soil FBO + composite only (zero grass/plants redraw!)
 * - 'grass':     GPU instanced grass FBO + composite (reuses cached terrain & ground!)
 * - 'all-lit':   ground + grass + other-plants (reuses cached terrain heightmap!)
 * - 'terrain':   terrain heightmap + ground + grass + other-plants
 */
export type LayerDirtyScope =
  | 'composite'
  | 'clover'
  | 'ground'
  | 'grass'
  | 'all-lit'
  | 'terrain';

export type GrassParams = Record<ParamKey, number>;

export interface SliderDef {
  key: ParamKey;
  label: string;
  min: number;
  max: number;
  step: number;
  def: number;
  scope: LayerDirtyScope;
  fmt: (v: number) => string;
  /** Optional discrete option labels rendered as compact selector buttons instead of a range slider */
  options?: string[];
  /** If defined, slider is shown only in these detail levels */
  lods?: DetailLevel[];
}

export interface SliderSection {
  id: string;
  title: string;
  defaultOpen: boolean;
  /** If defined, section is shown only in these detail levels */
  lods?: DetailLevel[];
  sliders: SliderDef[];
}

export type TextureResolution =
  | 32
  | 48
  | 64
  | 96
  | 128
  | 192
  | 256
  | 384
  | 512
  | 1024
  | 2048
  | 3072
  | 4096
  | 8192;

export type TileGridSize = 1 | 2 | 3 | 4;

export interface ResolutionOption {
  value: TextureResolution;
  label: string;
}

export const ALL_RESOLUTIONS: TextureResolution[] = [
  32, 48, 64, 96, 128, 192, 256, 384, 512, 1024, 2048, 3072, 4096, 8192,
];

export const RESOLUTIONS_BY_LOD: Record<DetailLevel, ResolutionOption[]> = {
  low: [
    { value: 32, label: '32px' },
    { value: 48, label: '48px' },
    { value: 64, label: '64px' },
    { value: 96, label: '96px' },
    { value: 128, label: '128px' },
    { value: 192, label: '192px' },
    { value: 256, label: '256px' },
    { value: 384, label: '384px' },
    { value: 512, label: '512px' },
    { value: 1024, label: '1K' },
    { value: 2048, label: '2K' },
  ],
  medium: [
    { value: 1024, label: '1K' },
    { value: 2048, label: '2K' },
    { value: 3072, label: '3K' },
    { value: 4096, label: '4K' },
  ],
  high: [
    { value: 1024, label: '1K' },
    { value: 2048, label: '2K' },
    { value: 3072, label: '3K' },
    { value: 4096, label: '4K' },
  ],
  max: [
    { value: 2048, label: '2K' },
    { value: 3072, label: '3K' },
    { value: 4096, label: '4K' },
    { value: 8192, label: '8K' },
  ],
};

export const DEFAULT_RESOLUTION_BY_LOD: Record<DetailLevel, TextureResolution> = {
  low: 128,
  medium: 1024,
  high: 1024,
  max: 2048,
};

export function isValidResolution(v: unknown): v is TextureResolution {
  return ALL_RESOLUTIONS.includes(Number(v) as TextureResolution);
}

export function formatResolutionLabel(res: TextureResolution): string {
  if (res >= 1024 && res % 1024 === 0) {
    return `${res / 1024}K`;
  }
  return `${res}px`;
}

export function clampResolutionForLod(
  res: number,
  lod: DetailLevel
): TextureResolution {
  const options = RESOLUTIONS_BY_LOD[lod];
  const exact = options.find((o) => o.value === res);
  if (exact) return exact.value;
  let best = options[0].value;
  let bestDist = Math.abs(best - res);
  for (const o of options) {
    const d = Math.abs(o.value - res);
    if (d < bestDist) {
      bestDist = d;
      best = o.value;
    }
  }
  return best;
}

export const PIXEL_PALETTE_LABELS = [
  'Natural',
  '16-Bit RPG',
  'Game Boy',
  'PICO-8',
  'Autumn',
];

export const PIXEL_DITHER_LABELS = [
  'Off',
  'Bayer 4×4',
  'Bayer 2×2',
  'Checker',
];

export const OIL_BRUSH_TYPE_LABELS = [
  'Flat Hog',
  'Round Dab',
  'Palette Knife',
  'Fan Brush',
  'Gouache',
];

export const OIL_PAINT_STYLE_LABELS = [
  'Classic Oil',
  'Wet-on-Wet',
  'Impressionist',
  'Ghibli',
  'Heavy Impasto',
];

export const WEED_VARIETY_LABELS = [
  'Mixed Meadow',
  'Rosettes',
  'Broadleaf',
  'Fern & Ivy',
];

export const FLOWER_PALETTE_LABELS = [
  'Meadow Mix',
  'Daisies',
  'Buttercups',
  'Blue & Violet',
  'Wild Pastel',
];

export const SLIDER_SECTIONS: SliderSection[] = [
  {
    id: 'pixelArt',
    title: 'Pixel Art',
    defaultOpen: true,
    lods: ['low'],
    sliders: [
      {
        key: 'pixelSize',
        label: 'Pixel Scale',
        min: 1,
        max: 8,
        step: 1,
        def: 1,
        scope: 'all-lit',
        fmt: (v) => `${v}×`,
      },
      {
        key: 'pixelPaletteStyle',
        label: 'Palette Style',
        min: 0,
        max: 4,
        step: 1,
        def: 1,
        scope: 'composite',
        options: PIXEL_PALETTE_LABELS,
        fmt: (v) => PIXEL_PALETTE_LABELS[Math.round(v)] ?? 'Natural',
      },
      {
        key: 'pixelPaletteColors',
        label: 'Color Steps',
        min: 3,
        max: 24,
        step: 1,
        def: 8,
        scope: 'composite',
        fmt: (v) => `${v}`,
      },
      {
        key: 'pixelHueRamp',
        label: 'Hue-Shift Ramp',
        min: 0,
        max: 100,
        step: 1,
        def: 52,
        scope: 'composite',
        fmt: (v) => `${v}%`,
      },
      {
        key: 'pixelDitherPattern',
        label: 'Dither Pattern',
        min: 0,
        max: 3,
        step: 1,
        def: 1,
        scope: 'composite',
        options: PIXEL_DITHER_LABELS,
        fmt: (v) => PIXEL_DITHER_LABELS[Math.round(v)] ?? 'Off',
      },
      {
        key: 'pixelDitherAmount',
        label: 'Dither Strength',
        min: 0,
        max: 100,
        step: 1,
        def: 36,
        scope: 'composite',
        fmt: (v) => `${v}%`,
      },
      {
        key: 'pixelOutline',
        label: 'Tuft Outline',
        min: 0,
        max: 100,
        step: 1,
        def: 35,
        scope: 'composite',
        fmt: (v) => `${v}%`,
      },
      {
        key: 'pixelClusterSimplify',
        label: 'Tuft Chunkiness',
        min: 0,
        max: 100,
        step: 1,
        def: 55,
        scope: 'grass',
        fmt: (v) => `${v}%`,
      },
      {
        key: 'pixelContrast',
        label: 'Pixel Contrast',
        min: 0,
        max: 100,
        step: 1,
        def: 45,
        scope: 'composite',
        fmt: (v) => `${v}%`,
      },
    ],
  },
  {
    id: 'painterlyOil',
    title: 'Painterly Oil',
    defaultOpen: true,
    lods: ['medium'],
    sliders: [
      {
        key: 'oilBrushType',
        label: 'Brush Type',
        min: 0,
        max: 4,
        step: 1,
        def: 0,
        scope: 'grass',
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
        def: 1.45,
        scope: 'grass',
        fmt: (v) => `${v.toFixed(2)}×`,
      },
      {
        key: 'oilBlend',
        label: 'Oil Blend',
        min: 0,
        max: 100,
        step: 1,
        def: 68,
        scope: 'composite',
        fmt: (v) => `${v}%`,
      },
      {
        key: 'oilWetness',
        label: 'Wet Paint',
        min: 0,
        max: 100,
        step: 1,
        def: 35,
        scope: 'composite',
        fmt: (v) => `${v}%`,
      },
      {
        key: 'oilSmudge',
        label: 'Paint Smudge',
        min: 0,
        max: 100,
        step: 1,
        def: 30,
        scope: 'composite',
        fmt: (v) => `${v}%`,
      },
      {
        key: 'oilImpasto',
        label: 'Impasto Relief',
        min: 0,
        max: 100,
        step: 1,
        def: 54,
        scope: 'composite',
        fmt: (v) => `${v}%`,
      },
      {
        key: 'oilToneSteps',
        label: 'Stylized Shading',
        min: 0,
        max: 100,
        step: 1,
        def: 38,
        scope: 'composite',
        fmt: (v) => `${v}%`,
      },
      {
        key: 'oilColorJitter',
        label: 'Pigment Mix',
        min: 0,
        max: 100,
        step: 1,
        def: 45,
        scope: 'grass',
        fmt: (v) => `${v}%`,
      },
    ],
  },
  {
    id: 'maxBotanical',
    title: 'Botanical Realism',
    defaultOpen: true,
    lods: ['max'],
    sliders: [
      {
        key: 'maxSubsurface',
        label: 'Backlit Glow',
        min: 0,
        max: 100,
        step: 1,
        def: 58,
        scope: 'grass',
        fmt: (v) => `${v}%`,
      },
      {
        key: 'maxLeafVeins',
        label: 'Leaf Veins & Rib',
        min: 0,
        max: 100,
        step: 1,
        def: 68,
        scope: 'grass',
        fmt: (v) => `${v}%`,
      },
      {
        key: 'maxGroundThatch',
        label: 'Ground Thatch',
        min: 0,
        max: 100,
        step: 1,
        def: 55,
        scope: 'ground',
        fmt: (v) => `${v}%`,
      },
    ],
  },
  {
    id: 'ground',
    title: 'Ground & Terrain',
    defaultOpen: true,
    sliders: [
      { key: 'largeTerrainRelief', label: 'Large Bumps', min: 0, max: 100, step: 1, def: 30, scope: 'terrain', fmt: (v) => `${v}%` },
      { key: 'largeTerrainScale', label: 'Large Scale', min: 0.5, max: 3.0, step: 0.1, def: 1.5, scope: 'terrain', fmt: (v) => `${v.toFixed(1)}×` },
      { key: 'terrainRelief', label: 'Small Bumps', min: 0, max: 100, step: 1, def: 25, scope: 'terrain', fmt: (v) => `${v}%` },
      { key: 'terrainScale', label: 'Small Scale', min: 0.5, max: 3.0, step: 0.1, def: 1.2, scope: 'terrain', fmt: (v) => `${v.toFixed(1)}×` },
      { key: 'terrainMicroBump', label: 'Micro Roughness', min: 0, max: 100, step: 1, def: 30, scope: 'terrain', lods: ['medium', 'high', 'max'], fmt: (v) => `${v}%` },
      { key: 'terrainShadow', label: 'Terrain Shadows', min: 0, max: 100, step: 1, def: 55, scope: 'all-lit', fmt: (v) => `${v}%` },
      { key: 'heightGrassInfluence', label: 'Height → Grass', min: 0, max: 100, step: 1, def: 65, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'soilBrightness', label: 'Soil Brightness', min: 0, max: 100, step: 1, def: 26, scope: 'ground', fmt: (v) => `${v}%` },
      { key: 'soilWarmth', label: 'Soil Clay Tone', min: -50, max: 50, step: 1, def: 0, scope: 'ground', fmt: (v) => `${v > 0 ? '+' : ''}${v}` },
      { key: 'soilGrit', label: 'Grit & Pebbles', min: 0, max: 100, step: 1, def: 45, scope: 'ground', fmt: (v) => `${v}%` },
      { key: 'soilMoisture', label: 'Crevice Dampness', min: 0, max: 100, step: 1, def: 30, scope: 'ground', fmt: (v) => `${v}%` },
    ],
  },
  {
    id: 'amount',
    title: 'Density & Turf',
    defaultOpen: true,
    sliders: [
      { key: 'density', label: 'Density', min: 20, max: 500, step: 5, def: 120, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'depthSlices', label: 'Depth Layers', min: 4, max: 16, step: 1, def: 10, scope: 'grass', lods: ['medium', 'high', 'max'], fmt: (v) => `${v}` },
      { key: 'grassScale', label: 'Scale', min: 0.4, max: 2.2, step: 0.05, def: 1.0, scope: 'grass', fmt: (v) => `${v.toFixed(2)}×` },
      { key: 'tuftClustering', label: 'Tuft Clustering', min: 0, max: 100, step: 1, def: 65, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'tuftSpread', label: 'Tuft Spread', min: 0.4, max: 2.2, step: 0.05, def: 1.0, scope: 'grass', fmt: (v) => `${v.toFixed(2)}×` },
      { key: 'bareSoil', label: 'Bare Soil', min: 0, max: 60, step: 1, def: 0, scope: 'terrain', fmt: (v) => `${v}%` },
    ],
  },
  {
    id: 'shape',
    title: 'Blade Shape',
    defaultOpen: false,
    sliders: [
      { key: 'bladeLength', label: 'Length', min: 0.3, max: 2.5, step: 0.05, def: 1.0, scope: 'grass', fmt: (v) => `${v.toFixed(2)}×` },
      { key: 'lengthVar', label: 'Length Variation', min: 0, max: 100, step: 1, def: 45, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'bladeWidth', label: 'Width', min: 0.4, max: 2.4, step: 0.05, def: 1.0, scope: 'grass', fmt: (v) => `${v.toFixed(2)}×` },
      { key: 'tipTaper', label: 'Tip Taper', min: 0, max: 100, step: 1, def: 85, scope: 'grass', lods: ['medium', 'high', 'max'], fmt: (v) => `${v}%` },
      { key: 'bladeCurvature', label: 'Curvature', min: 0, max: 100, step: 1, def: 35, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'bladeSBend', label: 'S-Bend', min: 0, max: 100, step: 1, def: 12, scope: 'grass', lods: ['medium', 'high', 'max'], fmt: (v) => `${v}%` },
      { key: 'uprightness', label: 'Uprightness', min: 0, max: 100, step: 1, def: 74, scope: 'grass', fmt: (v) => `${v}%` },
    ],
  },
  {
    id: 'growth',
    title: 'Growth & Wind',
    defaultOpen: false,
    sliders: [
      { key: 'radialSplay', label: 'Tuft Splay', min: 0, max: 100, step: 1, def: 80, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'windStrength', label: 'Wind Lean', min: 0, max: 100, step: 1, def: 0, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'windDir', label: 'Wind Angle', min: 0, max: 360, step: 1, def: 45, scope: 'grass', fmt: (v) => `${v}°` },
      { key: 'organicFlow', label: 'Swirl Flow', min: 0, max: 100, step: 1, def: 0, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'flowScale', label: 'Flow Scale', min: 0.5, max: 3.0, step: 0.05, def: 1.0, scope: 'grass', fmt: (v) => `${v.toFixed(2)}×` },
      { key: 'dirChaos', label: 'Chaos', min: 0, max: 100, step: 1, def: 70, scope: 'grass', fmt: (v) => `${v}%` },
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
      { key: 'rootTipContrast', label: 'Root-Tip Contrast', min: 0, max: 100, step: 1, def: 68, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'tipClamp', label: 'Tip Highlights', min: 0, max: 100, step: 1, def: 35, scope: 'composite', fmt: (v) => `${v}%` },
      { key: 'colorVar', label: 'Color Variation', min: 0, max: 100, step: 1, def: 50, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'dryStrawMix', label: 'Dry Straw', min: 0, max: 50, step: 1, def: 3, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'emeraldMix', label: 'Emerald Accent', min: 0, max: 45, step: 1, def: 10, scope: 'grass', fmt: (v) => `${v}%` },
    ],
  },
  {
    id: 'otherPlants',
    title: 'Other Plants',
    defaultOpen: false,
    sliders: [
      { key: 'cloverFlecks', label: 'Clover Flecks', min: 0, max: 100, step: 1, def: 0, scope: 'clover', fmt: (v) => `${v}%` },
      { key: 'weeds', label: 'Weeds', min: 0, max: 100, step: 1, def: 0, scope: 'clover', fmt: (v) => `${v}%` },
      {
        key: 'weedVariety',
        label: 'Weed Types',
        min: 0,
        max: 3,
        step: 1,
        def: 0,
        scope: 'clover',
        options: WEED_VARIETY_LABELS,
        fmt: (v) => WEED_VARIETY_LABELS[Math.round(v)] ?? 'Mixed Meadow',
      },
      { key: 'wildflowers', label: 'Small Flowers', min: 0, max: 100, step: 1, def: 0, scope: 'clover', fmt: (v) => `${v}%` },
      {
        key: 'flowerPalette',
        label: 'Flower Colors',
        min: 0,
        max: 4,
        step: 1,
        def: 0,
        scope: 'clover',
        options: FLOWER_PALETTE_LABELS,
        fmt: (v) => FLOWER_PALETTE_LABELS[Math.round(v)] ?? 'Meadow Mix',
      },
      { key: 'plantScale', label: 'Plant Scale', min: 0.5, max: 2.2, step: 0.05, def: 1.0, scope: 'clover', fmt: (v) => `${v.toFixed(2)}×` },
      { key: 'plantClustering', label: 'Patch Clustering', min: 0, max: 100, step: 1, def: 55, scope: 'clover', fmt: (v) => `${v}%` },
      { key: 'plantShadow', label: 'Plant Shadows', min: 0, max: 100, step: 1, def: 100, scope: 'clover', fmt: (v) => `${v}%` },
    ],
  },
  {
    id: 'lighting',
    title: 'Lighting & Shadows',
    defaultOpen: false,
    sliders: [
      { key: 'timeOfDay', label: 'Time of Day', min: 0, max: 24, step: 0.25, def: 13.5, scope: 'all-lit', fmt: (v) => formatTimeOfDay(v) },
      { key: 'sunAngle', label: 'Sun Angle', min: 0, max: 360, step: 1, def: 315, scope: 'all-lit', fmt: (v) => `${v}°` },
      { key: 'sunElevation', label: 'Sun Elevation', min: 15, max: 85, step: 1, def: 55, scope: 'all-lit', fmt: (v) => `${v}°` },
      { key: 'shadowOpacity', label: 'Blade Shadows', min: 0, max: 100, step: 1, def: 58, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'shadowLength', label: 'Shadow Length', min: 0.3, max: 2.5, step: 0.05, def: 1.0, scope: 'grass', fmt: (v) => `${v.toFixed(2)}×` },
      { key: 'rootAO', label: 'Root AO', min: 0, max: 100, step: 1, def: 62, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'tipSpecular', label: 'Tip Sheen', min: 0, max: 100, step: 1, def: 8, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'macroShade', label: 'Cloud Shade', min: 0, max: 100, step: 1, def: 0, scope: 'composite', fmt: (v) => `${v}%` },
    ],
  },
  {
    id: 'weather',
    title: 'Weather & Surface',
    defaultOpen: false,
    sliders: [
      { key: 'wetness', label: 'Surface Wetness', min: 0, max: 100, step: 1, def: 0, scope: 'composite', fmt: (v) => `${v}%` },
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
      { key: 'animWindGust', label: 'Wind Gusts', min: 0, max: 100, step: 1, def: 50, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'animBladeFlutter', label: 'Blade Flutter', min: 0, max: 100, step: 1, def: 38, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'animWindSwirl', label: 'Wind Swirl', min: 0, max: 100, step: 1, def: 22, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'animWaveScale', label: 'Gust Waves', min: 1, max: 4, step: 1, def: 2, scope: 'grass', fmt: (v) => `${v}×` },
      { key: 'animPlantSway', label: 'Plant Sway', min: 0, max: 100, step: 1, def: 36, scope: 'clover', fmt: (v) => `${v}%` },
      { key: 'animCloudDrift', label: 'Cloud Drift', min: 0, max: 100, step: 1, def: 0, scope: 'composite', fmt: (v) => `${v}%` },
      { key: 'animRippleLoop', label: 'Rain Ripple Motion', min: 0, max: 100, step: 1, def: 60, scope: 'composite', fmt: (v) => `${v}%` },
      { key: 'animSpeed', label: 'Playback Speed', min: 0.25, max: 3.0, step: 0.05, def: 1.0, scope: 'composite', fmt: (v) => `${v.toFixed(2)}×` },
    ],
  },
];

export const SLIDER_BY_KEY: Record<ParamKey, SliderDef> = SLIDER_SECTIONS.reduce(
  (acc, sec) => {
    for (const s of sec.sliders) acc[s.key] = s;
    return acc;
  },
  {} as Record<ParamKey, SliderDef>
);

export const DEFAULT_PARAMS: GrassParams = SLIDER_SECTIONS.reduce((acc, sec) => {
  for (const s of sec.sliders) {
    acc[s.key] = s.def;
  }
  return acc;
}, {} as GrassParams);
