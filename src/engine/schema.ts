export type ParamKey =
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
  | 'cloverFlecks'
  // Lighting & Shadows
  | 'sunAngle'
  | 'sunElevation'
  | 'shadowOpacity'
  | 'shadowLength'
  | 'rootAO'
  | 'tipSpecular'
  | 'macroShade';

/**
 * Exact minimal GPU layer set invalidated when a parameter changes:
 * - 'composite': <0.5ms fullscreen shader only (hue/sat/bri/tipClamp/macroShade)
 * - 'clover':    <1ms clover FBO + composite only (zero grass/ground redraw!)
 * - 'ground':    ~1ms ground/dirt FBO + composite only (zero grass/clover redraw!)
 * - 'grass':     GPU instanced grass FBO + composite (reuses cached terrain & ground!)
 * - 'all-lit':   ground + grass + clover (reuses cached terrain heightmap!)
 * - 'terrain':   terrain heightmap + ground + grass + clover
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
}

export interface SliderSection {
  id: string;
  title: string;
  defaultOpen: boolean;
  sliders: SliderDef[];
}

export type TextureResolution = 1024 | 2048 | 3072 | 4096;
export type TileGridSize = 1 | 2 | 3 | 4;

export const RESOLUTIONS: { value: TextureResolution; label: string }[] = [
  { value: 1024, label: '1K' },
  { value: 2048, label: '2K' },
  { value: 3072, label: '3K' },
  { value: 4096, label: '4K' },
];

export const SLIDER_SECTIONS: SliderSection[] = [
  {
    id: 'ground',
    title: 'Ground & Terrain',
    defaultOpen: true,
    sliders: [
      { key: 'largeTerrainRelief', label: 'Large Bumps', min: 0, max: 100, step: 1, def: 30, scope: 'terrain', fmt: (v) => `${v}%` },
      { key: 'largeTerrainScale', label: 'Large Scale', min: 0.5, max: 3.0, step: 0.1, def: 1.5, scope: 'terrain', fmt: (v) => `${v.toFixed(1)}×` },
      { key: 'terrainRelief', label: 'Small Bumps', min: 0, max: 100, step: 1, def: 25, scope: 'terrain', fmt: (v) => `${v}%` },
      { key: 'terrainScale', label: 'Small Scale', min: 0.5, max: 3.0, step: 0.1, def: 1.2, scope: 'terrain', fmt: (v) => `${v.toFixed(1)}×` },
      { key: 'terrainMicroBump', label: 'Micro Roughness', min: 0, max: 100, step: 1, def: 30, scope: 'terrain', fmt: (v) => `${v}%` },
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
      { key: 'depthSlices', label: 'Depth Layers', min: 4, max: 16, step: 1, def: 10, scope: 'grass', fmt: (v) => `${v}` },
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
      { key: 'tipTaper', label: 'Tip Taper', min: 0, max: 100, step: 1, def: 85, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'bladeCurvature', label: 'Curvature', min: 0, max: 100, step: 1, def: 35, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'bladeSBend', label: 'S-Bend', min: 0, max: 100, step: 1, def: 12, scope: 'grass', fmt: (v) => `${v}%` },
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
      { key: 'brightness', label: 'Brightness', min: 60, max: 140, step: 1, def: 100, scope: 'composite', fmt: (v) => `${v}%` },
      { key: 'rootTipContrast', label: 'Root-Tip Contrast', min: 0, max: 100, step: 1, def: 68, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'tipClamp', label: 'Tip Highlights', min: 0, max: 100, step: 1, def: 35, scope: 'composite', fmt: (v) => `${v}%` },
      { key: 'colorVar', label: 'Color Variation', min: 0, max: 100, step: 1, def: 50, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'dryStrawMix', label: 'Dry Straw', min: 0, max: 50, step: 1, def: 3, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'emeraldMix', label: 'Emerald Accent', min: 0, max: 45, step: 1, def: 10, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'cloverFlecks', label: 'Clover Flecks', min: 0, max: 100, step: 1, def: 0, scope: 'clover', fmt: (v) => `${v}%` },
    ],
  },
  {
    id: 'lighting',
    title: 'Lighting & Shadows',
    defaultOpen: false,
    sliders: [
      { key: 'sunAngle', label: 'Sun Angle', min: 0, max: 360, step: 1, def: 315, scope: 'all-lit', fmt: (v) => `${v}°` },
      { key: 'sunElevation', label: 'Sun Elevation', min: 15, max: 85, step: 1, def: 55, scope: 'all-lit', fmt: (v) => `${v}°` },
      { key: 'shadowOpacity', label: 'Blade Shadows', min: 0, max: 100, step: 1, def: 58, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'shadowLength', label: 'Shadow Length', min: 0.3, max: 2.5, step: 0.05, def: 1.0, scope: 'grass', fmt: (v) => `${v.toFixed(2)}×` },
      { key: 'rootAO', label: 'Root AO', min: 0, max: 100, step: 1, def: 62, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'tipSpecular', label: 'Tip Sheen', min: 0, max: 100, step: 1, def: 8, scope: 'grass', fmt: (v) => `${v}%` },
      { key: 'macroShade', label: 'Cloud Shade', min: 0, max: 100, step: 1, def: 0, scope: 'composite', fmt: (v) => `${v}%` },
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
