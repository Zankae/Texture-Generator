export type ParamKey =
  | 'density'
  | 'depthSlices'
  | 'grassScale'
  | 'tuftClustering'
  | 'tuftSpread'
  | 'bareSoil'
  | 'bladeLength'
  | 'lengthVar'
  | 'bladeWidth'
  | 'tipTaper'
  | 'bladeCurvature'
  | 'bladeSBend'
  | 'uprightness'
  | 'radialSplay'
  | 'windStrength'
  | 'windDir'
  | 'organicFlow'
  | 'flowScale'
  | 'dirChaos'
  | 'hueShift'
  | 'saturation'
  | 'brightness'
  | 'rootTipContrast'
  | 'tipClamp'
  | 'colorVar'
  | 'dryStrawMix'
  | 'emeraldMix'
  | 'soilBrightness'
  | 'cloverFlecks'
  | 'sunAngle'
  | 'sunElevation'
  | 'shadowOpacity'
  | 'shadowLength'
  | 'rootAO'
  | 'tipSpecular'
  | 'macroShade';

export type GrassParams = Record<ParamKey, number>;

export interface SliderDef {
  key: ParamKey;
  label: string;
  min: number;
  max: number;
  step: number;
  def: number;
  fmt: (v: number) => string;
}

export interface SliderSection {
  id: string;
  title: string;
  defaultOpen: boolean;
  sliders: SliderDef[];
}

export interface StylePreset {
  id: string;
  name: string;
  overrides: Partial<GrassParams>;
}

export type TextureResolution = 1024 | 2048 | 3072 | 4096;

export const RESOLUTIONS: { value: TextureResolution; label: string }[] = [
  { value: 1024, label: '1K' },
  { value: 2048, label: '2K' },
  { value: 3072, label: '3K' },
  { value: 4096, label: '4K' },
];

export const SLIDER_SECTIONS: SliderSection[] = [
  {
    id: 'amount',
    title: '1. Amount & Distribution',
    defaultOpen: true,
    sliders: [
      { key: 'density', label: 'Blade Density / Amount', min: 20, max: 250, step: 5, def: 100, fmt: (v) => `${v}%` },
      { key: 'depthSlices', label: 'Depth Slices / Layers', min: 4, max: 16, step: 1, def: 10, fmt: (v) => `${v}` },
      { key: 'grassScale', label: 'Grass Scale / Zoom', min: 0.4, max: 2.2, step: 0.05, def: 1.0, fmt: (v) => `${v.toFixed(2)}×` },
      { key: 'tuftClustering', label: 'Tuft Clustering', min: 0, max: 100, step: 1, def: 65, fmt: (v) => `${v}%` },
      { key: 'tuftSpread', label: 'Tuft Spread / Radius', min: 0.4, max: 2.2, step: 0.05, def: 1.0, fmt: (v) => `${v.toFixed(2)}×` },
      { key: 'bareSoil', label: 'Bare Soil Patches', min: 0, max: 60, step: 1, def: 0, fmt: (v) => `${v}%` },
    ],
  },
  {
    id: 'shape',
    title: '2. Blade Shape & Geometry',
    defaultOpen: true,
    sliders: [
      { key: 'bladeLength', label: 'Blade Length', min: 0.3, max: 2.5, step: 0.05, def: 1.0, fmt: (v) => `${v.toFixed(2)}×` },
      { key: 'lengthVar', label: 'Length Variation', min: 0, max: 100, step: 1, def: 45, fmt: (v) => `${v}%` },
      { key: 'bladeWidth', label: 'Blade Width / Thickness', min: 0.4, max: 2.4, step: 0.05, def: 1.0, fmt: (v) => `${v.toFixed(2)}×` },
      { key: 'tipTaper', label: 'Tip Taper Sharpness', min: 0, max: 100, step: 1, def: 85, fmt: (v) => `${v}%` },
      { key: 'bladeCurvature', label: 'Blade Curvature / Arch', min: 0, max: 100, step: 1, def: 35, fmt: (v) => `${v}%` },
      { key: 'bladeSBend', label: 'Blade S-Bend / Wave', min: 0, max: 100, step: 1, def: 12, fmt: (v) => `${v}%` },
      { key: 'uprightness', label: 'Uprightness / 3D Tilt', min: 0, max: 100, step: 1, def: 74, fmt: (v) => `${v}%` },
    ],
  },
  {
    id: 'growth',
    title: '3. Growth Style, Wind & Flow',
    defaultOpen: false,
    sliders: [
      { key: 'radialSplay', label: 'Radial Tuft Splay', min: 0, max: 100, step: 1, def: 80, fmt: (v) => `${v}%` },
      { key: 'windStrength', label: 'Wind Strength / Lean', min: 0, max: 100, step: 1, def: 0, fmt: (v) => `${v}%` },
      { key: 'windDir', label: 'Wind Direction', min: 0, max: 360, step: 1, def: 45, fmt: (v) => `${v}°` },
      { key: 'organicFlow', label: 'Organic Flow / Swirl', min: 0, max: 100, step: 1, def: 0, fmt: (v) => `${v}%` },
      { key: 'flowScale', label: 'Flow Scale / Frequency', min: 0.5, max: 3.0, step: 0.05, def: 1.0, fmt: (v) => `${v.toFixed(2)}×` },
      { key: 'dirChaos', label: 'Directional Chaos', min: 0, max: 100, step: 1, def: 70, fmt: (v) => `${v}%` },
    ],
  },
  {
    id: 'color',
    title: '4. Color & Botanical Mix',
    defaultOpen: false,
    sliders: [
      { key: 'hueShift', label: 'Base Hue Shift', min: -45, max: 45, step: 1, def: 0, fmt: (v) => `${v > 0 ? '+' : ''}${v}°` },
      { key: 'saturation', label: 'Saturation', min: 20, max: 180, step: 1, def: 100, fmt: (v) => `${v}%` },
      { key: 'brightness', label: 'Brightness', min: 60, max: 140, step: 1, def: 100, fmt: (v) => `${v}%` },
      { key: 'rootTipContrast', label: 'Root-to-Tip Contrast', min: 0, max: 100, step: 1, def: 68, fmt: (v) => `${v}%` },
      { key: 'tipClamp', label: 'Tip Highlight Brightness', min: 0, max: 100, step: 1, def: 35, fmt: (v) => `${v}%` },
      { key: 'colorVar', label: 'Per-Blade Color Variation', min: 0, max: 100, step: 1, def: 50, fmt: (v) => `${v}%` },
      { key: 'dryStrawMix', label: 'Dry / Straw Blade Mix', min: 0, max: 50, step: 1, def: 3, fmt: (v) => `${v}%` },
      { key: 'emeraldMix', label: 'Deep Emerald Accent Mix', min: 0, max: 45, step: 1, def: 10, fmt: (v) => `${v}%` },
      { key: 'soilBrightness', label: 'Soil Underlayer Brightness', min: 0, max: 100, step: 1, def: 22, fmt: (v) => `${v}%` },
      { key: 'cloverFlecks', label: 'Micro Clover / Flecks', min: 0, max: 100, step: 1, def: 0, fmt: (v) => `${v}%` },
    ],
  },
  {
    id: 'lighting',
    title: '5. Lighting & Shadows',
    defaultOpen: false,
    sliders: [
      { key: 'sunAngle', label: 'Sun Angle / Azimuth', min: 0, max: 360, step: 1, def: 315, fmt: (v) => `${v}°` },
      { key: 'sunElevation', label: 'Sun Elevation', min: 15, max: 85, step: 1, def: 55, fmt: (v) => `${v}°` },
      { key: 'shadowOpacity', label: 'Blade Cast Shadow Opacity', min: 0, max: 100, step: 1, def: 58, fmt: (v) => `${v}%` },
      { key: 'shadowLength', label: 'Shadow Length Multiplier', min: 0.3, max: 2.5, step: 0.05, def: 1.0, fmt: (v) => `${v.toFixed(2)}×` },
      { key: 'rootAO', label: 'Root Ambient Occlusion', min: 0, max: 100, step: 1, def: 62, fmt: (v) => `${v}%` },
      { key: 'tipSpecular', label: 'Tip Specular Sheen', min: 0, max: 100, step: 1, def: 8, fmt: (v) => `${v}%` },
      { key: 'macroShade', label: 'Macro Terrain / Cloud Shade', min: 0, max: 100, step: 1, def: 0, fmt: (v) => `${v}%` },
    ],
  },
];

export const DEFAULT_PARAMS: GrassParams = SLIDER_SECTIONS.reduce((acc, sec) => {
  for (const s of sec.sliders) {
    acc[s.key] = s.def;
  }
  return acc;
}, {} as GrassParams);

export const PRESETS: StylePreset[] = [
  {
    id: 'plush',
    name: 'Plush Meadow',
    overrides: {},
  },
  {
    id: 'putting',
    name: 'Putting Green',
    overrides: {
      density: 155,
      grassScale: 0.72,
      tuftClustering: 30,
      bladeLength: 0.45,
      lengthVar: 18,
      bladeWidth: 0.75,
      uprightness: 88,
      bladeCurvature: 14,
      bladeSBend: 4,
      hueShift: 6,
      saturation: 112,
      brightness: 106,
      rootTipContrast: 52,
      dryStrawMix: 0,
      emeraldMix: 14,
      shadowOpacity: 44,
    },
  },
  {
    id: 'prairie',
    name: 'Wild Prairie',
    overrides: {
      density: 115,
      grassScale: 1.25,
      tuftClustering: 78,
      tuftSpread: 1.3,
      bladeLength: 1.75,
      lengthVar: 80,
      bladeWidth: 1.2,
      bladeCurvature: 62,
      bladeSBend: 34,
      uprightness: 46,
      dirChaos: 85,
      hueShift: -10,
      saturation: 92,
      dryStrawMix: 18,
      emeraldMix: 6,
      cloverFlecks: 18,
    },
  },
  {
    id: 'moss',
    name: 'Velvet Moss',
    overrides: {
      density: 180,
      grassScale: 0.65,
      tuftClustering: 50,
      bladeLength: 0.55,
      lengthVar: 30,
      bladeWidth: 0.62,
      tipTaper: 95,
      bladeCurvature: 18,
      uprightness: 94,
      hueShift: 12,
      saturation: 118,
      brightness: 94,
      rootTipContrast: 76,
      dryStrawMix: 0,
      emeraldMix: 34,
      rootAO: 78,
    },
  },
  {
    id: 'wind',
    name: 'Wind-Swept',
    overrides: {
      density: 110,
      bladeLength: 1.45,
      lengthVar: 55,
      bladeCurvature: 52,
      bladeSBend: 26,
      uprightness: 38,
      windStrength: 78,
      windDir: 35,
      organicFlow: 28,
      flowScale: 1.2,
      dirChaos: 32,
      tipSpecular: 22,
    },
  },
  {
    id: 'autumn',
    name: 'Dry Autumn',
    overrides: {
      density: 92,
      bareSoil: 14,
      bladeLength: 1.15,
      lengthVar: 68,
      bladeCurvature: 48,
      uprightness: 58,
      hueShift: -24,
      saturation: 82,
      brightness: 102,
      dryStrawMix: 36,
      emeraldMix: 4,
      soilBrightness: 34,
    },
  },
];
