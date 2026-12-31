import {
  SLIDER_SECTIONS,
  type GrassParams,
  type LayerDirtyScope,
  type ParamKey,
  type PbrMapChannel,
  type TextureResolution,
  type TextureStyle,
  type TileGridSize,
} from './schema';
import { computeChunkHaloPx } from './chunkHalo';
import { nextFrame, scheduleFrame } from '../utils/frameScheduler';
import {
  DEFAULT_EXPORT_FORMAT_OPTIONS,
  encodeStreamingRgbaToFormat,
  resolveExportFormatForTarget,
  transformRgbaBufferInPlace,
  type ExportFormatOptions,
} from '../utils/exportFormats';

export type ExportMapKey = PbrMapChannel | 'packed';
type InternalRenderChannel = PbrMapChannel | 'height16' | 'orm';

/**
 * Detect memory-constrained / Apple mobile-class GPUs (iPadOS 13+ reports Macintosh UA with touch points).
 */
export function isConstrainedGpuDevice(): boolean {
  if (typeof navigator === 'undefined') return false;
  const ua = navigator.userAgent || '';
  return (
    /iPad|iPhone|iPod|Android|Mobile/i.test(ua) ||
    (/Macintosh/i.test(ua) && (navigator.maxTouchPoints ?? 0) > 1)
  );
}

export interface ViewportCameraState {
  zoom: number;
  panX: number;
  panY: number;
  fitSide: number;
  vpWidth: number;
  vpHeight: number;
  dpr: number;
}

export interface RenderProgress {
  label: string;
  pct: number;
  renderedBlades: number;
  totalBlades: number;
}

export interface RenderHandle {
  cancel: () => void;
}

export interface AnimationRenderState {
  /** When false, zero animation displacement is applied (exact static neutral pose). */
  active: boolean;
  /** Normalized loop phase in [0, 1); 0 and 1 produce bit-identical seamless frames. */
  phase: number;
}

export interface RenderViewOptions {
  tileGrid: TileGridSize;
  showSeams: boolean;
  mapChannel?: PbrMapChannel;
  /** Internal export-only override ('height16' for 16-bit height, 'orm' for packed ORM/MaskMap) */
  internalChannelOverride?: InternalRenderChannel;
  /** Optional secondary PBR channel rendered on the right half of the split-screen wipe */
  splitChannel?: PbrMapChannel | null;
  /** Normalized horizontal split wipe position in [0..1] */
  splitPos?: number;
  /** Optional animation loop state applied across grass, plants, clouds & rain ripples */
  anim?: AnimationRenderState;
}

export interface PbrSnapshotSet {
  albedo: HTMLCanvasElement;
  normal: HTMLCanvasElement;
  height: HTMLCanvasElement;
  roughness: HTMLCanvasElement;
  ao: HTMLCanvasElement;
}

export interface IncrementalRenderOptions {
  scope: LayerDirtyScope | 'all';
  style: TextureStyle;
  params: GrassParams;
  resolution: TextureResolution;
  /** Optional internal render resolution override (e.g. 1280 while scrubbing 4K/8K grass) */
  workResolution?: number;
  seed: number;
  tile: boolean;
  view: RenderViewOptions;
  /** When true, renders into off-screen FBOs only without compositing partial chunks to the visible canvas. */
  suppressCanvasComposite?: boolean;
  /**
   * Slider-drag preview: keeps the previous complete image on screen until this one is finished,
   * and lets the caller wait for it (see `hasInteractiveJob`) instead of restarting every tick.
   */
  interactive?: boolean;
  onProgress?: (progress: RenderProgress) => void;
  onComplete?: (elapsedMs: number, totalBlades: number) => void;
  onCancel?: () => void;
}

export interface BakeAnimationOptions {
  style: TextureStyle;
  params: GrassParams;
  resolution: TextureResolution;
  frameCount: number;
  seed: number;
  tile: boolean;
  tickScope: LayerDirtyScope;
  view: Omit<RenderViewOptions, 'anim'>;
  onProgress?: (info: { frame: number; totalFrames: number; pct: number }) => void;
  isCancelled?: () => boolean;
}

export interface BakePbrAnimationOptions {
  style: TextureStyle;
  params: GrassParams;
  resolution: TextureResolution;
  frameCount: number;
  seed: number;
  tile: boolean;
  tickScope: LayerDirtyScope;
  restoreView: RenderViewOptions;
  onProgress?: (info: { frame: number; totalFrames: number; pct: number }) => void;
  isCancelled?: () => boolean;
}

function styleToInt(style: TextureStyle): number {
  if (style === 'painterly') return 1;
  if (style === 'stylized') return 2;
  return 0;
}

function mapChannelToInt(ch?: InternalRenderChannel): number {
  if (ch === 'normal') return 1;
  if (ch === 'height') return 2;
  if (ch === 'roughness') return 3;
  if (ch === 'ao') return 4;
  if (ch === 'height16') return 5;
  if (ch === 'orm') return 6;
  return 0;
}

// =========================================================================
// SHARED GLSL ES 3.00 NOISE & HASH LIBRARY (Deterministic & Seamlessly Periodic)
// =========================================================================
const GLSL_NOISE_LIB = /* glsl */ `
uint pcgHash(uint v) {
  uint state = v * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

float hashToFloat(uint h) {
  return float(h & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

float randFrom(uint a, uint b, uint seed) {
  uint h = pcgHash(a ^ pcgHash(b + seed * 1664525u + 1013904223u));
  return hashToFloat(h);
}

vec2 grad2DCell(int cx, int cy, uint seed) {
  uint h = pcgHash(uint(cx) * 374761393u + uint(cy) * 668265263u + seed * 2246822519u);
  uint idx = h & 7u;
  if (idx == 0u) return vec2( 1.0,  1.0);
  if (idx == 1u) return vec2(-1.0,  1.0);
  if (idx == 2u) return vec2( 1.0, -1.0);
  if (idx == 3u) return vec2(-1.0, -1.0);
  if (idx == 4u) return vec2( 1.0,  0.0);
  if (idx == 5u) return vec2(-1.0,  0.0);
  if (idx == 6u) return vec2( 0.0,  1.0);
  return vec2( 0.0, -1.0);
}

float fade5(float t) {
  return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

float periodicGradNoise(vec2 p, int period, uint seed) {
  vec2 fl = floor(p);
  ivec2 i = ivec2(fl);
  vec2 f = p - fl;
  vec2 u = vec2(fade5(f.x), fade5(f.y));

  int ix0 = i.x;
  int iy0 = i.y;
  int ix1 = ix0 + 1;
  int iy1 = iy0 + 1;
  if (period > 0) {
    float fp = float(period);
    ix0 = int(fl.x - fp * floor(fl.x / fp));
    iy0 = int(fl.y - fp * floor(fl.y / fp));
    if (ix0 >= period) ix0 -= period;
    else if (ix0 < 0) ix0 += period;
    if (iy0 >= period) iy0 -= period;
    else if (iy0 < 0) iy0 += period;
    ix1 = ix0 + 1;
    if (ix1 >= period) ix1 = 0;
    iy1 = iy0 + 1;
    if (iy1 >= period) iy1 = 0;
  }

  float n00 = dot(grad2DCell(ix0, iy0, seed), f - vec2(0.0, 0.0));
  float n10 = dot(grad2DCell(ix1, iy0, seed), f - vec2(1.0, 0.0));
  float n01 = dot(grad2DCell(ix0, iy1, seed), f - vec2(0.0, 1.0));
  float n11 = dot(grad2DCell(ix1, iy1, seed), f - vec2(1.0, 1.0));

  return mix(mix(n00, n10, u.x), mix(n01, n11, u.x), u.y);
}

float fbm2(vec2 uv, float baseFreq, int octaves, bool periodic, uint seed) {
  float val = 0.0;
  float amp = 0.5;
  int freq = max(1, int(round(baseFreq)));
  float norm = 0.0;
  for (int o = 0; o < 4; o++) {
    if (o >= octaves) break;
    val += amp * periodicGradNoise(uv * float(freq), periodic ? freq : 0, seed + uint(o) * 97u);
    norm += amp;
    amp *= 0.5;
    freq *= 2;
  }
  return clamp((val / max(0.0001, norm)) * 0.5 + 0.5, 0.0, 1.0);
}
`;

// Shared grass blade palette & toroidal wrap helper for 100% cross-style continuity
const GLSL_GRASS_SHARED = /* glsl */ `
vec3 sampleBasePalette(float t) {
  t = clamp(t, 0.0, 1.0);
  if (t < 0.16) return mix(vec3(10.0, 19.0, 5.0), vec3(22.0, 37.0, 10.0), t / 0.16);
  if (t < 0.32) return mix(vec3(22.0, 37.0, 10.0), vec3(35.0, 57.0, 15.0), (t - 0.16) / 0.16);
  if (t < 0.48) return mix(vec3(35.0, 57.0, 15.0), vec3(51.0, 80.0, 21.0), (t - 0.32) / 0.16);
  if (t < 0.64) return mix(vec3(51.0, 80.0, 21.0), vec3(68.0, 102.0, 28.0), (t - 0.48) / 0.16);
  if (t < 0.78) return mix(vec3(68.0, 102.0, 28.0), vec3(87.0, 124.0, 37.0), (t - 0.64) / 0.14);
  if (t < 0.90) return mix(vec3(87.0, 124.0, 37.0), vec3(112.0, 147.0, 49.0), (t - 0.78) / 0.12);
  return mix(vec3(112.0, 147.0, 49.0), vec3(142.0, 174.0, 70.0), (t - 0.90) / 0.10);
}

vec3 evalNeutralBladeColor(float t, float warmth, int variant, float shadeMul, bool isTipSpec, float colorVar, float tipSpecular) {
  vec3 c = sampleBasePalette(t);
  c.r += warmth * 15.0 * colorVar;
  c.g += warmth *  8.0 * colorVar;
  c.b -= warmth *  5.0 * colorVar;

  if (variant == 1) {
    c += vec3(-14.0, 6.0, 11.0);
  } else if (variant == 2) {
    vec3 dry = vec3(122.0 + t * 44.0, 116.0 + t * 36.0, 54.0 + t * 20.0);
    c = mix(c, dry, 0.75);
  }

  c *= shadeMul;

  if (isTipSpec && tipSpecular > 0.0) {
    float sp = tipSpecular * 38.0;
    c += vec3(sp * 0.92, sp * 1.0, sp * 0.65);
  }

  return clamp(c / 255.0, vec3(0.015), vec3(1.0));
}

vec2 getWrapOffset(uint idx) {
  if (idx == 0u) return vec2( 0.0,  0.0);
  if (idx == 1u) return vec2( 1.0,  0.0);
  if (idx == 2u) return vec2(-1.0,  0.0);
  if (idx == 3u) return vec2( 0.0,  1.0);
  if (idx == 4u) return vec2( 0.0, -1.0);
  if (idx == 5u) return vec2( 1.0,  1.0);
  if (idx == 6u) return vec2(-1.0,  1.0);
  if (idx == 7u) return vec2( 1.0, -1.0);
  return vec2(-1.0, -1.0);
}

// Seamlessly looping AND tile-seamless periodic traveling wind wave field
// Returns vec4(gustWave [-1..1], swirlOsc [-1..1], tuftSway [-1..1], bladeVib [-1..1])
vec4 evalPeriodicWindField(
  vec2 pos,
  float windRad,
  float waveScale,
  float animPhase,
  bool tile,
  float tuftPhase,
  float bladePhase
) {
  const float TAU = 6.28318530718;
  vec2 wDir = vec2(cos(windRad), sin(windRad));
  vec2 wPerp = vec2(-wDir.y, wDir.x);
  float ws = max(1.0, floor(waveScale + 0.5));
  vec2 rawK1 = wDir * ws;
  vec2 k1 = tile ? vec2(floor(rawK1.x + 0.5), floor(rawK1.y + 0.5)) : rawK1;
  if (tile && dot(k1, k1) < 0.5) {
    k1 = abs(wDir.x) >= abs(wDir.y)
      ? vec2(wDir.x >= 0.0 ? 1.0 : -1.0, 0.0)
      : vec2(0.0, wDir.y >= 0.0 ? 1.0 : -1.0);
  }
  vec2 rawK2 = wDir * (ws + 1.0) + wPerp;
  vec2 k2 = tile ? vec2(floor(rawK2.x + 0.5), floor(rawK2.y + 0.5)) : rawK2;

  float t1 = animPhase * TAU;
  float t2 = t1 * 2.0;

  float g1 = sin(dot(pos, k1) * TAU - t1);
  float g2 = sin(dot(pos, k2) * TAU - t2 + 1.17);
  float gustWave = g1 * 0.68 + g2 * 0.32;

  float swirlOsc = sin(t1 - dot(pos, k1) * TAU + 0.72) * 0.55 + cos(t1 + tuftPhase) * 0.45;
  float tuftSway = sin(t1 + tuftPhase);
  float bladeVib = sin(t2 + bladePhase) * 0.55 + sin(t1 + bladePhase * 1.7 + 0.8) * 0.45;
  return vec4(gustWave, swirlOsc, tuftSway, bladeVib);
}

// Physical wetness, puddle-submergence, and frost/snow wind mobility damping:
// - Completely dry & unfrozen => 1.0 (full wind & animation movement)
// - Damp to soaked / hoarfrost rime => smoothly heavier, stiffer & reduced sway
// - Partially submerged or snow-drifted => progressively damped as water or snow packs blades
// - Submerged in puddles OR deeply frozen/snow-buried => exact 0.0 (zero static wind lean or animated motion)
float evalWeatherWindMobility(
  vec4 wNoise,
  float terrR,
  float wetness,
  float rainPuddles,
  float frostSnow,
  float reliefAmt,
  float canopyTopH
) {
  if (wetness <= 0.002 && rainPuddles <= 0.002 && frostSnow <= 0.002) {
    return 1.0;
  }

  float localWet = wetness;
  float submergeMobility = 1.0;
  float basinDepth = -1.0;

  if (rainPuddles > 0.002) {
    float basinA = wNoise.r;
    float basinB = wNoise.g;
    float terrBlend = clamp(0.35 + reliefAmt * 0.55, 0.35, 0.86);
    float basinH = mix(basinA, terrR, terrBlend) * 0.84 + basinB * 0.16;

    float waterLevel = mix(0.18, 0.82, pow(rainPuddles, 0.82));
    basinDepth = waterLevel - basinH;

    // Capillary shoreline moisture smoothly wets grass approaching puddle edges
    float shoreCapillary = smoothstep(-0.11, 0.02, basinDepth);
    localWet = clamp(max(localWet, shoreCapillary * (0.68 + rainPuddles * 0.32)), 0.0, 1.0);

    if (basinDepth > 0.0) {
      float depthSlope = mix(1.45, 2.35, smoothstep(0.35, 1.0, rainPuddles));
      float waterColumnH = basinDepth * depthSlope;
      float submergeWeight = smoothstep(0.0, 0.14, basinDepth);
      float solidTopH = max(0.06, 0.025 + canopyTopH * mix(1.0, 0.86, submergeWeight));
      float subFrac = clamp(waterColumnH / solidTopH, 0.0, 1.5);
      // Smoothly transition from emergent dry/wet movement down to exact 0.0 when submerged
      submergeMobility = 1.0 - smoothstep(0.05, 0.90, subFrac);
    }
  }

  // Smooth dry -> damp -> soaked mobility curve (wet blades are heavier and move less in wind)
  float wetMobility = mix(1.0, 0.30, pow(clamp(localWet, 0.0, 1.0), 0.85));

  // Frost stiffening & snow-pack immobilization (exact spatial match with compositor snowdrift field)
  float frostMobility = 1.0;
  if (frostSnow > 0.002) {
    float drift = wNoise.b;
    float fineDrift = wNoise.a;
    float canopyCue = clamp(canopyTopH * 0.95, 0.0, 0.72);
    float snowField = drift * 0.48 + terrR * 0.24 + fineDrift * 0.16 + canopyCue * 0.26;
    float blanketThresh = mix(1.06, -0.08, smoothstep(0.24, 1.0, frostSnow));
    float localSnow = smoothstep(blanketThresh - 0.14, blanketThresh + 0.14, snowField) * smoothstep(0.18, 0.85, frostSnow);

    // Stage 1: Hoarfrost rime makes blades progressively brittle, heavy & stiffer
    float rimeStiff = mix(1.0, 0.32, pow(clamp(frostSnow, 0.0, 1.0), 0.78));
    // Stage 2: Packed snowdrifts & deep freeze lock foliage completely solid (exact 0.0 at heavy snow)
    float packLock = 1.0 - smoothstep(0.08, 0.78, localSnow + smoothstep(0.56, 0.94, frostSnow) * 0.68);
    // Wet / puddle-edge stalks freeze rigid faster as shoreline ice grips their bases
    float wetFreezeGrip = 1.0 - smoothstep(0.12, 0.56, frostSnow) * clamp(localWet * 0.55 + smoothstep(-0.05, 0.05, basinDepth) * 0.45, 0.0, 1.0);

    frostMobility = clamp(rimeStiff * packLock * wetFreezeGrip, 0.0, 1.0);
  }

  return clamp(wetMobility * submergeMobility * frostMobility, 0.0, 1.0);
}
`;

// =========================================================================
// FULLSCREEN TRIANGLE VERTEX SHADER (Zero VBO)
// =========================================================================
const FULLSCREEN_VS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
out vec2 vUv;
void main() {
  vec2 pos = vec2(float((gl_VertexID & 1) << 2) - 1.0, float((gl_VertexID & 2) << 1) - 1.0);
  vUv = pos * 0.5 + 0.5;
  gl_Position = vec4(pos, 0.0, 1.0);
}
`;

// =========================================================================
// PASS 1: TERRAIN HEIGHTMAP + BALANCED NORMALS + BARE SOIL MASK (512×512)
// Shared identically across all 3 texture styles (Raw, Painterly, Stylized) for strict spatial continuity!
// =========================================================================
const TERRAIN_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 outColor;

uniform uint uSeed;
uniform bool uTile;
uniform float uLargeRelief;
uniform float uLargeScale;
uniform float uSmallRelief;
uniform float uSmallScale;
uniform float uMicro;

${GLSL_NOISE_LIB}

float smoothPeriodicNoise(vec2 uv, float freq, int octaves, float persistence, bool periodic, uint seed) {
  float f0 = max(1.0, floor(freq));
  float f1 = f0 + 1.0;
  float t = clamp(freq - f0, 0.0, 1.0);
  float blend = t * t * (3.0 - 2.0 * t);

  float v0 = 0.0;
  float v1 = 0.0;
  float amp = 1.0;
  float norm = 0.0;
  int i0 = int(f0);
  int i1 = int(f1);

  for (int o = 0; o < 3; o++) {
    if (o >= octaves) break;
    v0 += amp * periodicGradNoise(uv * float(i0), periodic ? i0 : 0, seed + uint(o) * 97u);
    if (blend > 0.001) {
      v1 += amp * periodicGradNoise(uv * float(i1), periodic ? i1 : 0, seed + uint(o) * 97u);
    }
    norm += amp;
    amp *= persistence;
    i0 *= 2;
    i1 *= 2;
  }

  float mixed = mix(v0, v1, blend) / max(0.0001, norm);
  return clamp(mixed * 1.35, -1.0, 1.0);
}

vec3 evalTerrainLayers(vec2 uv, float largeFreq, float smallFreq) {
  float largeH = 0.0;
  if (uLargeRelief > 0.001) {
    largeH = smoothPeriodicNoise(uv, largeFreq, 2, 0.25, uTile, uSeed + 503u);
  }

  float smallH = 0.0;
  if (uSmallRelief > 0.001) {
    smallH = smoothPeriodicNoise(uv + vec2(0.31, 0.67), smallFreq, 2, 0.38, uTile, uSeed + 911u);
  }

  float microH = 0.0;
  if (uMicro > 0.001) {
    microH = smoothPeriodicNoise(uv + vec2(0.13, 0.53), 22.0, 2, 0.42, uTile, uSeed + 1423u);
  }

  return vec3(largeH, smallH, microH);
}

void main() {
  float largeFreq = clamp(3.0 / max(0.4, uLargeScale), 1.0, 5.0);
  float smallFreq = clamp(9.0 / max(0.4, uSmallScale), 3.0, 15.0);

  vec3 c = evalTerrainLayers(vUv, largeFreq, smallFreq);

  float h = clamp(
    0.5
      + c.x * uLargeRelief * 0.44
      + c.y * uSmallRelief * 0.27
      + c.z * uMicro * 0.13,
    0.0,
    1.0
  );

  float eps = 1.0 / 512.0;
  vec2 uvL = uTile ? fract(vUv - vec2(eps, 0.0)) : clamp(vUv - vec2(eps, 0.0), 0.0, 1.0);
  vec2 uvR = uTile ? fract(vUv + vec2(eps, 0.0)) : clamp(vUv + vec2(eps, 0.0), 0.0, 1.0);
  vec2 uvD = uTile ? fract(vUv - vec2(0.0, eps)) : clamp(vUv - vec2(0.0, eps), 0.0, 1.0);
  vec2 uvU = uTile ? fract(vUv + vec2(0.0, eps)) : clamp(vUv + vec2(0.0, eps), 0.0, 1.0);

  vec3 lL = evalTerrainLayers(uvL, largeFreq, smallFreq);
  vec3 lR = evalTerrainLayers(uvR, largeFreq, smallFreq);
  vec3 lD = evalTerrainLayers(uvD, largeFreq, smallFreq);
  vec3 lU = evalTerrainLayers(uvU, largeFreq, smallFreq);

  vec3 dx = (lR - lL) * 256.0;
  vec3 dy = (lU - lD) * 256.0;

  float wLarge = (uLargeRelief * 0.34) / (0.65 + largeFreq * 0.35);
  float wSmall = (uSmallRelief * 0.30) / (0.55 + smallFreq * 0.38);
  float wMicro = (uMicro * 0.20) / (0.55 + 22.0 * 0.38);

  float dhdx = dx.x * wLarge + dx.y * wSmall + dx.z * wMicro;
  float dhdy = dy.x * wLarge + dy.y * wSmall + dy.z * wMicro;

  float slopeLen = length(vec2(dhdx, dhdy));
  if (slopeLen > 0.0001) {
    float softLen = (1.6 * slopeLen) / (1.6 + slopeLen);
    float scaleBack = softLen / slopeLen;
    dhdx *= scaleBack;
    dhdy *= scaleBack;
  }

  float invLen = inversesqrt(dhdx * dhdx + dhdy * dhdy + 1.0);
  float nx = -dhdx * invLen;
  float ny = -dhdy * invLen;

  float bareNoise = fbm2(vUv, 5.0, 3, uTile, uSeed + 709u);

  outColor = vec4(h, nx * 0.5 + 0.5, ny * 0.5 + 0.5, bareNoise);
}
`;

// =========================================================================
// PASS 1B: CACHED WEATHER NOISE LUT (512×512, <0.2ms, baked once per seed/tile)
// Pre-bakes puddle basins (R,G) & snowdrifts/ice marbling (B,A) so instanced
// grass/plant vertex shaders & PBR compositor never run fbm2 loops per vertex/pixel!
// =========================================================================
const WEATHER_NOISE_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 outColor;

uniform uint uSeed;
uniform bool uTile;

${GLSL_NOISE_LIB}

void main() {
  float basinA = fbm2(vUv + vec2(0.19, 0.73), 4.0, 3, uTile, uSeed + 3109u);
  float basinB = fbm2(vUv + vec2(0.61, 0.29), 10.0, 2, uTile, uSeed + 3313u);
  float drift = fbm2(vUv + vec2(0.43, 0.11), 5.0, 3, uTile, uSeed + 4127u);
  float fineDrift = fbm2(vUv + vec2(0.11, 0.67), 16.0, 2, uTile, uSeed + 4339u);
  outColor = vec4(basinA, basinB, drift, fineDrift);
}
`;

// =========================================================================
// PASS 1C: CACHED ORGANIC FLOW LUT (512×512, <0.15ms, baked once per seed/tile/freq)
// Encodes (cos(flowAngle), sin(flowAngle)) so instanced grass vertex shaders replace
// expensive per-vertex periodic fbm2 loops with a single hardware bilinear fetch!
// =========================================================================
const FLOW_NOISE_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 outColor;

uniform uint uSeed;
uniform bool uTile;
uniform float uFlowFreq;

${GLSL_NOISE_LIB}

void main() {
  const float PI2 = 6.28318530718;
  float fAng = fbm2(vUv, uFlowFreq, 2, uTile, uSeed + 503u) * PI2 * 2.0;
  outColor = vec4(cos(fAng) * 0.5 + 0.5, sin(fAng) * 0.5 + 0.5, 0.0, 1.0);
}
`;

// =========================================================================
// PASS 2: GROUND / SOIL / PEBBLES / THATCH / HILL-SHADING (Raw / Painterly / Stylized)
// =========================================================================
const GROUND_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 outColor;

uniform sampler2D uTerrain;
uniform vec4 uUvRect;
uniform int uStyle; // 0 = Raw, 1 = Painterly, 2 = Stylized
uniform uint uSeed;
uniform bool uTile;
uniform float uTexRes;
uniform float uSoilBri;
uniform float uSoilWarmth;
uniform float uSoilGrit;
uniform float uSoilMoisture;
uniform float uBareAmt;
uniform float uReliefAmt;
uniform float uTerrainShadow;
uniform float uMaxThatch;
uniform vec3 uSunDir;

${GLSL_NOISE_LIB}

// Smooth anti-aliased jittered pebble layer (zero blocky square grids at any resolution up to 8K)
vec2 evalPebbleLayer(vec2 uv, float freq, float densityThresh, float aa, bool periodic, uint seed, vec2 sunXY) {
  vec2 scaled = uv * freq;
  vec2 cell = floor(scaled);
  vec2 local = scaled - cell;
  vec2 wrapCell = cell;
  if (periodic) {
    wrapCell = mod(wrapCell, freq);
    if (wrapCell.x < 0.0) wrapCell.x += freq;
    if (wrapCell.y < 0.0) wrapCell.y += freq;
  } else {
    wrapCell = abs(wrapCell) + vec2(4096.0);
  }
  uint cx = uint(wrapCell.x);
  uint cy = uint(wrapCell.y);
  uint h0 = pcgHash(cx * 374761393u + cy * 668265263u + seed * 2246822519u);
  float pick = hashToFloat(h0);
  if (pick < densityThresh) return vec2(0.0);

  uint h1 = pcgHash(h0 + 19u);
  uint h2 = pcgHash(h0 + 47u);
  uint h3 = pcgHash(h0 + 83u);
  uint h4 = pcgHash(h0 + 131u);

  vec2 center = vec2(0.28 + hashToFloat(h1) * 0.44, 0.28 + hashToFloat(h2) * 0.44);
  float ang = hashToFloat(h3) * 6.2831853;
  float ca = cos(ang);
  float sa = sin(ang);
  vec2 d = local - center;
  vec2 rot = vec2(d.x * ca + d.y * sa, -d.x * sa + d.y * ca);
  float aspect = 1.0 + hashToFloat(h4) * 0.55;
  float rad = 0.16 + ((pick - densityThresh) / max(0.001, 1.0 - densityThresh)) * 0.17;
  float dist = length(vec2(rot.x, rot.y * aspect));

  float mask = 1.0 - smoothstep(rad - aa, rad + aa, dist);
  float rim = clamp(dot(normalize(d + vec2(0.0005)), sunXY), -1.0, 1.0);
  return vec2(mask, rim);
}

// Smooth anti-aliased fallen thatch stem segment SDF (razor-crisp up to 8K)
float evalThatchLayer(vec2 uv, float freq, float densityThresh, float aa, bool periodic, uint seed) {
  vec2 scaled = uv * freq;
  vec2 cell = floor(scaled);
  vec2 local = scaled - cell;
  vec2 wrapCell = cell;
  if (periodic) {
    wrapCell = mod(wrapCell, freq);
    if (wrapCell.x < 0.0) wrapCell.x += freq;
    if (wrapCell.y < 0.0) wrapCell.y += freq;
  } else {
    wrapCell = abs(wrapCell) + vec2(4096.0);
  }
  uint h0 = pcgHash(uint(wrapCell.x) * 668265263u + uint(wrapCell.y) * 374761393u + seed * 1597334677u);
  if (hashToFloat(h0) < densityThresh) return 0.0;

  uint h1 = pcgHash(h0 + 23u);
  uint h2 = pcgHash(h0 + 59u);
  uint h3 = pcgHash(h0 + 101u);
  uint h4 = pcgHash(h0 + 157u);

  vec2 c = vec2(0.22 + hashToFloat(h1) * 0.56, 0.22 + hashToFloat(h2) * 0.56);
  float ang = hashToFloat(h3) * 6.2831853;
  vec2 dir = vec2(cos(ang), sin(ang));
  float halfLen = 0.20 + hashToFloat(h4) * 0.24;
  vec2 rel = local - c;
  float proj = clamp(dot(rel, dir), -halfLen, halfLen);
  float perpDist = length(rel - dir * proj);
  float taper = 1.0 - 0.42 * abs(proj / max(0.001, halfLen));
  float halfW = 0.036 * taper;
  return 1.0 - smoothstep(max(0.001, halfW - aa), halfW + aa, perpDist);
}

void main() {
  vec2 uv = uUvRect.xy + vUv * uUvRect.zw;
  // Safe wrapped/clamped UV for padded 8K sub-chunks (prevents negative uint cast UB in gutter)
  vec2 uvSafe = uTile ? fract(uv) : clamp(uv, 0.0, 1.0);
  float res = max(256.0, uTexRes);
  float hiDetail = smoothstep(512.0, 2048.0, res);
  float ultraDetail = smoothstep(1536.0, 6144.0, res);

  // Continuous multi-octave organic soil loam (follows full texture resolution up to 8K)
  float baseLoam = fbm2(uvSafe + vec2(0.11, 0.27), 32.0, 3, uTile, uSeed + 101u);
  float medCrumb = fbm2(uvSafe + vec2(0.43, 0.19), 128.0, 3, uTile, uSeed + 233u);
  float fineLoam = fbm2(uvSafe + vec2(0.29, 0.71), 384.0, 2, uTile, uSeed + 359u);
  float microSilt = hiDetail > 0.001
    ? fbm2(uvSafe + vec2(0.67, 0.37), 1024.0, 2, uTile, uSeed + 487u)
    : 0.5;
  float ultraSilt = ultraDetail > 0.001
    ? (periodicGradNoise(uv * 2880.0, uTile ? 2880 : 0, uSeed + 613u) * 0.5 + 0.5)
    : 0.5;

  // Native-resolution single-texel mineral micro-speckle (scales with exact texture resolution!)
  float microGrid = min(res, 8192.0);
  vec2 mCoord = floor(uvSafe * microGrid);
  if (uTile) mCoord = mod(mCoord, microGrid);
  float nativeSpeck = randFrom(uint(mCoord.x), uint(mCoord.y), uSeed + 739u);

  float grain = baseLoam * 0.36 + medCrumb * 0.30 + fineLoam * 0.20;
  grain = mix(grain, grain * 0.78 + microSilt * 0.22, hiDetail * 0.85);
  grain = mix(grain, grain * 0.84 + ultraSilt * 0.16, ultraDetail * 0.85);
  grain = mix(grain, nativeSpeck, (0.08 + 0.09 * hiDetail) * (0.35 + 0.65 * uSoilGrit));

  float pebbleField = medCrumb * 0.55 + fineLoam * 0.45;

  // Painterly & Stylized keep organic wash patches while gaining subtle high-res canvas/brush tooth
  if (uStyle == 1 || uStyle == 2) {
    float washFreq = uStyle == 2 ? 8.0 : 10.0;
    float wash = fbm2(uvSafe + vec2(0.11, 0.27), washFreq, 3, uTile, uSeed + 149u);
    float tooth = mix(medCrumb, microSilt, hiDetail * 0.6);
    grain = mix(wash, tooth, uStyle == 2 ? 0.18 : 0.30);
    pebbleField = mix(
      fbm2(uvSafe + vec2(0.41, 0.19), 16.0, 2, uTile, uSeed + 263u),
      tooth,
      0.24
    );
  }

  float g2 = grain * grain;
  float gritPulse = 1.0;
  if (uSoilGrit > 0.01) {
    if (uStyle == 1 || uStyle == 2) {
      gritPulse = 0.84 + grain * 0.34;
    } else {
      float coarseContrast = (medCrumb - 0.5) * 0.42 + (fineLoam - 0.5) * 0.34;
      float fineContrast = (microSilt - 0.5) * 0.28 * hiDetail + (ultraSilt - 0.5) * 0.22 * ultraDetail;
      gritPulse = clamp(1.0 + coarseContrast + fineContrast, 0.54, 1.52);
      if (nativeSpeck > 0.968 && pebbleField > 0.62) gritPulse = max(gritPulse, 1.38);
      else if (nativeSpeck < 0.045 && fineLoam < 0.38) gritPulse = min(gritPulse, 0.66);
    }
  }

  float soilBri = 0.35 + uSoilBri * 1.65;
  vec3 col = vec3(
    (15.0 + g2 * 16.0 * (0.4 + uSoilGrit)) * soilBri,
    (20.0 + g2 * 16.0 * (0.4 + uSoilGrit)) * soilBri,
    ( 9.0 + g2 *  9.0 * (0.4 + uSoilGrit)) * soilBri
  );

  // Clay warmth shift
  col.r += uSoilWarmth * 20.0 * soilBri;
  col.g += uSoilWarmth *  5.0 * soilBri;
  col.b -= uSoilWarmth *  8.0 * soilBri;

  vec4 tData = texture(uTerrain, uvSafe);
  float h = tData.r;
  float nx = tData.g * 2.0 - 1.0;
  float ny = tData.b * 2.0 - 1.0;
  // Enrich 512/1024px terrain bare-soil mask with high-res soil crumble edges
  float bareNoise = tData.a
    + (medCrumb - 0.5) * 0.055
    + (fineLoam - 0.5) * 0.035 * (0.5 + 0.5 * hiDetail)
    + (microSilt - 0.5) * 0.022 * hiDetail;

  // Bare exposed soil patches
  if (uBareAmt > 0.001) {
    float thresh = 1.0 - uBareAmt * 0.92;
    if (bareNoise > thresh) {
      float m = clamp((bareNoise - thresh) / 0.14, 0.0, 1.0);
      vec3 dirt = vec3(
        (54.0 + uSoilWarmth * 26.0 + grain * 28.0 * (0.4 + uSoilGrit)) * soilBri,
        (39.0 + uSoilWarmth *  9.0 + grain * 20.0 * (0.4 + uSoilGrit)) * soilBri,
        (24.0 - uSoilWarmth *  9.0 + grain * 14.0 * (0.4 + uSoilGrit)) * soilBri
      );
      col = mix(col, dirt, m);
    }
  }

  // Grit & pebbles modulation
  if (uSoilGrit > 0.01) {
    col *= 1.0 + (gritPulse - 1.0) * uSoilGrit;
  }

  // Raw botanical ground: multi-scale SDF pebble relief, damp moss/humus pockets, and crisp SDF thatch stems
  if (uStyle == 0) {
    float humus = fbm2(uv + vec2(0.17, 0.83), 24.0, 3, uTile, uSeed + 1777u);
    col *= 0.84 + humus * 0.34;
    if (uSoilMoisture > 0.05) {
      float mossMask = smoothstep(0.56, 0.82, fbm2(uv + vec2(0.62, 0.21), 16.0, 3, uTile, uSeed + 1889u))
        * (1.0 - smoothstep(0.2, 0.8, h)) * uSoilMoisture;
      col = mix(col, vec3(24.0, 44.0, 14.0) * soilBri, mossMask * 0.55);
    }

    if (uMaxThatch > 0.01) {
      float aaA = clamp(128.0 / res, 0.008, 0.12);
      float strawA = evalThatchLayer(uv, 128.0, 0.72, aaA, uTile, uSeed + 2111u);
      float strawB = evalThatchLayer(uv + vec2(0.37, 0.61), 210.0, 0.76, clamp(210.0 / res, 0.008, 0.14), uTile, uSeed + 2237u);
      float strawC = hiDetail > 0.01
        ? evalThatchLayer(uv + vec2(0.71, 0.23), 420.0, 0.80, clamp(420.0 / res, 0.01, 0.16), uTile, uSeed + 2341u) * hiDetail
        : 0.0;
      float strawMask = clamp(max(max(strawA, strawB * 0.9), strawC * 0.78), 0.0, 1.0) * uMaxThatch;
      if (strawMask > 0.005) {
        vec3 thatchCol = vec3(92.0 + grain * 26.0, 76.0 + grain * 20.0, 38.0 + grain * 10.0) * soilBri;
        col = mix(col, thatchCol, strawMask * 0.72);
      }
    }

    if (uSoilGrit > 0.05) {
      vec2 sunXY = uSunDir.xy;
      // Coarse pebbles (crisp smooth SDF at all resolutions)
      vec2 pCoarse = evalPebbleLayer(uv, 220.0, 0.84, clamp(220.0 / res, 0.006, 0.14), uTile, uSeed + 2459u, sunXY);
      if (pCoarse.x > 0.005) {
        float stoneShade = 1.0 + pCoarse.y * 0.44 * uSoilGrit;
        vec3 pebbleCol = vec3(74.0, 68.0, 56.0) * soilBri * stoneShade;
        col = mix(col, pebbleCol, pCoarse.x * uSoilGrit * 0.64);
      }
      // Fine gravel grains (resolves cleanly at 1K–8K)
      float gravelVis = smoothstep(384.0, 1400.0, res);
      if (gravelVis > 0.01) {
        vec2 pFine = evalPebbleLayer(uv + vec2(0.21, 0.53), 620.0, 0.82, clamp(620.0 / res, 0.01, 0.16), uTile, uSeed + 2591u, sunXY);
        if (pFine.x > 0.005) {
          float fineShade = 1.0 + pFine.y * 0.38 * uSoilGrit;
          vec3 fineCol = vec3(80.0, 72.0, 58.0) * soilBri * fineShade;
          col = mix(col, fineCol, pFine.x * gravelVis * uSoilGrit * 0.52);
        }
      }
      // Ultra-fine quartz / sand grains (resolves crisply at 4K–8K)
      if (ultraDetail > 0.01) {
        vec2 pSand = evalPebbleLayer(uv + vec2(0.63, 0.17), 1600.0, 0.80, clamp(1600.0 / res, 0.015, 0.2), uTile, uSeed + 2713u, sunXY);
        if (pSand.x > 0.005) {
          float sandShade = 1.0 + pSand.y * 0.34 * uSoilGrit;
          vec3 sandCol = vec3(86.0, 77.0, 63.0) * soilBri * sandShade;
          col = mix(col, sandCol, pSand.x * ultraDetail * uSoilGrit * 0.44);
        }
      }
    }
  }

  // Terrain hill-shading, micro-bump soil relief & crevice dampness
  float nz = sqrt(max(0.01, 1.0 - nx * nx - ny * ny));
  float ndotl = nx * uSunDir.x + ny * uSunDir.y + nz * uSunDir.z;
  float microRelief = uStyle == 0
    ? ((fineLoam - 0.5) * 0.14 + (microSilt - 0.5) * 0.12 * hiDetail + (ultraSilt - 0.5) * 0.08 * ultraDetail) * (0.4 + uSoilGrit * 0.9)
    : 0.0;
  float slopeShade = 1.0 + (ndotl - uSunDir.z) * (1.45 * uTerrainShadow + 0.35 * uReliefAmt) + microRelief;
  float creviceAO = 1.0 - (1.0 - h) * (0.48 * uTerrainShadow * uReliefAmt + 0.38 * uSoilMoisture);
  float terrainMul = clamp(slopeShade * creviceAO, 0.24, 1.65);

  col *= terrainMul;

  // Painterly & Stylized ground temperature shift (cool emerald/teal shadow crevices, warm sunlit earth)
  if (uStyle == 1 || uStyle == 2) {
    float coolShadow = clamp(1.0 - terrainMul, 0.0, 0.65);
    col.r -= coolShadow * (uStyle == 2 ? 7.0 : 6.0);
    col.g += coolShadow * (uStyle == 2 ? 4.0 : 0.0);
    col.b += coolShadow * (uStyle == 2 ? 13.0 : 10.0);
  }

  outColor = vec4(clamp(col / 255.0, vec3(2.0 / 255.0), vec3(1.0)), 1.0);
}
`;

// =========================================================================
// PASS 3A: UNIFIED RAW BOTANICAL 6-SEGMENT GRASS (69 Verts/Instance)
// • 6 smooth cubic-arch segments + organic ribbon twist & V-fold cross-section
// • 6-segment tapered penumbra shadow
// • Continuous root-to-tip botanical color gradient + sheath darkening + dry micro-tips
// • Longitudinal leaf veins, raised central midrib, backlit SSS & cuticle/dew sheen
// =========================================================================
const GRASS_RAW_VS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in uint aPackedInst;

uniform sampler2D uTerrain;
uniform sampler2D uWeatherNoise;
uniform sampler2D uFlowMap;
uniform vec4 uUvRect;
uniform uint uSeed;
uniform uint uInstanceOffset;
uniform uint uSliceIndex;
uniform bool uTile;
uniform bool uUsePackedInst;
uniform float uWrapMargin;

uniform float uSliceZ;
uniform float uTBase;
uniform float uTMid;
uniform float uTTip;
uniform float uLenMul;
uniform float uWMul;
uniform float uShadowAlpha;
uniform bool uIsUpperLayer;

uniform float uTuftCells;
uniform float uTuftProb;
uniform float uTuftRadMax;
uniform float uBareAmt;
uniform float uSplay;
uniform float uChaos;
uniform float uWindStr;
uniform float uWindRad;
uniform float uFlowStr;
uniform float uFlowFreq;
uniform float uUpright;
uniform float uLenBase;
uniform float uLenVar;
uniform float uWidthBase;
uniform float uTipTaper;
uniform float uCurvBase;
uniform float uSBendBase;

uniform float uColorVar;
uniform float uDryProb;
uniform float uEmProb;
uniform float uTipSpecular;
uniform vec3 uSunDir;
uniform vec2 uSunShadowDir;
uniform float uShadowScale;
uniform float uTerrainShadow;
uniform float uHeightCoupling;
uniform bool uUseTerrain;

uniform float uAnimPhase;
uniform float uAnimActive;
uniform float uAnimGust;
uniform float uAnimFlutter;
uniform float uAnimSwirl;
uniform float uAnimWaveScale;
uniform float uWetness;
uniform float uRainPuddles;
uniform float uFrostSnow;
uniform float uReliefAmt;

out vec3 vColBase;
out vec3 vColMid;
out vec3 vColTip;
out vec4 vShadowCol;
out float vAlong;
out float vAcross;
out float vIsShadow;
out float vSunDot;
out float vCrossLight;
out float vBladeRand;
out float vTipSpecFlag;

${GLSL_NOISE_LIB}
${GLSL_GRASS_SHARED}

vec2 evalMaxSpine(
  float t,
  vec2 root,
  vec2 dir,
  vec2 perp,
  float projLen,
  float bend,
  float wave,
  float droop
) {
  // Natural botanical arch: steeper near root, smooth gravity curve outward toward tip
  float forward = projLen * (t * (0.90 + 0.10 * t) + droop * t * t * t * 0.14);
  float lateral = bend * (t * t * (0.92 + 0.18 * t)) + wave * sin(t * 5.2) * (0.28 + 0.72 * t);
  return root + dir * forward + perp * lateral;
}

float evalMaxWidth(float t, float halfW, float tipTaper, float twistPhase, float twistRate) {
  // Real grass leaf profile: slight root sheath narrowing, fuller lower-mid blade, fine needle taper
  float sheath = mix(0.86, 1.05, smoothstep(0.0, 0.22, t));
  float taperT = clamp((t - 0.18) / 0.82, 0.0, 1.0);
  float taper = mix(1.0, (1.0 - tipTaper) * 0.34, taperT > 0.0 ? pow(taperT, 1.32) : 0.0);
  // Subtle 3D ribbon perspective twist along length
  float twist = 0.72 + 0.28 * abs(cos(twistPhase + t * twistRate));
  return halfW * sheath * taper * twist;
}

void main() {
  vColBase = vec3(0.0);
  vColMid = vec3(0.0);
  vColTip = vec3(0.0);
  vShadowCol = vec4(0.0);
  vAlong = 0.0;
  vAcross = 0.0;
  vIsShadow = 0.0;
  vSunDot = 0.5;
  vCrossLight = 0.0;
  vBladeRand = 0.0;
  vTipSpecFlag = 0.0;

  // 33 shadow verts (5 quads + 1 tip tri) + 36 blade verts (6 quads) = 69 verts/instance
  int vid = gl_VertexID;
  bool isShadow = vid < 33;

  if (isShadow && uShadowAlpha <= 0.005) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vIsShadow = 1.0;
    return;
  }

  uint bladeId;
  uint wrapIdx;
  if (uUsePackedInst) {
    bladeId = aPackedInst & 0x0FFFFFFFu;
    wrapIdx = aPackedInst >> 28u;
  } else {
    uint wrapCount = uTile ? 9u : 1u;
    uint rawInst = uint(gl_InstanceID);
    bladeId = (rawInst / wrapCount) + uInstanceOffset;
    wrapIdx = uTile ? (rawInst % 9u) : 0u;
  }
  vec2 wrapOffset = getWrapOffset(wrapIdx);

  uint baseHash = pcgHash(bladeId * 1664525u + uSliceIndex * 1013904223u + uSeed * 747796405u);

  uint h1 = pcgHash(baseHash + 1u);
  uint h2 = pcgHash(baseHash + 2u);
  uint h3 = pcgHash(baseHash + 3u);
  uint h4 = pcgHash(baseHash + 4u);
  uint h5 = pcgHash(baseHash + 5u);
  uint h6 = pcgHash(baseHash + 6u);
  uint h7 = pcgHash(baseHash + 7u);

  float rTuft = hashToFloat(h1);
  float rPosA = hashToFloat(h2);
  float rPosB = hashToFloat(h3);
  float rAngA = hashToFloat(h4);
  float rAngB = hashToFloat(h5);

  const float PI2 = 6.28318530718;
  vec2 pos;
  float azimuth;
  float localScale;
  float localTint;

  if (rTuft < uTuftProb) {
    float totalCells = uTuftCells * uTuftCells;
    uint ti = uint(floor(rPosA * totalCells));
    uint cellsU = uint(uTuftCells);
    uint gx = ti % cellsU;
    uint gy = ti / cellsU;
    uint th0 = pcgHash(gx * 374761393u + gy * 668265263u + (uSeed + 307u) * 2246822519u);
    uint th1 = pcgHash(th0 + 17u);
    uint th2 = pcgHash(th0 + 31u);
    uint th3 = pcgHash(th0 + 53u);

    vec2 tuftCenter = (vec2(float(gx), float(gy)) + vec2(0.08 + hashToFloat(th0) * 0.84, 0.08 + hashToFloat(th1) * 0.84)) / uTuftCells;
    float rAng = rAngA * PI2;
    float rDist = sqrt(rPosB) * uTuftRadMax;
    pos = tuftCenter + vec2(cos(rAng), sin(rAng)) * rDist;
    if (uTile) {
      pos = fract(pos);
      if (pos.x >= 1.0) pos.x = 0.0;
      if (pos.y >= 1.0) pos.y = 0.0;
    }

    azimuth = rAng * uSplay + rAngB * PI2 * (1.0 - uSplay) + (hashToFloat(h6) - 0.5) * 1.4 * uChaos;
    localScale = 0.86 + hashToFloat(th2) * 0.28;
    localTint = (hashToFloat(th3) - 0.5) * 0.55;
  } else {
    pos = vec2(rPosA, rPosB);
    azimuth = rAngA * PI2;
    localScale = 0.88 + rAngB * 0.24;
    localTint = (hashToFloat(h6) - 0.5) * 0.45;
  }

  vec2 root = pos + wrapOffset;

  if (root.x + uWrapMargin < uUvRect.x || root.x - uWrapMargin > uUvRect.x + uUvRect.z ||
      root.y + uWrapMargin < uUvRect.y || root.y - uWrapMargin > uUvRect.y + uUvRect.w) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  vec4 tData = texture(uTerrain, pos);
  if (uBareAmt > 0.001 && tData.a > 1.0 - uBareAmt * 0.86) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  if (uFlowStr > 0.001) {
    vec2 fcs = texture(uFlowMap, uTile ? fract(pos) : clamp(pos, 0.0, 1.0)).rg * 2.0 - 1.0;
    float cAz = cos(azimuth);
    float sAz = sin(azimuth);
    float fDiff = atan(fcs.y * cAz - fcs.x * sAz, fcs.x * cAz + fcs.y * sAz);
    azimuth += fDiff * uFlowStr;
  }

  float bladeTopH = mix(0.14, 0.54, clamp(uSliceZ * 0.78 + (localScale - 0.85) * 0.5, 0.0, 1.0));
  vec4 wNoise = (uRainPuddles > 0.002 || uFrostSnow > 0.002)
    ? texture(uWeatherNoise, uTile ? fract(pos) : clamp(pos, 0.0, 1.0))
    : vec4(0.5);
  float windMobility = evalWeatherWindMobility(
    wNoise,
    tData.r,
    uWetness,
    uRainPuddles,
    uFrostSnow,
    uReliefAmt,
    bladeTopH
  );

  vec4 windAnim = vec4(0.0);
  if (uAnimActive > 0.5 && windMobility > 0.001) {
    windAnim = evalPeriodicWindField(
      pos,
      uWindRad,
      uAnimWaveScale,
      uAnimPhase,
      uTile,
      localTint * 11.42,
      hashToFloat(h6) * PI2
    );
    azimuth += (windAnim.y * uAnimSwirl * 0.42 + (windAnim.z * 0.22 + windAnim.w * 0.28) * uAnimFlutter) * windMobility;
  }

  float effWindRad = uWindRad + windAnim.y * uAnimSwirl * 0.55 * uAnimActive * windMobility;
  float gustPull = (windAnim.x * 0.5 + 0.5) * uAnimGust * 0.62 * uAnimActive * windMobility;
  float effWindStr = clamp(uWindStr * windMobility + gustPull, 0.0, 1.0);
  if (effWindStr > 0.001) {
    float diff = atan(sin(effWindRad - azimuth), cos(effWindRad - azimuth));
    azimuth += diff * effWindStr * (1.0 - uChaos * 0.35);
  }

  float terrainShadeMul = 1.0;
  float terrainHeightScale = 1.0;
  float terrainTiltBoost = 0.0;
  float terrainShMul = 1.0;

  if (uUseTerrain && uHeightCoupling > 0.005) {
    float h = tData.r;
    float nx = tData.g * 2.0 - 1.0;
    float ny = tData.b * 2.0 - 1.0;
    float nz = sqrt(max(0.01, 1.0 - nx * nx - ny * ny));
    float ndotl = nx * uSunDir.x + ny * uSunDir.y + nz * uSunDir.z;

    float slopeLight = 1.0 + (ndotl - uSunDir.z) * 1.35 * uTerrainShadow * uHeightCoupling;
    float creviceShade = 1.0 + (h - 0.5) * (0.68 * uTerrainShadow * uHeightCoupling * (1.25 - uSliceZ * 0.55));
    terrainShadeMul = clamp(slopeLight * creviceShade, 0.32, 1.48);

    float slopeMag = length(vec2(nx, ny));
    if (slopeMag > 0.04) {
      float slopeAng = atan(ny, nx);
      float sDiff = atan(sin(slopeAng - azimuth), cos(slopeAng - azimuth));
      azimuth += sDiff * min(0.65, slopeMag * 1.15 * uHeightCoupling);
      terrainTiltBoost = slopeMag * 18.0 * uHeightCoupling;
    }

    terrainHeightScale = 1.0 + (h - 0.5) * 0.34 * uHeightCoupling;
    terrainShMul = clamp(1.0 - (ndotl - uSunDir.z) * 0.65 * uHeightCoupling, 0.65, 1.55);
  }

  uint h8  = pcgHash(baseHash + 8u);
  uint h9  = pcgHash(baseHash + 9u);
  uint h10 = pcgHash(baseHash + 10u);
  uint h11 = pcgHash(baseHash + 11u);
  uint h12 = pcgHash(baseHash + 12u);
  uint h13 = pcgHash(baseHash + 13u);
  uint h14 = pcgHash(baseHash + 14u);
  uint h15 = pcgHash(baseHash + 15u);
  uint h16 = pcgHash(baseHash + 16u);
  uint h17 = pcgHash(baseHash + 17u);

  float uHigh = smoothstep(0.55, 1.0, uUpright);
  float steepProb = mix(0.18 + uUpright * 0.45, 0.985, uHigh);
  bool isSteep = hashToFloat(h7) < steepProb;
  float steepMin = mix(7.0, 0.8, uHigh);
  float steepSpan = mix(18.0 + (1.0 - uUpright) * 20.0, 4.2, uHigh);
  float flatMin = mix(22.0, 3.0, uHigh);
  float flatSpan = mix(56.0 - uUpright * 26.0, 8.5, uHigh);
  float inclDeg = isSteep
    ? (steepMin + hashToFloat(h8) * steepSpan)
    : (flatMin + hashToFloat(h8) * flatSpan);
  float animLeanDeg = ((windAnim.x * 0.5 + 0.5) * uAnimGust * 20.0 + (windAnim.z * 0.45 + windAnim.w * 0.55) * uAnimFlutter * 9.0) * uAnimActive * windMobility;
  inclDeg = clamp(inclDeg + (uWindStr * windMobility) * (24.0 * (1.0 - uHigh * 0.45)) + animLeanDeg * (1.0 - uHigh * 0.35) + terrainTiltBoost * (1.0 - uHigh * 0.5), 0.8, 84.0);
  float inclRad = inclDeg * 0.01745329252;

  float len3D = uLenBase * (1.0 + (hashToFloat(h9) - 0.5) * 1.35 * uLenVar) * uLenMul * localScale * terrainHeightScale;
  float projLen = max(0.00045, len3D * sin(inclRad));
  float tipHeightZ = len3D * cos(inclRad);
  float halfW = uWidthBase * (0.64 + hashToFloat(h10) * 0.68) * uWMul;

  float curveAmt = (hashToFloat(h11) - 0.5) * 2.0 * uCurvBase * (isSteep ? 0.52 : 1.08) * (1.0 - uHigh * 0.55);
  float sBendAmt = (hashToFloat(h12) - 0.5) * 2.0 * uSBendBase * 1.15 * (1.0 - uHigh * 0.45);
  if (uAnimActive > 0.5 && windMobility > 0.001) {
    curveAmt += (windAnim.x * uAnimGust * 0.32 + windAnim.w * uAnimFlutter * 0.24) * windMobility;
    sBendAmt += (windAnim.w * uAnimFlutter * 0.26 + windAnim.y * uAnimSwirl * 0.16) * windMobility;
  }
  float droop = 0.25 + hashToFloat(h16) * 0.75;
  float twistPhase = hashToFloat(h17) * PI2 + windAnim.w * uAnimFlutter * 0.45 * uAnimActive * windMobility;
  float twistRate = 0.8 + hashToFloat(pcgHash(baseHash + 18u)) * 1.6;

  vec2 dir = vec2(cos(azimuth), sin(azimuth));
  vec2 perp = vec2(-dir.y, dir.x);
  float bend = projLen * curveAmt;
  float wave = projLen * sBendAmt;

  vec2 finalPos;
  const float INV6 = 1.0 / 6.0;

  if (isShadow) {
    // 6-segment cast shadow: segs 0..4 are quads (30 verts), seg 5 is tip triangle (3 verts)
    float shLen = tipHeightZ * uShadowScale * terrainShMul;
    float tCoord;
    float side;
    if (vid < 30) {
      int seg = vid / 6;
      int lv = vid - seg * 6;
      float t0 = float(seg) * INV6;
      float t1 = float(seg + 1) * INV6;
      if      (lv == 0) { tCoord = t0; side =  1.0; }
      else if (lv == 1) { tCoord = t1; side =  1.0; }
      else if (lv == 2) { tCoord = t1; side = -1.0; }
      else if (lv == 3) { tCoord = t0; side =  1.0; }
      else if (lv == 4) { tCoord = t1; side = -1.0; }
      else              { tCoord = t0; side = -1.0; }
    } else {
      int lv = vid - 30;
      if      (lv == 0) { tCoord = 5.0 * INV6; side =  1.0; }
      else if (lv == 1) { tCoord = 1.0;        side =  0.0; }
      else              { tCoord = 5.0 * INV6; side = -1.0; }
    }

    vec2 spine = evalMaxSpine(tCoord, root, dir, perp, projLen, bend, wave, droop);
    float archZ = sin(tCoord * 1.50);
    vec2 shPos = spine + uSunShadowDir * (shLen * (0.06 + 0.94 * archZ));
    // Slight penumbra widening toward tip
    float sw = halfW * (1.14 - tCoord * 0.68) * (1.0 + tCoord * 0.18);

    // Local perpendicular along curve tangent
    vec2 spineNext = evalMaxSpine(min(1.0, tCoord + 0.05), root, dir, perp, projLen, bend, wave, droop);
    vec2 tang = normalize(spineNext - spine + dir * 1e-5);
    vec2 segPerp = vec2(-tang.y, tang.x);

    finalPos = shPos + segPerp * (sw * side);
    vAcross = side;
    vAlong = tCoord;
    vShadowCol = vec4(4.0 / 255.0, 10.0 / 255.0, 3.0 / 255.0, uShadowAlpha);
    vIsShadow = 1.0;
  } else {
    int bvid = vid - 33;
    int seg = bvid / 6;
    int lv = bvid - seg * 6;
    float t0 = float(seg) * INV6;
    float t1 = float(seg + 1) * INV6;

    float tCoord;
    float side;
    if      (lv == 0) { tCoord = t0; side =  1.0; }
    else if (lv == 1) { tCoord = t1; side =  1.0; }
    else if (lv == 2) { tCoord = t1; side = -1.0; }
    else if (lv == 3) { tCoord = t0; side =  1.0; }
    else if (lv == 4) { tCoord = t1; side = -1.0; }
    else              { tCoord = t0; side = -1.0; }

    vec2 spine = evalMaxSpine(tCoord, root, dir, perp, projLen, bend, wave, droop);
    vec2 spinePrev = evalMaxSpine(max(0.0, tCoord - 0.04), root, dir, perp, projLen, bend, wave, droop);
    vec2 spineNext = evalMaxSpine(min(1.0, tCoord + 0.04), root, dir, perp, projLen, bend, wave, droop);
    vec2 tang = normalize(spineNext - spinePrev + dir * 1e-5);
    vec2 segPerp = vec2(-tang.y, tang.x);

    float w = evalMaxWidth(tCoord, halfW, uTipTaper, twistPhase, twistRate);
    finalPos = spine + segPerp * (w * side);

    // 3D leaf normal approximation along arch for realistic directional + SSS lighting
    float slopeZ = cos(tCoord * 1.48) * cos(inclRad);
    vec3 bladeNorm = normalize(vec3(-tang * slopeZ * 0.72, max(0.25, sin(inclRad) + 0.35 * tCoord)));
    vSunDot = clamp(dot(bladeNorm, uSunDir), 0.0, 1.0);
    vCrossLight = clamp(dot(segPerp, uSunDir.xy), -1.0, 1.0);

    float vr = hashToFloat(h13);
    int variant = vr < uDryProb ? 2 : (vr < uEmProb ? 1 : 0);
    float warmth = localTint + (hashToFloat(h14) - 0.5) * 0.85;
    float jit = (hashToFloat(h15) - 0.5) * 0.085;
    bool tipSpec = uIsUpperLayer && (hashToFloat(h16) < 0.42);

    // Subtle directional sun modulation per blade orientation
    float dirLight = clamp(0.84 + vSunDot * 0.32, 0.72, 1.18);
    float combinedShade = terrainShadeMul * dirLight;

    vColBase = evalNeutralBladeColor(uTBase + jit * 0.5, warmth, variant, combinedShade, false, uColorVar, uTipSpecular);
    vColMid  = evalNeutralBladeColor(uTMid  + jit, warmth, variant, combinedShade, false, uColorVar, uTipSpecular);
    vColTip  = evalNeutralBladeColor(uTTip  + jit + (isSteep ? 0.03 : 0.0), warmth + 0.08, variant, combinedShade, false, uColorVar, uTipSpecular);

    vAlong = tCoord;
    vAcross = (tCoord > 0.99 && uTipTaper > 0.5) ? side * 0.28 : side;
    vBladeRand = hashToFloat(h17);
    vTipSpecFlag = tipSpec ? 1.0 : 0.0;
    vIsShadow = 0.0;
  }

  vec2 subPos = (finalPos - uUvRect.xy) / uUvRect.zw;
  gl_Position = vec4(subPos * 2.0 - 1.0, 0.0, 1.0);
}
`;

const GRASS_RAW_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform float uMaxSubsurface;
uniform float uMaxLeafVeins;
uniform float uTipSpecular;

in vec3 vColBase;
in vec3 vColMid;
in vec3 vColTip;
in vec4 vShadowCol;
in float vAlong;
in float vAcross;
in float vIsShadow;
in float vSunDot;
in float vCrossLight;
in float vBladeRand;
in float vTipSpecFlag;

out vec4 outColor;

void main() {
  float fw = min(0.42, fwidth(vAcross));
  if (vIsShadow > 0.5) {
    // Penumbra widens softly from root to tip
    float feather = mix(0.58, 0.25, vAlong);
    float edge = 1.0 - smoothstep(feather, 1.06, abs(vAcross));
    float a = vShadowCol.a * mix(0.52, 1.0, edge) * (1.0 - vAlong * 0.22);
    outColor = vec4(vShadowCol.rgb * a, a);
    return;
  }

  float aa = 1.0 - smoothstep(1.0 - fw * 0.78, 1.0 + fw * 0.22, abs(vAcross));
  if (aa < 0.01) discard;

  // Smooth continuous root → mid → tip botanical gradient
  vec3 col = vAlong < 0.5
    ? mix(vColBase, vColMid, smoothstep(0.0, 0.5, vAlong))
    : mix(vColMid, vColTip, smoothstep(0.5, 1.0, vAlong));

  // Root sheath micro-occlusion near soil attachment
  col *= mix(0.84, 1.0, smoothstep(0.0, 0.16, vAlong));

  // Botanical V-fold cross-section, raised central midrib & fine parallel leaf veins
  if (uMaxLeafVeins > 0.01) {
    float absA = abs(vAcross);
    // Raised central keel / midrib highlight
    float midrib = exp(-absA * absA * 42.0);
    // Fine longitudinal vascular striations along leaf
    float veins = sin(absA * 22.0) * 0.5 + 0.5;
    // Directional V-fold tilt: sun-facing half of the folded blade is slightly brighter
    float halfFold = sign(vAcross) * vCrossLight * 0.11 * uMaxLeafVeins;
    float microStruct = 1.0 + halfFold + midrib * 0.11 * uMaxLeafVeins + (veins - 0.5) * 0.065 * uMaxLeafVeins;
    col *= microStruct;

    // Subtle organic sun-dried micro-tip fraying on ~18% of blades
    if (vBladeRand > 0.82 && vAlong > 0.82) {
      float dryTip = smoothstep(0.82, 0.99, vAlong) * uMaxLeafVeins * 0.55;
      col = mix(col, vec3(0.56, 0.50, 0.24), dryTip);
    }
  } else {
    col *= 1.0 + (1.0 - abs(vAcross)) * 0.045;
  }

  // Backlit subsurface scattering (warm translucent sunlight glowing through thin upper leaf edges)
  if (uMaxSubsurface > 0.01) {
    float thinness = smoothstep(0.22, 0.95, vAlong) * (0.55 + 0.45 * abs(vAcross));
    float sssPower = (0.35 + 0.65 * vSunDot) * thinness * uMaxSubsurface;
    vec3 sssTint = vec3(0.24, 0.34, 0.04);
    col += col * sssTint * sssPower * 1.45 + vec3(0.05, 0.08, 0.01) * sssPower;
  }

  // Anisotropic cuticle grazing sheen + delicate morning dew glints on upper tips
  if (uTipSpecular > 0.01) {
    float ridgeD = (vAlong - 0.72) * 3.8;
    float ridge = exp(-(ridgeD * ridgeD)) * (0.4 + 0.6 * (1.0 - abs(vAcross)));
    float specAmt = uTipSpecular * (0.14 + 0.26 * vTipSpecFlag) * ridge * (0.4 + 0.6 * vSunDot);
    col += vec3(specAmt * 0.92, specAmt * 1.0, specAmt * 0.66);

    // Occasional crisp micro-dew highlight droplet on upper-canopy tips
    if (vTipSpecFlag > 0.5 && vBladeRand < 0.16) {
      float dewDist = length(vec2((vAlong - 0.86) * 8.0, vAcross * 1.4));
      float dew = smoothstep(0.55, 0.10, dewDist) * uTipSpecular * 0.42;
      col += vec3(dew * 0.95, dew * 1.0, dew * 0.88);
    }
  }

  col = clamp(col, 0.0, 1.0);
  outColor = vec4(col * aa, aa);
}
`;

// =========================================================================
// PASS 3B: PAINTERLY OIL & STYLIZED CARTOON/ANIME GRASS (2-Segment, 21 Verts)
// Anchored to the exact same tuft grid, terrain heightmap, wind flow & base colors!
// uStyle == 1: Painterly Oil (5 studio brushes + pigment mix)
// uStyle == 2: Stylized Art (bold anime/cartoon tapered ribbons & cel tufts)
// =========================================================================
const GRASS_ART_VS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in uint aPackedInst;

uniform sampler2D uTerrain;
uniform sampler2D uWeatherNoise;
uniform sampler2D uFlowMap;
uniform vec4 uUvRect;
uniform int uStyle; // 1 = Painterly Oil, 2 = Stylized Cartoon/Anime
uniform float uOilBrushScale;
uniform int uOilBrushType;
uniform float uOilColorJitter;
uniform float uStylizedChunkiness;

uniform uint uSeed;
uniform uint uInstanceOffset;
uniform uint uSliceIndex;
uniform bool uTile;
uniform bool uUsePackedInst;
uniform float uWrapMargin;

uniform float uSliceZ;
uniform float uTBase;
uniform float uTMid;
uniform float uTTip;
uniform float uLenMul;
uniform float uWMul;
uniform float uShadowAlpha;
uniform bool uIsUpperLayer;

uniform float uTuftCells;
uniform float uTuftProb;
uniform float uTuftRadMax;
uniform float uBareAmt;
uniform float uSplay;
uniform float uChaos;
uniform float uWindStr;
uniform float uWindRad;
uniform float uFlowStr;
uniform float uFlowFreq;
uniform float uUpright;
uniform float uLenBase;
uniform float uLenVar;
uniform float uWidthBase;
uniform float uTipTaper;
uniform float uCurvBase;
uniform float uSBendBase;

uniform float uColorVar;
uniform float uDryProb;
uniform float uEmProb;
uniform float uTipSpecular;
uniform vec3 uSunDir;
uniform vec2 uSunShadowDir;
uniform float uShadowScale;
uniform float uTerrainShadow;
uniform float uHeightCoupling;
uniform bool uUseTerrain;

uniform float uAnimPhase;
uniform float uAnimActive;
uniform float uAnimGust;
uniform float uAnimFlutter;
uniform float uAnimSwirl;
uniform float uAnimWaveScale;
uniform float uWetness;
uniform float uRainPuddles;
uniform float uFrostSnow;
uniform float uReliefAmt;

out vec4 vColor;
out float vAcross;
out float vAlong;
out float vIsShadow;
out float vBladeRand;
out float vCrossLight;

${GLSL_NOISE_LIB}
${GLSL_GRASS_SHARED}

void main() {
  vColor = vec4(0.0);
  vAcross = 0.0;
  vAlong = 0.0;
  vIsShadow = 0.0;
  vBladeRand = 0.0;
  vCrossLight = 0.0;

  // 9 shadow verts (1 quad + 1 tip tri) + 12 blade verts (2 quads) = 21 verts
  int vid = gl_VertexID;
  bool isShadow = vid < 9;

  if (isShadow && uShadowAlpha <= 0.005) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vIsShadow = 1.0;
    return;
  }

  uint bladeId;
  uint wrapIdx;
  if (uUsePackedInst) {
    bladeId = aPackedInst & 0x0FFFFFFFu;
    wrapIdx = aPackedInst >> 28u;
  } else {
    uint wrapCount = uTile ? 9u : 1u;
    uint rawInst = uint(gl_InstanceID);
    bladeId = (rawInst / wrapCount) + uInstanceOffset;
    wrapIdx = uTile ? (rawInst % 9u) : 0u;
  }
  vec2 wrapOffset = getWrapOffset(wrapIdx);

  uint baseHash = pcgHash(bladeId * 1664525u + uSliceIndex * 1013904223u + uSeed * 747796405u);

  uint h1 = pcgHash(baseHash + 1u);
  uint h2 = pcgHash(baseHash + 2u);
  uint h3 = pcgHash(baseHash + 3u);
  uint h4 = pcgHash(baseHash + 4u);
  uint h5 = pcgHash(baseHash + 5u);
  uint h6 = pcgHash(baseHash + 6u);
  uint h7 = pcgHash(baseHash + 7u);

  float rTuft = hashToFloat(h1);
  float rPosA = hashToFloat(h2);
  float rPosB = hashToFloat(h3);
  float rAngA = hashToFloat(h4);
  float rAngB = hashToFloat(h5);

  const float PI2 = 6.28318530718;
  vec2 pos;
  float azimuth;
  float localScale;
  float localTint;

  // Stylized art gathers blades gently into cohesive iconic anime/cartoon grass tufts
  float effectiveTuftProb = uStyle == 2
    ? mix(uTuftProb, min(1.0, uTuftProb + 0.22), uStylizedChunkiness)
    : uTuftProb;
  float effectiveRadMax = uStyle == 2
    ? uTuftRadMax * (1.0 - uStylizedChunkiness * 0.28)
    : uTuftRadMax;

  if (rTuft < effectiveTuftProb) {
    float totalCells = uTuftCells * uTuftCells;
    uint ti = uint(floor(rPosA * totalCells));
    uint cellsU = uint(uTuftCells);
    uint gx = ti % cellsU;
    uint gy = ti / cellsU;
    uint th0 = pcgHash(gx * 374761393u + gy * 668265263u + (uSeed + 307u) * 2246822519u);
    uint th1 = pcgHash(th0 + 17u);
    uint th2 = pcgHash(th0 + 31u);
    uint th3 = pcgHash(th0 + 53u);

    vec2 tuftCenter = (vec2(float(gx), float(gy)) + vec2(0.08 + hashToFloat(th0) * 0.84, 0.08 + hashToFloat(th1) * 0.84)) / uTuftCells;
    float rAng = rAngA * PI2;
    float rDist = sqrt(rPosB) * effectiveRadMax;
    pos = tuftCenter + vec2(cos(rAng), sin(rAng)) * rDist;
    if (uTile) {
      pos = fract(pos);
      if (pos.x >= 1.0) pos.x = 0.0;
      if (pos.y >= 1.0) pos.y = 0.0;
    }

    azimuth = rAng * uSplay + rAngB * PI2 * (1.0 - uSplay) + (hashToFloat(h6) - 0.5) * 1.4 * uChaos;
    localScale = 0.86 + hashToFloat(th2) * 0.28;
    localTint = (hashToFloat(th3) - 0.5) * 0.55;
  } else {
    pos = vec2(rPosA, rPosB);
    azimuth = rAngA * PI2;
    localScale = 0.88 + rAngB * 0.24;
    localTint = (hashToFloat(h6) - 0.5) * 0.45;
  }

  vec2 root = pos + wrapOffset;
  if (root.x + uWrapMargin < uUvRect.x || root.x - uWrapMargin > uUvRect.x + uUvRect.z ||
      root.y + uWrapMargin < uUvRect.y || root.y - uWrapMargin > uUvRect.y + uUvRect.w) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  vec4 tData = texture(uTerrain, pos);
  if (uBareAmt > 0.001 && tData.a > 1.0 - uBareAmt * 0.86) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  if (uFlowStr > 0.001) {
    vec2 fcs = texture(uFlowMap, uTile ? fract(pos) : clamp(pos, 0.0, 1.0)).rg * 2.0 - 1.0;
    float cAz = cos(azimuth);
    float sAz = sin(azimuth);
    float fDiff = atan(fcs.y * cAz - fcs.x * sAz, fcs.x * cAz + fcs.y * sAz);
    azimuth += fDiff * uFlowStr;
  }

  float bladeTopH = mix(0.14, 0.54, clamp(uSliceZ * 0.78 + (localScale - 0.85) * 0.5, 0.0, 1.0));
  vec4 wNoise = (uRainPuddles > 0.002 || uFrostSnow > 0.002)
    ? texture(uWeatherNoise, uTile ? fract(pos) : clamp(pos, 0.0, 1.0))
    : vec4(0.5);
  float windMobility = evalWeatherWindMobility(
    wNoise,
    tData.r,
    uWetness,
    uRainPuddles,
    uFrostSnow,
    uReliefAmt,
    bladeTopH
  );

  vec4 windAnim = vec4(0.0);
  if (uAnimActive > 0.5 && windMobility > 0.001) {
    windAnim = evalPeriodicWindField(
      pos,
      uWindRad,
      uAnimWaveScale,
      uAnimPhase,
      uTile,
      localTint * 11.42,
      hashToFloat(h6) * PI2
    );
    azimuth += (windAnim.y * uAnimSwirl * 0.42 + (windAnim.z * 0.22 + windAnim.w * 0.28) * uAnimFlutter) * windMobility;
  }

  float effWindRad = uWindRad + windAnim.y * uAnimSwirl * 0.55 * uAnimActive * windMobility;
  float gustPull = (windAnim.x * 0.5 + 0.5) * uAnimGust * 0.62 * uAnimActive * windMobility;
  float effWindStr = clamp(uWindStr * windMobility + gustPull, 0.0, 1.0);
  if (effWindStr > 0.001) {
    float diff = atan(sin(effWindRad - azimuth), cos(effWindRad - azimuth));
    azimuth += diff * effWindStr * (1.0 - uChaos * 0.35);
  }

  float terrainShadeMul = 1.0;
  float terrainHeightScale = 1.0;
  float terrainTiltBoost = 0.0;
  float terrainShMul = 1.0;

  if (uUseTerrain && uHeightCoupling > 0.005) {
    float h = tData.r;
    float nx = tData.g * 2.0 - 1.0;
    float ny = tData.b * 2.0 - 1.0;
    float nz = sqrt(max(0.01, 1.0 - nx * nx - ny * ny));
    float ndotl = nx * uSunDir.x + ny * uSunDir.y + nz * uSunDir.z;

    float slopeLight = 1.0 + (ndotl - uSunDir.z) * 1.35 * uTerrainShadow * uHeightCoupling;
    float creviceShade = 1.0 + (h - 0.5) * (0.68 * uTerrainShadow * uHeightCoupling * (1.25 - uSliceZ * 0.55));
    terrainShadeMul = clamp(slopeLight * creviceShade, 0.32, 1.48);

    float slopeMag = length(vec2(nx, ny));
    if (slopeMag > 0.04) {
      float slopeAng = atan(ny, nx);
      float sDiff = atan(sin(slopeAng - azimuth), cos(slopeAng - azimuth));
      azimuth += sDiff * min(0.65, slopeMag * 1.15 * uHeightCoupling);
      terrainTiltBoost = slopeMag * 18.0 * uHeightCoupling;
    }

    terrainHeightScale = 1.0 + (h - 0.5) * 0.34 * uHeightCoupling;
    terrainShMul = clamp(1.0 - (ndotl - uSunDir.z) * 0.65 * uHeightCoupling, 0.65, 1.55);
  }

  uint h8  = pcgHash(baseHash + 8u);
  uint h9  = pcgHash(baseHash + 9u);
  uint h10 = pcgHash(baseHash + 10u);
  uint h11 = pcgHash(baseHash + 11u);
  uint h12 = pcgHash(baseHash + 12u);
  uint h13 = pcgHash(baseHash + 13u);
  uint h14 = pcgHash(baseHash + 14u);
  uint h15 = pcgHash(baseHash + 15u);

  float uHigh = smoothstep(0.55, 1.0, uUpright);
  float steepProb = mix(0.18 + uUpright * 0.45, 0.985, uHigh);
  bool isSteep = hashToFloat(h7) < steepProb;
  float steepMin = mix(10.0, 1.2, uHigh);
  float steepSpan = mix(20.0 + (1.0 - uUpright) * 18.0, 4.8, uHigh);
  float flatMin = mix(24.0, 3.5, uHigh);
  float flatSpan = mix(52.0 - uUpright * 24.0, 9.0, uHigh);
  float inclDeg = isSteep
    ? (steepMin + hashToFloat(h8) * steepSpan)
    : (flatMin + hashToFloat(h8) * flatSpan);
  float animLeanDeg = ((windAnim.x * 0.5 + 0.5) * uAnimGust * 20.0 + (windAnim.z * 0.45 + windAnim.w * 0.55) * uAnimFlutter * 9.0) * uAnimActive * windMobility;
  inclDeg = clamp(inclDeg + (uWindStr * windMobility) * (24.0 * (1.0 - uHigh * 0.45)) + animLeanDeg * (1.0 - uHigh * 0.35) + terrainTiltBoost * (1.0 - uHigh * 0.5), 1.0, 84.0);
  float inclRad = inclDeg * 0.01745329252;

  float len3D = uLenBase * (1.0 + (hashToFloat(h9) - 0.5) * 1.2 * uLenVar) * uLenMul * localScale * terrainHeightScale;
  float projLen = max(0.0006, len3D * sin(inclRad));
  float tipHeightZ = len3D * cos(inclRad);
  float halfW = uWidthBase * (0.72 + hashToFloat(h10) * 0.58) * uWMul;

  if (uStyle == 1) {
    // Painterly Oil: expressive oil brushwork scaling smoothly up to bold 4.5x impasto strokes
    projLen *= 1.08 * (0.76 + 0.24 * uOilBrushScale);
    halfW *= 2.08 * uOilBrushScale;

    if (uOilBrushType == 1) {
      projLen *= 0.84;
      halfW *= 1.32;
    } else if (uOilBrushType == 2) {
      projLen *= 1.06;
      halfW *= 1.44;
    } else if (uOilBrushType == 3) {
      projLen *= 1.18;
      halfW *= 1.26;
    } else if (uOilBrushType == 4) {
      projLen *= 1.02;
      halfW *= 1.05;
    }
  } else {
    // Stylized Cartoon / Anime: bold, clean, sweeping graphic grass ribbons
    float bold = uStylizedChunkiness;
    projLen *= 1.08 + bold * 0.26;
    halfW *= 1.42 + bold * 1.15;
  }

  float brushCurveMul = (uStyle == 1 && uOilBrushType == 2) ? 0.35 : (uStyle == 2 ? 1.18 : 1.0);
  float curveAmt = (hashToFloat(h11) - 0.5) * 2.0 * uCurvBase * (isSteep ? 0.45 : 0.95) * (1.0 - uHigh * 0.55) * brushCurveMul;
  float sBendAmt = (hashToFloat(h12) - 0.5) * 2.0 * uSBendBase * (1.0 - uHigh * 0.45) * brushCurveMul;
  if (uAnimActive > 0.5 && windMobility > 0.001) {
    curveAmt += (windAnim.x * uAnimGust * 0.28 + windAnim.w * uAnimFlutter * 0.20) * brushCurveMul * windMobility;
    sBendAmt += (windAnim.w * uAnimFlutter * 0.20 + windAnim.y * uAnimSwirl * 0.12) * brushCurveMul * windMobility;
  }
  vec2 dir = vec2(cos(azimuth), sin(azimuth));
  vec2 perp = vec2(-dir.y, dir.x);
  vCrossLight = dot(perp, normalize(uSunDir.xy + vec2(0.0001)));

  float bend = projLen * curveAmt;
  float wave = projLen * sBendAmt;

  vec2 p0 = root;
  vec2 p1 = root + dir * (projLen * 0.52) + perp * (bend * 0.42 + wave * 0.52);
  vec2 p2 = root + dir * projLen + perp * (bend - wave * 0.22);

  vec2 finalPos;
  vBladeRand = hashToFloat(h15);

  if (isShadow) {
    float shLen = tipHeightZ * uShadowScale * terrainShMul;
    vec2 s0 = p0 + uSunShadowDir * (shLen * 0.12);
    vec2 s1 = p1 + uSunShadowDir * (shLen * 0.55);
    vec2 s2 = p2 + uSunShadowDir * shLen;

    float sw = halfW * (uStyle == 1 ? 1.14 : 1.06);
    vec2 sl0 = s0 + perp * sw;
    vec2 sr0 = s0 - perp * sw;
    vec2 sl1 = s1 + perp * (sw * 0.62);
    vec2 sr1 = s1 - perp * (sw * 0.62);

    if      (vid == 0) { finalPos = sl0; vAcross =  1.0; vAlong = 0.0; }
    else if (vid == 1) { finalPos = sl1; vAcross =  1.0; vAlong = 0.5; }
    else if (vid == 2) { finalPos = sr1; vAcross = -1.0; vAlong = 0.5; }
    else if (vid == 3) { finalPos = sl0; vAcross =  1.0; vAlong = 0.0; }
    else if (vid == 4) { finalPos = sr1; vAcross = -1.0; vAlong = 0.5; }
    else if (vid == 5) { finalPos = sr0; vAcross = -1.0; vAlong = 0.0; }
    else if (vid == 6) { finalPos = sl1; vAcross =  1.0; vAlong = 0.5; }
    else if (vid == 7) { finalPos = s2;  vAcross =  0.0; vAlong = 1.0; }
    else               { finalPos = sr1; vAcross = -1.0; vAlong = 0.5; }

    // Painterly & Stylized shadows use rich cool teal-emerald shadow temperatures (never muddy black)
    vec3 shCol = uStyle == 1
      ? vec3(7.0 / 255.0, 18.0 / 255.0, 15.0 / 255.0)
      : vec3(6.0 / 255.0, 22.0 / 255.0, 24.0 / 255.0);
    vColor = vec4(shCol, uShadowAlpha);
    vIsShadow = 1.0;
  } else {
    float vr = hashToFloat(h13);
    int variant = vr < uDryProb ? 2 : (vr < uEmProb ? 1 : 0);
    float warmth = localTint + (hashToFloat(h14) - 0.5) * 0.85;
    float jit = (vBladeRand - 0.5) * 0.08;
    bool tipSpec = uIsUpperLayer && (hashToFloat(pcgHash(baseHash + 16u)) < 0.35);

    vec3 colBase = evalNeutralBladeColor(uTBase + jit * 0.5, warmth, variant, terrainShadeMul, false, uColorVar, uTipSpecular);
    vec3 colMid  = evalNeutralBladeColor(uTMid  + jit, warmth, variant, terrainShadeMul, false, uColorVar, uTipSpecular);
    vec3 colTip  = evalNeutralBladeColor(uTTip  + jit + (isSteep ? 0.03 : 0.0), warmth + 0.10, variant, terrainShadeMul, tipSpec, uColorVar, uTipSpecular);

    if (uStyle == 1) {
      // Painterly oil: cool-shadow / warm-sunlit chroma split + hand-mixed pigment variation per stroke
      colBase *= vec3(0.90, 1.02, 1.14);
      colTip  *= vec3(1.07, 1.03, 0.90);

      if (uOilColorJitter > 0.01) {
        float pShift = (hashToFloat(pcgHash(baseHash + 19u)) - 0.5) * 2.0 * uOilColorJitter;
        float vShift = (hashToFloat(pcgHash(baseHash + 23u)) - 0.5) * 0.24 * uOilColorJitter;
        vec3 pigmentBias = vec3(pShift * 0.11, pShift * 0.04, -pShift * 0.09);
        colBase = clamp(colBase * (1.0 + vShift) + pigmentBias * 0.65, 0.0, 1.0);
        colMid  = clamp(colMid  * (1.0 + vShift) + pigmentBias, 0.0, 1.0);
        colTip  = clamp(colTip  * (1.0 + vShift * 0.8) + pigmentBias * 1.15, 0.0, 1.0);
      }
    } else {
      // Stylized anime/cartoon: clean luminous emerald-teal shadow base → bright sunny warm-lime tip
      colBase *= vec3(0.84, 1.04, 1.22);
      colMid  *= vec3(0.96, 1.08, 0.96);
      colTip  *= vec3(1.12, 1.08, 0.84);
    }

    float w0 = halfW;
    float w1 = halfW * (0.78 - uTipTaper * 0.16);
    float w2 = halfW * (1.0 - uTipTaper) * 0.36;

    if (uStyle == 1) {
      if (uOilBrushType == 0) {
        w0 = halfW * 1.10;
        w1 = halfW * (0.98 - uTipTaper * 0.10);
        w2 = halfW * mix(0.84, 0.42, uTipTaper);
      } else if (uOilBrushType == 1) {
        w0 = halfW * 0.72;
        w1 = halfW * 1.25;
        w2 = halfW * 0.70;
      } else if (uOilBrushType == 2) {
        w0 = halfW * 1.25;
        w1 = halfW * 1.15;
        w2 = halfW * mix(0.95, 0.58, uTipTaper);
      } else if (uOilBrushType == 3) {
        w0 = halfW * 0.58;
        w1 = halfW * 1.08;
        w2 = halfW * 1.48;
      } else {
        w0 = halfW * 1.04;
        w1 = halfW * (0.90 - uTipTaper * 0.12);
        w2 = halfW * mix(0.65, 0.24, uTipTaper);
      }
    } else {
      // Stylized anime blade: fuller sculpted base & crisp pointed sword-leaf tip
      w0 = halfW * 1.06;
      w1 = halfW * (0.82 - uTipTaper * 0.18);
      w2 = halfW * mix(0.32, 0.04, uTipTaper);
    }

    vec2 bl0 = p0 + perp * w0;
    vec2 br0 = p0 - perp * w0;
    vec2 bl1 = p1 + perp * w1;
    vec2 br1 = p1 - perp * w1;
    vec2 bl2 = p2 + perp * w2;
    vec2 br2 = p2 - perp * w2;

    int bvid = vid - 9;
    vec3 segCol;

    if      (bvid == 0)  { finalPos = bl0; vAcross =  1.0; vAlong = 0.0; segCol = colBase; }
    else if (bvid == 1)  { finalPos = bl1; vAcross =  1.0; vAlong = 0.5; segCol = colMid; }
    else if (bvid == 2)  { finalPos = br1; vAcross = -1.0; vAlong = 0.5; segCol = colMid; }
    else if (bvid == 3)  { finalPos = bl0; vAcross =  1.0; vAlong = 0.0; segCol = colBase; }
    else if (bvid == 4)  { finalPos = br1; vAcross = -1.0; vAlong = 0.5; segCol = colMid; }
    else if (bvid == 5)  { finalPos = br0; vAcross = -1.0; vAlong = 0.0; segCol = colBase; }
    else if (bvid == 6)  { finalPos = bl1; vAcross =  1.0; vAlong = 0.5; segCol = colMid; }
    else if (bvid == 7)  { finalPos = bl2; vAcross =  0.2; vAlong = 1.0; segCol = colTip; }
    else if (bvid == 8)  { finalPos = br2; vAcross = -0.2; vAlong = 1.0; segCol = colTip; }
    else if (bvid == 9)  { finalPos = bl1; vAcross =  1.0; vAlong = 0.5; segCol = colMid; }
    else if (bvid == 10) { finalPos = br2; vAcross = -0.2; vAlong = 1.0; segCol = colTip; }
    else                 { finalPos = br1; vAcross = -1.0; vAlong = 0.5; segCol = colMid; }

    vColor = vec4(clamp(segCol, 0.0, 1.0), 1.0);
    vIsShadow = 0.0;
  }

  vec2 subPos = (finalPos - uUvRect.xy) / uUvRect.zw;
  gl_Position = vec4(subPos * 2.0 - 1.0, 0.0, 1.0);
}
`;

const GRASS_ART_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform int uStyle; // 1 = Painterly Oil, 2 = Stylized Cartoon/Anime
uniform int uOilBrushType;
uniform float uOilWetness;

in vec4 vColor;
in float vAcross;
in float vAlong;
in float vIsShadow;
in float vBladeRand;
in float vCrossLight;

out vec4 outColor;

void main() {
  float a = vColor.a;
  float fw = min(0.45, fwidth(vAcross));

  if (uStyle == 2) {
    // Stylized Cartoon / Anime: clean crisp graphic blades with subtle two-tone cel ridge
    if (vIsShadow > 0.5) {
      float edge = 1.0 - smoothstep(0.52, 1.02, abs(vAcross));
      float shA = a * mix(0.62, 1.0, edge) * (1.0 - vAlong * 0.16);
      outColor = vec4(vColor.rgb * shA, shA);
      return;
    }

    float crispEdge = 1.0 - smoothstep(0.92 - fw, 1.0 + fw * 0.25, abs(vAcross));
    if (crispEdge < 0.03) discard;

    // Clean graphic two-plane anime leaf crease (sunlit plane vs shadow plane)
    float planeLit = step(0.0, vAcross * (vCrossLight >= 0.0 ? 1.0 : -1.0));
    float celRidge = mix(0.94, 1.07, planeLit);
    // Clean subtle tip bright catch
    float tipCatch = smoothstep(0.68, 0.96, vAlong) * 0.07;
    vec3 col = clamp(vColor.rgb * celRidge + vec3(tipCatch * 0.85, tipCatch, tipCatch * 0.35), 0.0, 1.0);
    float finalA = a * crispEdge;
    outColor = vec4(col * finalA, finalA);
    return;
  }

  // Painterly Oil: 5 distinct studio brush profiles!
  if (vIsShadow > 0.5) {
    float edge = 1.0 - smoothstep(0.32, 1.05, abs(vAcross));
    a *= mix(0.40, 1.0, edge);
    outColor = vec4(vColor.rgb * a, a);
    return;
  }

  float bristleA = sin(vAcross * 10.5 + vBladeRand * 14.0);
  float bristleB = sin(vAcross * 22.0 - vBladeRand * 8.0 + vAlong * 1.8);
  float bristle = bristleA * 0.62 + bristleB * 0.38;

  float finalA = a;
  float paintBody = 1.0;

  if (uOilBrushType == 0) {
    float edgeW = 0.84 - max(0.0, vAlong - 0.74) * 0.32;
    float brushEdge = 1.0 - smoothstep(edgeW - fw - uOilWetness * 0.16, 1.02 + bristle * 0.08, abs(vAcross));
    float dryTip = 1.0 - smoothstep(0.84, 1.02, vAlong - bristle * 0.08);
    finalA = a * brushEdge * mix(0.78, 1.0, dryTip);
    paintBody = 1.0 + bristle * 0.085 + (1.0 - abs(vAcross)) * 0.055;
  } else if (uOilBrushType == 1) {
    vec2 ell = vec2(vAcross * 0.96, (vAlong - 0.5) * 1.96);
    float d = length(ell);
    float softEdge = 0.72 - uOilWetness * 0.24;
    finalA = a * (1.0 - smoothstep(softEdge, 1.02 + bristle * 0.05, d));
    float dome = max(0.0, 1.0 - d * d);
    paintBody = 0.95 + dome * 0.13 + bristle * 0.035;
  } else if (uOilBrushType == 2) {
    float chiselEnd = 1.0 - smoothstep(0.90, 1.01, vAlong + abs(vAcross) * 0.08);
    float knifeEdge = 1.0 - smoothstep(0.90 - fw, 1.0, abs(vAcross));
    finalA = a * knifeEdge * chiselEnd;
    float ridgeBead = smoothstep(0.62, 0.90, abs(vAcross)) * (vAcross > 0.0 ? 0.14 : -0.10);
    float scrape = sin(vAlong * 26.0 + vBladeRand * 19.0) * 0.03;
    paintBody = 1.0 + ridgeBead + scrape;
  } else if (uOilBrushType == 3) {
    float fanFreq = 16.0 + vBladeRand * 6.0;
    float strands = sin(vAcross * fanFreq + vBladeRand * 11.0) * 0.5 + 0.5;
    float splayMask = smoothstep(0.22, 0.88, vAlong);
    float strandAlpha = mix(1.0, smoothstep(0.24, 0.74, strands), splayMask * 0.82);
    float outerEdge = 1.0 - smoothstep(0.84 - fw, 1.02, abs(vAcross));
    float tipFade = 1.0 - smoothstep(0.80, 1.02, vAlong - strands * 0.14);
    finalA = a * outerEdge * strandAlpha * tipFade;
    paintBody = 0.96 + strands * 0.11 + (1.0 - abs(vAcross)) * 0.04;
  } else {
    float tooth = sin(vAcross * 18.0 + vAlong * 14.0 + vBladeRand * 9.0) * 0.04;
    float crispEdge = 1.0 - smoothstep(0.88 - fw, 0.98 + tooth, abs(vAcross));
    float tipCut = 1.0 - smoothstep(0.90, 1.01, vAlong);
    finalA = a * crispEdge * tipCut;
    paintBody = 1.01 + (1.0 - abs(vAcross)) * 0.03 + tooth * 0.4;
  }

  if (finalA < 0.03) discard;

  float wetBlendA = finalA * mix(1.0, 0.84, uOilWetness * 0.55);
  vec3 col = clamp(vColor.rgb * paintBody, 0.0, 1.0);
  outColor = vec4(col * wetBlendA, wetBlendA);
}
`;

// =========================================================================
// PASS 4: OTHER PLANTS — SHADOWED CLOVER, 5 WEED SPECIES & 5 SMALL FLOWERS
// 12 Verts/Instance: Verts 0..5 = Cast Shadow, Verts 6..11 = Plant Canopy
// Drawn in height order (Clover → Weeds → Flowers) so plants cast shadows
// onto grass, soil, clovers, weeds, and themselves at the exact grass sun level!
// =========================================================================
const CLOVER_VS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in uint aPackedInst;

uniform sampler2D uTerrain;
uniform sampler2D uWeatherNoise;
uniform vec4 uUvRect;
uniform int uStyle; // 0 = Raw, 1 = Painterly, 2 = Stylized
uniform uint uSeed;
uniform bool uTile;
uniform bool uUsePackedInst;
uniform float uScaleFactor;
uniform float uPlantScale;
uniform float uPlantCluster;
uniform float uBareAmt;
uniform vec3 uSunDir;
uniform vec2 uSunShadowDir;
uniform float uShadowScale;
uniform float uShadowAlpha;
uniform float uTerrainShadow;
uniform float uHeightCoupling;
uniform bool uUseTerrain;
uniform float uColorVar;

// 0 = Clover, 1 = Weeds, 2 = Small Flowers
uniform int uPlantKind;
uniform int uWeedVariety;
uniform int uFlowerPalette;

uniform float uWindRad;
uniform float uAnimPhase;
uniform float uAnimActive;
uniform float uAnimGust;
uniform float uAnimWaveScale;
uniform float uAnimPlantSway;
uniform float uWetness;
uniform float uRainPuddles;
uniform float uFrostSnow;
uniform float uReliefAmt;

out vec2 vLocal;
out float vAngle;
out vec4 vColor;
out vec3 vAccent;
out float vKind;
out float vSpecies;
out float vIsShadow;
out float vRand;

${GLSL_NOISE_LIB}
${GLSL_GRASS_SHARED}

void main() {
  vLocal = vec2(0.0);
  vAngle = 0.0;
  vColor = vec4(0.0);
  vAccent = vec3(0.95, 0.82, 0.22);
  vKind = float(uPlantKind);
  vSpecies = 0.0;
  vIsShadow = 0.0;
  vRand = 0.0;

  int vid = gl_VertexID;
  bool isShadow = vid < 6;
  if (isShadow && uShadowAlpha <= 0.005) {
    gl_Position = vec4(2.0);
    vIsShadow = 1.0;
    return;
  }

  uint cid;
  uint wrapIdx;
  if (uUsePackedInst) {
    cid = aPackedInst & 0x0FFFFFFFu;
    wrapIdx = aPackedInst >> 28u;
  } else {
    uint wrapCount = uTile ? 9u : 1u;
    uint rawInst = uint(gl_InstanceID);
    cid = rawInst / wrapCount;
    wrapIdx = uTile ? (rawInst % 9u) : 0u;
  }
  vec2 wrapOffset = getWrapOffset(wrapIdx);

  uint kindSalt = uint(uPlantKind) * 1597334677u + 4127u;
  uint baseH = pcgHash(cid * 2246822519u + (uSeed + kindSalt) * 3266489917u);

  float r1 = hashToFloat(pcgHash(baseH + 1u));
  float r2 = hashToFloat(pcgHash(baseH + 2u));
  float r3 = hashToFloat(pcgHash(baseH + 3u));
  float r4 = hashToFloat(pcgHash(baseH + 4u));
  float r5 = hashToFloat(pcgHash(baseH + 5u));
  float r6 = hashToFloat(pcgHash(baseH + 6u));
  float r7 = hashToFloat(pcgHash(baseH + 7u));
  float r8 = hashToFloat(pcgHash(baseH + 8u));
  vRand = r8;

  // Natural botanical patch clustering vs uniform scatter
  vec2 pos;
  float clusterCells = uPlantKind == 1 ? 10.0 : (uPlantKind == 2 ? 12.0 : 14.0);
  if (r7 < uPlantCluster * 0.86) {
    float totalC = clusterCells * clusterCells;
    uint ci = uint(floor(r1 * totalC));
    uint cU = uint(clusterCells);
    uint gx = ci % cU;
    uint gy = ci / cU;
    uint ch0 = pcgHash(gx * 374761393u + gy * 668265263u + (uSeed + kindSalt + 911u) * 2246822519u);
    uint ch1 = pcgHash(ch0 + 19u);
    vec2 patchCenter = (vec2(float(gx), float(gy)) + vec2(0.12 + hashToFloat(ch0) * 0.76, 0.12 + hashToFloat(ch1) * 0.76)) / clusterCells;
    float ang = r4 * 6.2831853;
    float spread = (1.0 / clusterCells) * (0.42 + (1.0 - uPlantCluster) * 0.55);
    pos = patchCenter + vec2(cos(ang), sin(ang)) * (sqrt(r2) * spread);
    if (uTile) {
      pos = fract(pos);
      if (pos.x >= 1.0) pos.x = 0.0;
      if (pos.y >= 1.0) pos.y = 0.0;
    } else {
      pos = clamp(pos, 0.0, 1.0);
    }
  } else {
    pos = vec2(r1, r2);
  }

  // Species & size calibration per plant kind
  int species = 0;
  float basePx = 3.2;
  float heightFactor = 1.0;

  if (uPlantKind == 0) {
    // Clover: 94% classic 3-leaf, 6% lucky 4-leaf
    species = r5 > 0.94 ? 1 : 0;
    basePx = (2.6 + r3 * 2.5);
    heightFactor = 0.52 + r3 * 0.30;
  } else if (uPlantKind == 1) {
    // Weeds: 5 distinct species filtered by uWeedVariety
    if (uWeedVariety == 1) {
      // Rosettes: Dandelion Rosette (0) + Sorrel (2)
      species = r5 < 0.65 ? 0 : 2;
    } else if (uWeedVariety == 2) {
      // Broadleaf: Broadleaf Plantain (1) + Sorrel (2)
      species = r5 < 0.62 ? 1 : 2;
    } else if (uWeedVariety == 3) {
      // Fern & Ivy: Yarrow Fernweed (3) + Creeping Ground Ivy (4)
      species = r5 < 0.55 ? 3 : 4;
    } else {
      // Mixed Meadow: balanced mix of all 5 species
      species = int(floor(r5 * 5.0));
      if (species > 4) species = 4;
    }
    basePx = species == 0 ? (6.4 + r3 * 5.2)
           : species == 1 ? (5.6 + r3 * 4.4)
           : species == 2 ? (5.4 + r3 * 4.2)
           : species == 3 ? (6.2 + r3 * 4.6)
                          : (4.8 + r3 * 3.8);
    heightFactor = species == 1 ? 0.62 : (species == 4 ? 0.50 : 0.88 + r3 * 0.35);
  } else {
    // Small Flowers: 5 botanical species shaped by uFlowerPalette
    if (uFlowerPalette == 1) {
      // Daisies
      species = r5 < 0.84 ? 0 : 1;
    } else if (uFlowerPalette == 2) {
      // Buttercups & Dandelion blooms
      species = r5 < 0.66 ? 1 : 4;
    } else if (uFlowerPalette == 3) {
      // Blue & Violet
      species = r5 < 0.55 ? 2 : 3;
    } else if (uFlowerPalette == 4) {
      // Wild Pastel (Daisies, Forget-Me-Nots, Violets)
      species = r5 < 0.38 ? 0 : (r5 < 0.70 ? 2 : 3);
    } else {
      // Meadow Mix: all 5 species
      species = r5 < 0.32 ? 0 : (r5 < 0.56 ? 1 : (r5 < 0.74 ? 2 : (r5 < 0.89 ? 3 : 4)));
    }
    basePx = species == 2 ? (3.4 + r3 * 2.4)
           : species == 4 ? (3.8 + r3 * 2.8)
                          : (2.9 + r3 * 2.3);
    heightFactor = 1.08 + r3 * 0.52;
  }

  vSpecies = float(species);
  float r = basePx * uScaleFactor * uPlantScale / 1024.0;

  if (uStyle == 1) {
    r *= 1.25;
  } else if (uStyle == 2) {
    r *= 1.18;
  }

  vec4 tData = texture(uTerrain, pos);
  if (uBareAmt > 0.001 && tData.a > 1.0 - uBareAmt * 0.86) {
    gl_Position = vec4(2.0);
    return;
  }

  float shadeMul = 1.0;
  float terrainShMul = 1.0;
  if (uUseTerrain && uHeightCoupling > 0.005) {
    float h = tData.r;
    float nx = tData.g * 2.0 - 1.0;
    float ny = tData.b * 2.0 - 1.0;
    float nz = sqrt(max(0.01, 1.0 - nx * nx - ny * ny));
    float ndotl = nx * uSunDir.x + ny * uSunDir.y + nz * uSunDir.z;
    float slopeLight = 1.0 + (ndotl - uSunDir.z) * 1.30 * uTerrainShadow * uHeightCoupling;
    float creviceShade = 1.0 + (h - 0.5) * 0.50 * uTerrainShadow * uHeightCoupling;
    shadeMul = clamp(slopeLight * creviceShade, 0.34, 1.44);
    terrainShMul = clamp(1.0 - (ndotl - uSunDir.z) * 0.65 * uHeightCoupling, 0.65, 1.55);
  }

  // Exact same sun shadow direction & length law as grass blades!
  float plantHeightZ = (11.5 * uScaleFactor * uPlantScale / 1024.0) * heightFactor;
  float shLen = plantHeightZ * uShadowScale * terrainShMul;

  float plantTopH = clamp(0.28 + heightFactor * 0.22, 0.28, 0.62);
  vec4 wNoise = (uRainPuddles > 0.002 || uFrostSnow > 0.002)
    ? texture(uWeatherNoise, uTile ? fract(pos) : clamp(pos, 0.0, 1.0))
    : vec4(0.5);
  float windMobility = evalWeatherWindMobility(
    wNoise,
    tData.r,
    uWetness,
    uRainPuddles,
    uFrostSnow,
    uReliefAmt,
    plantTopH
  );

  vec2 animShift = vec2(0.0);
  float animRot = 0.0;
  if (uAnimActive > 0.5 && uAnimPlantSway > 0.005 && windMobility > 0.001) {
    vec4 wfAnim = evalPeriodicWindField(
      pos,
      uWindRad,
      uAnimWaveScale,
      uAnimPhase,
      uTile,
      r7 * 6.2831853,
      r8 * 6.2831853
    );
    vec2 wDir = vec2(cos(uWindRad), sin(uWindRad));
    vec2 wPerp = vec2(-wDir.y, wDir.x);
    float swayScale = r * (0.42 + heightFactor * 0.36) * uAnimPlantSway * windMobility;
    float gustPush = (wfAnim.x * 0.5 + 0.5) * max(0.32, uAnimGust);
    animShift = (wDir * gustPush * 0.85 + wPerp * wfAnim.w * 0.42) * swayScale;
    animRot = (wfAnim.x * 0.22 + wfAnim.w * 0.16) * uAnimPlantSway * windMobility;
  }

  vec2 centerPos = pos + animShift + wrapOffset + (isShadow ? uSunShadowDir * shLen : vec2(0.0));
  float margin = r * 1.8 + shLen + length(animShift);
  if (centerPos.x + margin < uUvRect.x || centerPos.x - margin > uUvRect.x + uUvRect.z ||
      centerPos.y + margin < uUvRect.y || centerPos.y - margin > uUvRect.y + uUvRect.w) {
    gl_Position = vec4(2.0);
    return;
  }

  vAngle = r4 * 6.2831853 + animRot;
  float tint = (r6 - 0.5) * 24.0 * (0.45 + uColorVar * 0.85);

  if (isShadow) {
    vec3 shCol = uStyle == 1
      ? vec3(7.0 / 255.0, 18.0 / 255.0, 15.0 / 255.0)
      : (uStyle == 2
        ? vec3(6.0 / 255.0, 22.0 / 255.0, 24.0 / 255.0)
        : vec3(5.0 / 255.0, 11.0 / 255.0, 3.0 / 255.0));
    vColor = vec4(shCol, uShadowAlpha);
    vIsShadow = 1.0;
  } else if (uPlantKind == 0) {
    // Rich botanical clover green harmonizing naturally with grass turf
    vec3 lc = vec3(58.0 + tint * 0.7, 114.0 + tint * 0.6, 38.0 - tint * 0.2) * shadeMul / 255.0;
    vColor = vec4(clamp(lc, 0.0, 1.0), 0.98);
    vAccent = clamp(lc * 1.38 + vec3(0.08, 0.11, 0.06), 0.0, 1.0);
  } else if (uPlantKind == 1) {
    // Distinct natural meadow weed foliage palettes designed to blend seamlessly into grass
    vec3 wc;
    vec3 rib;
    if (species == 0) {
      // Dandelion rosette: fresh slightly yellow-olive serrated leaves + pale midrib
      wc = vec3(68.0 + tint * 0.8, 118.0 + tint * 0.5, 34.0 - tint * 0.25);
      rib = vec3(132.0, 156.0, 82.0);
    } else if (species == 1) {
      // Broadleaf plantain: deeper cool emerald-jade ribbed leaves
      wc = vec3(48.0 + tint * 0.6, 98.0 + tint * 0.5, 36.0 + tint * 0.15);
      rib = vec3(106.0, 146.0, 74.0);
    } else if (species == 2) {
      // Wild sorrel / dock: rich olive-forest with subtle reddish-bronze veins/margins
      wc = vec3(62.0 + tint * 0.7, 102.0 + tint * 0.4, 34.0);
      rib = vec3(124.0, 72.0, 48.0);
    } else if (species == 3) {
      // Yarrow fernweed: airy silvery sage-emerald pinnate fronds
      wc = vec3(66.0 + tint * 0.6, 116.0 + tint * 0.5, 54.0 + tint * 0.2);
      rib = vec3(114.0, 148.0, 96.0);
    } else {
      // Creeping ground ivy: lush medium-dark scalloped leaves with subtle purple-green tint
      wc = vec3(54.0 + tint * 0.7, 104.0 + tint * 0.5, 42.0 + tint * 0.2);
      rib = vec3(92.0, 128.0, 68.0);
    }
    vColor = vec4(clamp(wc * shadeMul / 255.0, 0.0, 1.0), 0.98);
    vAccent = clamp(rib * shadeMul / 255.0, 0.0, 1.0);
  } else {
    // Small meadow wildflowers
    vec3 fc;
    vec3 core;
    if (species == 0) {
      // Lawn Daisy: crisp ivory-white petals (subtle blush-pink tint in Wild Pastel or ~25% natural)
      bool pinkTip = (uFlowerPalette == 4 && r8 > 0.45) || (r8 > 0.74);
      fc = pinkTip ? vec3(244.0, 214.0, 222.0) : vec3(242.0, 244.0, 228.0);
      core = vec3(236.0, 188.0, 46.0);
    } else if (species == 1) {
      // Meadow Buttercup: glossy golden yellow with chartreuse heart
      fc = vec3(246.0, 214.0, 58.0 + tint * 0.4);
      core = vec3(168.0, 186.0, 42.0);
    } else if (species == 2) {
      // Forget-Me-Not / Speedwell: sky-blue / periwinkle blossoms with sunny eye
      fc = vec3(122.0 + tint * 0.5, 178.0 + tint * 0.4, 246.0);
      core = vec3(248.0, 216.0, 74.0);
    } else if (species == 3) {
      // Wild Violet / Clover blossom: soft lavender-violet or dusty rose
      bool roseVar = (uFlowerPalette == 4 && r8 > 0.5) || (r8 > 0.65);
      fc = roseVar ? vec3(232.0, 154.0, 188.0) : vec3(178.0, 144.0, 232.0);
      core = roseVar ? vec3(244.0, 212.0, 116.0) : vec3(238.0, 206.0, 88.0);
    } else {
      // Golden Dandelion Bloom (or occasional airy white seed puff in Meadow Mix!)
      bool isPuff = (uFlowerPalette == 0 && r8 > 0.80);
      fc = isPuff ? vec3(234.0, 236.0, 228.0) : vec3(248.0, 204.0, 38.0);
      core = isPuff ? vec3(172.0, 168.0, 148.0) : vec3(220.0, 152.0, 20.0);
    }
    vColor = vec4(clamp(fc * shadeMul / 255.0, 0.0, 1.0), 0.97);
    vAccent = clamp(core * shadeMul / 255.0, 0.0, 1.0);
  }

  int lvid = isShadow ? vid : (vid - 6);
  float quadHalf = isShadow ? 1.58 : 1.48;
  vec2 corner;
  if      (lvid == 0) corner = vec2(-quadHalf, -quadHalf);
  else if (lvid == 1) corner = vec2( quadHalf, -quadHalf);
  else if (lvid == 2) corner = vec2( quadHalf,  quadHalf);
  else if (lvid == 3) corner = vec2(-quadHalf, -quadHalf);
  else if (lvid == 4) corner = vec2( quadHalf,  quadHalf);
  else                corner = vec2(-quadHalf,  quadHalf);

  vLocal = corner;
  vec2 p = centerPos + corner * r;
  vec2 subPos = (p - uUvRect.xy) / uUvRect.zw;
  gl_Position = vec4(subPos * 2.0 - 1.0, 0.0, 1.0);
}
`;

const CLOVER_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform int uStyle; // 0 = Raw, 1 = Painterly, 2 = Stylized
uniform vec3 uSunDir;

in vec2 vLocal;
in float vAngle;
in vec4 vColor;
in vec3 vAccent;
in float vKind;
in float vSpecies;
in float vIsShadow;
in float vRand;

out vec4 outColor;

// Rotate 2D vector by angle
vec2 rot2(vec2 p, float a) {
  float c = cos(a);
  float s = sin(a);
  return vec2(p.x * c - p.y * s, p.x * s + p.y * c);
}

// Evaluate SDF + botanical detail cues (x = signed dist, y = vein/midrib/core, z = leaf-sun dot, w = overlap AO)
vec4 evalPlantShape(vec2 p, int kind, int species) {
  vec2 sunXY = normalize(uSunDir.xy + vec2(0.0001));
  float dMin = 999.0;
  float detail = 0.0;
  float sunDot = 0.0;
  float overlapAO = 1.0;

  if (kind == 0) {
    // CLOVER: 3-leaf (or rare 4-leaf) heart-notched rosette
    int leaflets = species == 1 ? 4 : 3;
    float stepAng = 6.2831853 / float(leaflets);
    float leafR = leaflets == 4 ? 0.50 : 0.56;
    float offR = leaflets == 4 ? 0.66 : 0.68;

    for (int k = 0; k < 4; k++) {
      if (k >= leaflets) break;
      float a = vAngle + float(k) * stepAng;
      vec2 dir = vec2(cos(a), sin(a));
      vec2 center = dir * offR;
      vec2 rel = p - center;
      float d = length(rel) - leafR;

      // Heart-notch at outer leaflet edge
      if (uStyle == 0 || uStyle == 2) {
        vec2 notchPos = center + dir * (leafR * 0.96);
        float notch = length(p - notchPos) - leafR * 0.27;
        d = max(d, -notch);
      }
      if (d < dMin) {
        // Subtle self-shadowing where another leaflet already covers nearby
        if (dMin < 0.14) overlapAO = 0.84;
        dMin = d;
        sunDot = dot(dir, sunXY);
        if (uStyle == 0 || uStyle == 2) {
          float chevRing = abs(length(p - center * 0.62) - leafR * 0.50);
          detail = (1.0 - smoothstep(0.02, 0.12, chevRing)) * (uStyle == 0 ? 0.88 : 0.65);
        }
      }
    }
    // Tiny center stem tuck shadow
    float stemAO = smoothstep(0.06, 0.34, length(p));
    overlapAO *= mix(0.68, 1.0, stemAO);
    return vec4(dMin, detail, sunDot, overlapAO);
  }

  if (kind == 1) {
    // WEEDS: 5 distinct natural meadow species
    if (species == 0) {
      // 0: Dandelion Rosette — 7 radiating serrated lance leaves
      int leaves = 7;
      for (int k = 0; k < 7; k++) {
        float fk = float(k);
        float a = vAngle + fk * (6.2831853 / float(leaves)) + sin(fk * 3.1 + vRand * 6.0) * 0.14;
        vec2 dir = vec2(cos(a), sin(a));
        vec2 lp = rot2(p, -a);
        float len = 1.08 + fract(vRand * 7.3 + fk * 0.37) * 0.28;
        float t = clamp(lp.x / len, 0.0, 1.0);
        // Toothed runcinate serrated lobes along dandelion leaf margin
        float tooth = 0.075 * sin(t * 21.0) * smoothstep(0.14, 0.35, t) * (1.0 - smoothstep(0.82, 1.0, t));
        float halfW = (0.16 + 0.14 * sin(t * 3.14159)) * (1.0 - t * 0.32) + tooth;
        float dx = max(-lp.x, lp.x - len);
        float d = max(dx, abs(lp.y) - halfW);
        if (d < dMin) {
          if (dMin < 0.10) overlapAO = 0.80;
          dMin = d;
          sunDot = dot(dir, sunXY);
          float midrib = exp(-(lp.y * lp.y) * 240.0) * smoothstep(0.02, 0.15, t) * (1.0 - smoothstep(0.75, 0.98, t));
          detail = midrib;
        }
      }
      overlapAO *= mix(0.58, 1.0, smoothstep(0.08, 0.42, length(p)));
      return vec4(dMin, detail, sunDot, overlapAO);
    }

    if (species == 1) {
      // 1: Broadleaf Plantain — 5 broad cupped oval ribbed leaves
      for (int k = 0; k < 5; k++) {
        float fk = float(k);
        float a = vAngle + fk * (6.2831853 / 5.0) + (fk * 0.13);
        vec2 dir = vec2(cos(a), sin(a));
        vec2 lp = rot2(p, -a);
        float len = 0.92 + fract(vRand * 5.7 + fk * 0.41) * 0.24;
        vec2 ell = vec2((lp.x - len * 0.56) / (len * 0.52), lp.y / (len * 0.38));
        float d = (length(ell) - 1.0) * (len * 0.40);
        if (d < dMin) {
          if (dMin < 0.12) overlapAO = 0.78;
          dMin = d;
          sunDot = dot(dir, sunXY);
          // Characteristic parallel longitudinal ribs of plantain
          float ribs = pow(abs(cos(lp.y * 26.0)), 6.0) * (1.0 - smoothstep(0.72, 1.0, length(ell)));
          detail = ribs * 0.85;
        }
      }
      overlapAO *= mix(0.62, 1.0, smoothstep(0.06, 0.36, length(p)));
      return vec4(dMin, detail, sunDot, overlapAO);
    }

    if (species == 2) {
      // 2: Wild Sorrel / Dock — 5 wavy-margined spear leaves with subtle crimson-tinted ribs
      for (int k = 0; k < 5; k++) {
        float fk = float(k);
        float a = vAngle + fk * 1.2566 + sin(fk * 2.4 + vRand * 5.0) * 0.22;
        vec2 dir = vec2(cos(a), sin(a));
        vec2 lp = rot2(p, -a);
        float len = 1.02 + fract(vRand * 9.1 + fk * 0.29) * 0.26;
        float t = clamp(lp.x / len, 0.0, 1.0);
        float wave = sin(t * 16.0 + fk) * 0.035;
        float halfW = (0.23 * pow(max(0.0, sin(t * 3.14159)), 0.65) + 0.04 * (1.0 - t)) + wave;
        float d = max(max(-lp.x, lp.x - len), abs(lp.y) - halfW);
        if (d < dMin) {
          if (dMin < 0.10) overlapAO = 0.82;
          dMin = d;
          sunDot = dot(dir, sunXY);
          float vein = exp(-(lp.y * lp.y) * 280.0) * (1.0 - t * 0.6);
          float rim = smoothstep(halfW - 0.055, halfW, abs(lp.y));
          detail = max(vein * 0.85, rim * 0.45);
        }
      }
      overlapAO *= mix(0.64, 1.0, smoothstep(0.06, 0.34, length(p)));
      return vec4(dMin, detail, sunDot, overlapAO);
    }

    if (species == 3) {
      // 3: Yarrow / Fernweed — 5 lacy pinnate fern-like fronds
      for (int k = 0; k < 5; k++) {
        float fk = float(k);
        float a = vAngle + fk * 1.2566 + sin(fk * 1.9 + vRand * 7.0) * 0.18;
        vec2 dir = vec2(cos(a), sin(a));
        vec2 lp = rot2(p, -a);
        float len = 1.12 + fract(vRand * 4.3 + fk * 0.31) * 0.22;
        float t = clamp(lp.x / len, 0.0, 1.0);
        float env = sin(t * 3.14159) * 0.30;
        // Pinnate feathery leaflets along frond spine
        float pinnae = abs(sin(t * 26.0)) * env;
        float spine = 0.045 * (1.0 - t * 0.5);
        float halfW = max(spine, pinnae);
        float d = max(max(-lp.x, lp.x - len), abs(lp.y) - halfW);
        if (d < dMin) {
          if (dMin < 0.08) overlapAO = 0.85;
          dMin = d;
          sunDot = dot(dir, sunXY);
          detail = exp(-(lp.y * lp.y) * 320.0) * 0.6;
        }
      }
      overlapAO *= mix(0.68, 1.0, smoothstep(0.05, 0.30, length(p)));
      return vec4(dMin, detail, sunDot, overlapAO);
    }

    // 4: Creeping Ground Ivy / Chickweed — trailing sprig with 5 paired scalloped leaves
    for (int k = 0; k < 5; k++) {
      float fk = float(k);
      float along = -0.82 + fk * 0.41;
      float side = (k == 4) ? 0.0 : (mod(fk, 2.0) < 0.5 ? 1.0 : -1.0);
      vec2 base = rot2(vec2(along, side * 0.36), vAngle);
      vec2 rel = p - base;
      float ang = atan(rel.y, rel.x);
      float scallop = uStyle != 1 ? (0.032 * cos(ang * 6.0)) : 0.0;
      float rad = (k == 4 ? 0.34 : 0.36) + scallop;
      float d = length(rel) - rad;
      if (d < dMin) {
        if (dMin < 0.09) overlapAO = 0.84;
        dMin = d;
        sunDot = dot(normalize(base + vec2(0.001)), sunXY);
        detail = (1.0 - smoothstep(0.0, rad * 0.65, length(rel))) * 0.35;
      }
    }
    return vec4(dMin, detail, sunDot, overlapAO);
  }

  // SMALL FLOWERS (kind == 2): 5 distinct meadow wildflower species
  if (species == 0) {
    // 0: Lawn Daisy — 10 slender radiating petals around sunny pollen disk
    int petals = 10;
    for (int k = 0; k < 10; k++) {
      float a = vAngle + float(k) * (6.2831853 / 10.0);
      vec2 dir = vec2(cos(a), sin(a));
      vec2 lp = rot2(p, -a);
      vec2 ell = vec2((lp.x - 0.66) / 0.52, lp.y / 0.19);
      float d = (length(ell) - 1.0) * 0.22;
      if (d < dMin) {
        dMin = d;
        sunDot = dot(dir, sunXY);
      }
    }
    float diskD = length(p) - 0.36;
    dMin = min(dMin, diskD);
    detail = 1.0 - smoothstep(0.24, 0.38, length(p));
    overlapAO = mix(0.86, 1.0, smoothstep(0.25, 0.65, length(p)));
    return vec4(dMin, detail, sunDot, overlapAO);
  }

  if (species == 1) {
    // 1: Meadow Buttercup — 5 glossy cupped rounded petals
    for (int k = 0; k < 5; k++) {
      float a = vAngle + float(k) * (6.2831853 / 5.0);
      vec2 dir = vec2(cos(a), sin(a));
      vec2 rel = p - dir * 0.50;
      float d = length(rel) - 0.48;
      if (d < dMin) {
        if (dMin < 0.08) overlapAO = 0.88;
        dMin = d;
        sunDot = dot(dir, sunXY);
      }
    }
    dMin = min(dMin, length(p) - 0.30);
    detail = 1.0 - smoothstep(0.14, 0.30, length(p));
    return vec4(dMin, detail, sunDot, overlapAO);
  }

  if (species == 2) {
    // 2: Forget-Me-Not / Speedwell — cozy 2-blossom sky-blue cluster
    for (int b = 0; b < 2; b++) {
      vec2 bOff = b == 0 ? vec2(-0.34, -0.18) : vec2(0.36, 0.22);
      vec2 bp = p - rot2(bOff, vAngle);
      float bAng = vAngle + float(b) * 0.7;
      float bd = 999.0;
      for (int k = 0; k < 5; k++) {
        float a = bAng + float(k) * (6.2831853 / 5.0);
        vec2 dir = vec2(cos(a), sin(a));
        bd = min(bd, length(bp - dir * 0.30) - 0.26);
      }
      bd = min(bd, length(bp) - 0.18);
      if (bd < dMin) {
        dMin = bd;
        sunDot = dot(normalize(bp + vec2(0.001)), sunXY);
        detail = max(detail, 1.0 - smoothstep(0.09, 0.19, length(bp)));
      }
    }
    return vec4(dMin, detail, sunDot, 0.94);
  }

  if (species == 3) {
    // 3: Wild Violet — 5 asymmetric soft petals (2 upper, 3 lower)
    for (int k = 0; k < 5; k++) {
      float a = vAngle + float(k) * (6.2831853 / 5.0) + (k < 2 ? -0.08 : 0.06);
      vec2 dir = vec2(cos(a), sin(a));
      vec2 lp = rot2(p, -a);
      vec2 ell = vec2((lp.x - 0.50) / 0.44, lp.y / 0.33);
      float d = (length(ell) - 1.0) * 0.32;
      if (d < dMin) {
        if (dMin < 0.08) overlapAO = 0.86;
        dMin = d;
        sunDot = dot(dir, sunXY);
      }
    }
    dMin = min(dMin, length(p) - 0.24);
    detail = 1.0 - smoothstep(0.10, 0.24, length(p));
    return vec4(dMin, detail, sunDot, overlapAO);
  }

  // 4: Golden Dandelion Bloom / Fluffy Seed Puff — dense 14-rayed flower head
  float rLen = length(p);
  float ang = atan(p.y, p.x) - vAngle;
  float rays = 0.78 + 0.22 * cos(ang * 14.0) + 0.08 * cos(ang * 28.0 + vRand * 6.0);
  dMin = rLen - rays;
  sunDot = dot(normalize(p + vec2(0.001)), sunXY);
  detail = (1.0 - smoothstep(0.18, 0.52, rLen)) * 0.65;
  overlapAO = mix(0.84, 1.0, smoothstep(0.15, 0.75, rLen));
  return vec4(dMin, detail, sunDot, overlapAO);
}

void main() {
  int kind = int(round(vKind));
  int species = int(round(vSpecies));

  vec4 shape = evalPlantShape(vLocal, kind, species);
  float dMin = shape.x;
  float detail = shape.y;
  float sunDot = shape.z;
  float overlapAO = shape.w;

  if (vIsShadow > 0.5) {
    float penumbra = uStyle == 1 ? 0.26 : (uStyle == 2 ? 0.14 : 0.18);
    float shMask = 1.0 - smoothstep(-0.04, penumbra, dMin);
    if (shMask < 0.01) discard;
    float a = vColor.a * shMask;
    outColor = vec4(vColor.rgb * a, a);
    return;
  }

  float fw = max(0.018, fwidth(dMin));
  float mask = 1.0 - smoothstep(-fw, fw, dMin);
  if (mask < 0.01) discard;

  vec3 col = vColor.rgb;

  // Directional sun modeling across leaves & petals + overlap self-shadowing
  float dirLight = uStyle == 2
    ? mix(0.88, 1.16, smoothstep(-0.25, 0.35, sunDot))
    : clamp(0.90 + sunDot * 0.18, 0.76, 1.16);
  float edgeCup = clamp(1.0 + dMin * 0.42, 0.76, 1.08);
  col *= dirLight * overlapAO * edgeCup;

  if (kind == 0) {
    col = mix(col, vAccent, detail * 0.44);
  } else if (kind == 1) {
    float veinStrength = species == 2 ? 0.52 : (uStyle == 0 ? 0.46 : 0.34);
    col = mix(col, vAccent, detail * veinStrength);
  } else {
    col = mix(col, vAccent, detail);
    if (uStyle == 0 || uStyle == 2) {
      float petalLift = clamp(0.92 + length(vLocal) * (uStyle == 2 ? 0.18 : 0.14), 0.88, 1.18);
      col *= petalLift;
    }
  }

  if (uStyle == 1) {
    col *= 1.0 + (sunDot * 0.06);
  } else if (uStyle == 2 && kind == 2) {
    // Crisp anime flower vibrancy lift
    float fl = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(fl), col, 1.16);
  }

  float a = vColor.a * mask;
  outColor = vec4(clamp(col, 0.0, 1.0) * a, a);
}
`;

// =========================================================================
// PASS 5: MODULAR STYLE COMPOSITOR & 5-CHANNEL PBR MAP SUITE
// Split into 4 compact specialized shaders (Raw Color / Stylized / Painterly Oil / PBR)
// so ANGLE/D3D11/Metal/SwiftShader never inline redundant weather loops into one uber-shader!
// =========================================================================

const GLSL_COMPOSITE_COMMON_UNIFORMS = /* glsl */ `
uniform sampler2D uGround;
uniform sampler2D uGrass;
uniform sampler2D uClover;
uniform sampler2D uTerrain;
uniform sampler2D uWeatherNoise;

uniform int uStyle; // 0 = Raw, 1 = Painterly, 2 = Stylized
uniform vec4 uUvRect;
uniform vec4 uSubRegion; // Inner valid sub-rect inside padded chunk FBOs ([0,0,1,1] for full tile)
uniform float uWorkRes;
uniform float uReliefAmt;
uniform bool uTile;
uniform uint uSeed;
uniform vec2 uSunDirXY;

// Weather & Surface uniforms (shared identically across all 3 texture styles + all 5 PBR channels)
uniform float uWetness;
uniform float uRainPuddles;
uniform float uPuddleRipples;
uniform float uDewDrops;
uniform float uFrostSnow;

// Real-time looping animation uniforms
uniform float uAnimPhase;
uniform float uAnimActive;
uniform float uAnimRippleLoop;

uniform int uTileGrid;
uniform bool uShowSeams;
uniform float uCanvasSize;
`;

const GLSL_COMPOSITE_SEAM_HELPER = /* glsl */ `
vec3 applyTileSeamOverlay(vec3 col, vec2 rawUv) {
  if (uTileGrid > 1 && uShowSeams) {
    float g = float(max(1, uTileGrid));
    vec2 px = rawUv * uCanvasSize;
    float cellPx = uCanvasSize / g;
    float lineW = max(1.1, uCanvasSize / 720.0);
    float dashPeriod = max(10.0, uCanvasSize / 90.0);
    float modX = mod(px.x + lineW, cellPx) - lineW;
    float modY = mod(px.y + lineW, cellPx) - lineW;
    bool innerX = px.x > cellPx * 0.5 && px.x < uCanvasSize - cellPx * 0.5;
    bool innerY = px.y > cellPx * 0.5 && px.y < uCanvasSize - cellPx * 0.5;
    bool onV = innerX && abs(modX) < lineW && mod(px.y, dashPeriod) < dashPeriod * 0.5;
    bool onH = innerY && abs(modY) < lineW && mod(px.x, dashPeriod) < dashPeriod * 0.5;
    if (onV || onH) {
      col = mix(col, vec3(0.51, 0.83, 0.45), 0.62);
    }
  }
  return col;
}
`;

// Shared tile-seamless weather physics (Wetness, Puddles, Ice Freezing, Ripples, Dew, Frost/Snow & Glitter)
const GLSL_COMPOSITE_WEATHER_LIB = /* glsl */ `
vec2 wrapWeatherUv(vec2 p) {
  return uTile ? fract(p) : clamp(p, 0.0, 1.0);
}

struct DrySurface {
  float terrR;       // raw terrain heightmap sample
  float dryGroundH;  // baseline terrain ground elevation (when puddles are off)
  float gndMicro;    // bare soil micro grit elevation
  float canopyH;     // physical elevation of grass blades & plants above soil
  float canopyLum;   // luminance cue for dew & hoarfrost
  float canopyAlpha; // foliage coverage alpha
};

struct WeatherField {
  float puddleMask;    // 0..1 open standing water covering submerged surface
  float wetRim;        // 0..1 capillary dampness around shorelines & emergent stalks + global wetness
  float waterDepth;    // 0..1 normalized water column depth over submerged surface
  float waterPlaneH;   // globally level standing water height for current rainPuddles amount
  float solidSurfaceH; // physical height of soil + grass + plants relative to water table
  float rippleHeight;  // subtle physical ripple & wavelet height offset on liquid water (0 when frozen)
  float iceMask;       // 0..1 frozen ice sheet over puddle water (freezes from shallow margins inward)
  float iceFrost;      // 0..1 cloudy trapped-frost marbling inside frozen ice
  float wetFreeze;     // 0..1 freezing transition of surface wetness & dew into icy rime
  float frostMask;     // 0..1 combined hoarfrost + snow blanket coverage
  float snowBlanket;   // 0..1 deep snow blanket (smooths normals & raises height)
  float frostSparkle;  // 0..1 dynamic micro-facet crystalline ice/snow glint
  float sparkleHue;    // 0..1 subtle per-crystal prismatic tint variation
  float dewMask;       // 0..1 morning dew droplet bead
  vec2  dewGrad;       // micro-dome normal tilt for dew droplet
  vec2  rippleGrad;    // radial raindrop ripple + gentle breeze wave gradient on liquid puddles
  float rippleGlint;   // sunlit crest highlight on liquid puddle ripples
};

DrySurface evalDrySurface(vec2 sUv, vec2 wrappedWorld) {
  DrySurface ds;
  vec4 terr = texture(uTerrain, wrappedWorld);
  vec3 gnd = texture(uGround, sUv).rgb;
  vec4 grass = texture(uGrass, sUv);
  vec4 plant = texture(uClover, sUv);

  ds.terrR = terr.r;
  float gndLum = dot(gnd, vec3(0.299, 0.587, 0.114));
  ds.gndMicro = gndLum * 0.12;
  float terrWeight = clamp(0.32 + uReliefAmt * 0.68, 0.32, 1.0);
  ds.dryGroundH = mix(0.20, terr.r * 0.64 + 0.03, terrWeight);

  float grassLum = grass.a > 0.01 ? dot(grass.rgb / grass.a, vec3(0.299, 0.587, 0.114)) : 0.0;
  float plantLum = plant.a > 0.01 ? dot(plant.rgb / plant.a, vec3(0.299, 0.587, 0.114)) : 0.0;
  ds.canopyLum = max(grassLum * grass.a, plantLum * plant.a);
  ds.canopyAlpha = max(grass.a, plant.a);

  float cH = 0.0;
  if (grass.a > 0.01) {
    float isBlade = smoothstep(0.04, 0.14, grassLum);
    float bladeH = (0.12 + smoothstep(0.06, 0.62, grassLum) * 0.36) * isBlade;
    cH = mix(cH, bladeH, clamp(grass.a * isBlade, 0.0, 1.0));
  }

  if (plant.a > 0.01) {
    float isPlant = smoothstep(0.05, 0.16, plantLum);
    float plantH = max(cH, 0.26 + smoothstep(0.10, 0.78, plantLum) * 0.28);
    cH = mix(cH, plantH, clamp(plant.a * isPlant, 0.0, 1.0));
  }

  ds.canopyH = cH;
  return ds;
}

// Lightweight height/mask weather evaluator (ZERO 3x3 loops — safe for PBR neighbor taps!)
WeatherField evalWeatherHeightOnly(vec2 wrappedWorld, DrySurface ds) {
  WeatherField wf;
  wf.puddleMask = 0.0;
  wf.wetRim = uWetness;
  wf.waterDepth = 0.0;
  wf.waterPlaneH = 0.0;
  wf.solidSurfaceH = ds.dryGroundH + ds.gndMicro + ds.canopyH;
  wf.rippleHeight = 0.0;
  wf.iceMask = 0.0;
  wf.iceFrost = 0.0;
  wf.wetFreeze = smoothstep(0.14, 0.62, uFrostSnow);
  wf.frostMask = 0.0;
  wf.snowBlanket = 0.0;
  wf.frostSparkle = 0.0;
  wf.sparkleHue = 0.5;
  wf.dewMask = 0.0;
  wf.dewGrad = vec2(0.0);
  wf.rippleGrad = vec2(0.0);
  wf.rippleGlint = 0.0;

  if (uWetness <= 0.002 && uRainPuddles <= 0.002 && uDewDrops <= 0.002 && uFrostSnow <= 0.002) {
    return wf;
  }

  vec4 wNoise = (uRainPuddles > 0.002 || uFrostSnow > 0.002)
    ? texture(uWeatherNoise, wrappedWorld)
    : vec4(0.5);

  // 1. Rain Puddles: globally level water plane in terrain basins with physical grass emergence
  //    + progressive freezing from shallow edges inward as Frost & Snow increases
  if (uRainPuddles > 0.002) {
    float basinA = wNoise.r;
    float basinB = wNoise.g;
    float terrBlend = clamp(0.35 + uReliefAmt * 0.55, 0.35, 0.86);
    float basinH = mix(basinA, ds.terrR, terrBlend) * 0.84 + basinB * 0.16;

    float waterLevel = mix(0.18, 0.82, pow(uRainPuddles, 0.82));
    float basinDepth = waterLevel - basinH;

    float waterPlaneH = clamp(0.08 + waterLevel * 0.56, 0.12, 0.64);
    float basinGroundH = 0.06 + basinH * 0.58;
    float shoreConform = smoothstep(-0.16, 0.0, basinDepth);
    float groundMacro = mix(ds.dryGroundH, basinGroundH, shoreConform);

    float depthSlope = mix(1.45, 2.35, smoothstep(0.35, 1.0, uRainPuddles));
    float soilBedH = basinDepth > 0.0
      ? (waterPlaneH - basinDepth * depthSlope)
      : groundMacro;

    float submergeWeight = smoothstep(0.0, 0.14, basinDepth);
    float effectiveCanopyH = ds.canopyH * mix(1.0, 0.86, submergeWeight);
    float solidSurfaceH = soilBedH + ds.gndMicro * mix(1.0, 0.55, submergeWeight) + effectiveCanopyH;

    float submergence = waterPlaneH - solidSurfaceH;
    float inBasin = smoothstep(0.0, 0.016, basinDepth);
    float underWater = smoothstep(-0.014, 0.026, submergence);
    wf.puddleMask = clamp(inBasin * underWater, 0.0, 1.0);
    wf.waterDepth = clamp(max(0.0, submergence) / 0.28, 0.0, 1.0) * wf.puddleMask;
    wf.waterPlaneH = waterPlaneH;
    wf.solidSurfaceH = solidSurfaceH;

    float shoreCapillary = smoothstep(-0.09, 0.02, basinDepth);
    float stalkWick = inBasin * (1.0 - smoothstep(0.0, 0.14, -submergence));
    wf.wetRim = clamp(max(uWetness, max(shoreCapillary, stalkWick) * (0.68 + uRainPuddles * 0.32)), 0.0, 1.0);

    if (uFrostSnow > 0.002 && wf.puddleMask > 0.005) {
      float shoreFreeze = 1.0 - smoothstep(0.0, 0.86, wf.waterDepth);
      float freezeNoise = mix(wNoise.b, wNoise.g, 0.52);
      float freezeField = shoreFreeze * 0.46 + freezeNoise * 0.36 + (1.0 - wf.puddleMask) * 0.18;
      float freezeThresh = mix(1.08, -0.14, smoothstep(0.05, 0.82, uFrostSnow));
      float iceCover = smoothstep(freezeThresh - 0.13, freezeThresh + 0.13, freezeField) * smoothstep(0.04, 0.24, uFrostSnow);
      iceCover = max(iceCover, smoothstep(0.68, 0.90, uFrostSnow));
      wf.iceMask = clamp(wf.puddleMask * iceCover, 0.0, 1.0);
      wf.iceFrost = wNoise.a * wf.iceMask;
    }
  }

  // 2. Frost & Snow: Stage 1 hoarfrost rime on upper blade tips -> Stage 2 sculpted snow blanket
  if (uFrostSnow > 0.002) {
    float drift = wNoise.b;
    float fineDrift = wNoise.a;

    float tipCue = smoothstep(0.14, 0.56, ds.canopyLum + (ds.terrR - 0.45) * 0.28 + (fineDrift - 0.5) * 0.24);
    float rime = tipCue * smoothstep(0.0, 0.46, uFrostSnow) * (0.68 + drift * 0.32);

    float snowField = drift * 0.48 + ds.terrR * 0.24 + fineDrift * 0.16 + ds.canopyLum * 0.26;
    float blanketThresh = mix(1.06, -0.08, smoothstep(0.24, 1.0, uFrostSnow));
    float blanket = smoothstep(blanketThresh - 0.12, blanketThresh + 0.12, snowField) * smoothstep(0.22, 0.85, uFrostSnow);

    float snowSupport = 1.0 - wf.puddleMask * (1.0 - wf.iceMask * smoothstep(0.36, 0.80, uFrostSnow));
    wf.snowBlanket = clamp(blanket * snowSupport, 0.0, 1.0);
    wf.frostMask = clamp(max(rime * 0.84 * snowSupport, wf.snowBlanket), 0.0, 1.0);
  }

  return wf;
}

// Tile-seamless periodic cellular raindrop ripples on standing water
vec4 evalRainRipples(vec2 worldUv) {
  if (uPuddleRipples <= 0.005) return vec4(0.0);
  const float GRID = 9.0;
  vec2 gp = worldUv * GRID;
  vec2 baseCell = floor(gp);
  vec2 grad = vec2(0.0);
  float crest = 0.0;
  float waveH = 0.0;

  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      vec2 cell = baseCell + vec2(float(dx), float(dy));
      vec2 wCell = uTile ? mod(cell, GRID) : abs(cell);
      uint cid = uint(wCell.x) * 374761393u + uint(wCell.y) * 668265263u + (uSeed + 5231u) * 2246822519u;
      uint h0 = pcgHash(cid);
      uint h1 = pcgHash(h0 + 19u);
      uint h2 = pcgHash(h0 + 47u);
      uint h3 = pcgHash(h0 + 83u);

      if (hashToFloat(h2) > 0.68) continue;

      vec2 center = cell + vec2(0.18 + hashToFloat(h0) * 0.64, 0.18 + hashToFloat(h1) * 0.64);
      vec2 delta = gp - center;
      float ringRad = 0.22 + hashToFloat(h3) * 0.58;
      float lifeFade = 1.0;
      float phaseShift = 0.0;
      if (uAnimActive > 0.5 && uAnimRippleLoop > 0.005) {
        float cycles = max(1.0, floor(0.5 + uAnimRippleLoop * 2.0));
        float age = fract(hashToFloat(h3) + uAnimPhase * cycles);
        ringRad = 0.12 + age * 0.72;
        lifeFade = smoothstep(0.0, 0.14, age) * (1.0 - smoothstep(0.62, 1.0, age));
        phaseShift = age * 12.5663706;
      }
      float d2 = dot(delta, delta);
      if (d2 <= 0.000004 || d2 >= ringRad * ringRad || lifeFade <= 0.005) continue;
      float d = sqrt(d2);
      float normD = d / ringRad;
      float env = sin(normD * 3.14159265) * (1.0 - normD) * smoothstep(0.04, 0.22, normD) * lifeFade;
      float phase = (d - ringRad * 0.35) * 28.0 - phaseShift;
      float slope = cos(phase) * env;
      float disp = sin(phase) * env;
      vec2 radDir = delta / d;
      grad += radDir * slope;
      crest += max(0.0, disp);
      waveH += disp;
    }
  }
  return vec4(
    grad * uPuddleRipples,
    clamp(crest * uPuddleRipples, 0.0, 1.0),
    clamp(waveH * uPuddleRipples, -1.0, 1.0)
  );
}

// Tile-seamless periodic morning dew droplets beaded on upper blades & leaves
vec3 evalDewBead(vec2 worldUv, float canopyMask) {
  if (uDewDrops <= 0.005 || canopyMask < 0.08) return vec3(0.0);
  float grid = uStyle == 1 ? 26.0 : (uStyle == 2 ? 32.0 : 48.0);
  vec2 gp = worldUv * grid;
  vec2 cell = floor(gp);
  vec2 wCell = uTile ? mod(cell, grid) : abs(cell);
  uint h0 = pcgHash(uint(wCell.x) * 374761393u + uint(wCell.y) * 668265263u + (uSeed + 6199u) * 2246822519u);
  uint h1 = pcgHash(h0 + 13u);
  uint h2 = pcgHash(h0 + 37u);
  uint h3 = pcgHash(h0 + 71u);

  float spawnProb = uDewDrops * 0.58 * canopyMask;
  if (hashToFloat(h2) > spawnProb) return vec3(0.0);

  vec2 center = vec2(0.24 + hashToFloat(h0) * 0.52, 0.24 + hashToFloat(h1) * 0.52);
  vec2 local = fract(gp) - center;
  float rad = 0.14 + hashToFloat(h3) * 0.14;
  float dist = length(local);
  if (dist >= rad) return vec3(0.0);

  float bead = 1.0 - smoothstep(rad * 0.55, rad, dist);
  vec2 domeGrad = (local / max(rad, 0.001)) * bead;
  return vec3(domeGrad, bead);
}

// Dynamic multi-scale micro-facet ice/snow crystal glitter (responds to sun angle & loops seamlessly during animation)
vec2 evalDynamicSnowGlitter(vec2 wrappedWorld, float coverMask, vec2 sunDirXY) {
  if (coverMask <= 0.01) return vec2(0.0);
  vec2 sunN = normalize(sunDirXY + vec2(0.0001));
  vec3 sunV = normalize(vec3(sunN, 0.62));
  float animRad = uAnimActive > 0.5 ? (uAnimPhase * 6.2831853) : 0.0;

  float totalGlint = 0.0;
  float hueAcc = 0.5;

  // Layer 1: Primary sunlit crystal facets
  const float gridA = 148.0;
  vec2 cellA = floor(wrappedWorld * gridA);
  if (uTile) cellA = mod(cellA, gridA);
  uint hA0 = pcgHash(uint(cellA.x) * 374761393u + uint(cellA.y) * 668265263u + (uSeed + 4517u) * 2246822519u);
  if (hashToFloat(hA0) > 0.64) {
    float ang = hashToFloat(pcgHash(hA0 + 17u)) * 6.2831853;
    float tilt = 0.14 + hashToFloat(pcgHash(hA0 + 37u)) * 0.68;
    float cPhase = hashToFloat(pcgHash(hA0 + 61u)) * 6.2831853;
    float prism = hashToFloat(pcgHash(hA0 + 89u));
    vec3 facetN = normalize(vec3(cos(ang) * tilt, sin(ang) * tilt, 1.0));
    vec2 driftH = uAnimActive > 0.5
      ? vec2(cos(animRad + cPhase), sin(animRad + cPhase)) * 0.28
      : vec2(0.0);
    vec3 H = normalize(sunV + vec3(driftH, 1.0));
    float spec = pow(max(0.0, dot(facetN, H)), 30.0);
    totalGlint += spec * 1.15;
    hueAcc = prism;
  }

  // Layer 2: Ultra-fine pinpoint diamond dust facets
  {
    const float gridB = 264.0;
    vec2 cellB = floor(wrappedWorld * gridB);
    if (uTile) cellB = mod(cellB, gridB);
    uint hB0 = pcgHash(uint(cellB.x) * 668265263u + uint(cellB.y) * 374761393u + (uSeed + 5107u) * 2246822519u);
    if (hashToFloat(hB0) > 0.68) {
      float ang = hashToFloat(pcgHash(hB0 + 19u)) * 6.2831853;
      float tilt = 0.12 + hashToFloat(pcgHash(hB0 + 43u)) * 0.74;
      float cPhase = hashToFloat(pcgHash(hB0 + 73u)) * 6.2831853;
      float prism = hashToFloat(pcgHash(hB0 + 97u));
      vec3 facetN = normalize(vec3(cos(ang) * tilt, sin(ang) * tilt, 1.0));
      vec2 driftH = uAnimActive > 0.5
        ? vec2(cos(animRad * 2.0 + cPhase), sin(animRad * 2.0 + cPhase)) * 0.32
        : vec2(0.0);
      vec3 H = normalize(sunV + vec3(driftH, 1.0));
      float spec = pow(max(0.0, dot(facetN, H)), 38.0);
      if (spec > totalGlint * 0.5) hueAcc = prism;
      totalGlint += spec * 0.95;
    }
  }

  return vec2(clamp(totalGlint * coverMask, 0.0, 1.35), hueAcc);
}

// Full weather evaluator (called ONCE per pixel in each compositor shader!)
WeatherField evalWeatherFull(vec2 wrappedWorld, DrySurface ds) {
  WeatherField wf = evalWeatherHeightOnly(wrappedWorld, ds);
  if (uWetness <= 0.002 && uRainPuddles <= 0.002 && uDewDrops <= 0.002 && uFrostSnow <= 0.002) {
    return wf;
  }

  // Liquid raindrop ripples & gentle capillary breeze wavelets (zero when frozen)
  float liquidFrac = clamp(1.0 - wf.iceMask, 0.0, 1.0);
  if (wf.puddleMask > 0.005 && liquidFrac > 0.01 && uPuddleRipples > 0.005) {
    vec4 rip = evalRainRipples(wrappedWorld);
    float wavePhase = uAnimActive > 0.5 ? (uAnimPhase * 6.2831853) : 0.0;
    float p1 = dot(wrappedWorld, vec2(18.0, 12.0)) * 6.2831853 + wavePhase;
    float p2 = dot(wrappedWorld, vec2(-10.0, 22.0)) * 6.2831853 - wavePhase;
    float w1 = sin(p1) * 0.08;
    float w2 = cos(p2) * 0.06;
    vec2 breezeGrad = (
      vec2(18.0, 12.0) * cos(p1) * 0.0042 -
      vec2(-10.0, 22.0) * sin(p2) * 0.0032
    ) * uPuddleRipples;

    wf.rippleGrad = (rip.xy + breezeGrad) * wf.puddleMask * liquidFrac;
    wf.rippleGlint = rip.z * wf.puddleMask * liquidFrac;
    wf.rippleHeight = clamp(rip.w + (w1 + w2) * 0.25 * uPuddleRipples, -1.0, 1.0) * 0.0065 * wf.puddleMask * liquidFrac;
  }

  // Morning dew beads on upper blades & leaves
  if (uDewDrops > 0.002 && wf.puddleMask < 0.35) {
    float upperCanopy = smoothstep(0.12, 0.42, ds.canopyLum) * smoothstep(0.25, 0.75, ds.canopyAlpha);
    vec3 dew = evalDewBead(wrappedWorld, upperCanopy);
    float dryOfPuddle = 1.0 - smoothstep(0.05, 0.35, wf.puddleMask);
    wf.dewMask = dew.z * dryOfPuddle;
    wf.dewGrad = dew.xy * dryOfPuddle;
  }

  // Dynamic micro-facet crystal glitter across snow, hoarfrost & frosted ice sheets
  if (uFrostSnow > 0.002) {
    float glitterCover = clamp(max(wf.frostMask, wf.iceMask * (0.35 + wf.iceFrost * 0.45)), 0.0, 1.0);
    vec2 sp = evalDynamicSnowGlitter(wrappedWorld, glitterCover, uSunDirXY);
    wf.frostSparkle = sp.x;
    wf.sparkleHue = sp.y;
  }

  return wf;
}
`;

// Shared Color Grading + Weather Shading (used by Raw Color, Stylized, and Painterly Oil shaders)
const GLSL_COMPOSITE_COLOR_BASE = /* glsl */ `
uniform float uHueShift;
uniform float uSaturation;
uniform float uBrightness;
uniform float uTipClamp;
uniform float uMacroShade;
uniform float uWindRad;
uniform float uAnimCloudDrift;

mat3 buildHueMat(float deg) {
  float rad = deg * 0.01745329252;
  float cosA = cos(rad);
  float sinA = sin(rad);
  float k = 0.33333333;
  float sq = 0.57735027;
  return mat3(
    cosA + (1.0 - cosA) * k,         k * (1.0 - cosA) + sq * sinA,  k * (1.0 - cosA) - sq * sinA,
    k * (1.0 - cosA) - sq * sinA,    cosA + k * (1.0 - cosA),       k * (1.0 - cosA) + sq * sinA,
    k * (1.0 - cosA) + sq * sinA,    k * (1.0 - cosA) - sq * sinA,  cosA + k * (1.0 - cosA)
  );
}

vec3 rotateHueRGB(vec3 c, float deg) {
  if (abs(deg) < 0.01) return c;
  return buildHueMat(deg) * c;
}

vec3 gradeFoliage(vec3 rgb, mat3 hueMat, bool hasHue) {
  vec3 c = hasHue ? (hueMat * rgb) : rgb;

  if (abs(uSaturation - 1.0) > 0.001) {
    float lum = dot(c, vec3(0.299, 0.587, 0.114));
    c = mix(vec3(lum), c, uSaturation);
  }

  c *= uBrightness;

  float maxLum = (152.0 + uTipClamp * 86.0) / 255.0;
  float curMax = max(c.r, max(c.g, c.b));
  if (curMax > maxLum) {
    c *= maxLum / curMax;
  }

  return clamp(c, vec3(4.0 / 255.0, 6.0 / 255.0, 2.0 / 255.0), vec3(245.0 / 255.0, 248.0 / 255.0, 235.0 / 255.0));
}

vec3 composeBasePixel(vec2 uv, mat3 hueMat, bool hasHue) {
  vec3 col = texture(uGround, uv).rgb;

  vec4 grass = texture(uGrass, uv);
  if (grass.a > 0.0005) {
    vec3 gRgb = grass.rgb / grass.a;
    float luma = dot(gRgb, vec3(0.299, 0.587, 0.114));
    vec3 graded = gradeFoliage(gRgb, hueMat, hasHue);
    vec3 finalGrass = mix(gRgb, graded, smoothstep(0.025, 0.08, luma));
    col = mix(col, finalGrass, clamp(grass.a, 0.0, 1.0));
  }

  vec4 clover = texture(uClover, uv);
  if (clover.a > 0.0005) {
    vec3 cRgb = clover.rgb / clover.a;
    float cLuma = dot(cRgb, vec3(0.299, 0.587, 0.114));
    vec3 gradedC = gradeFoliage(cRgb, hueMat, hasHue);
    vec3 finalPlant = mix(cRgb, gradedC, smoothstep(0.025, 0.08, cLuma));
    col = mix(col, finalPlant, clamp(clover.a, 0.0, 1.0));
  }

  return clamp(col, 0.0, 1.0);
}

vec3 applyMacroShade(vec3 col, vec2 uv) {
  float effCloud = uMacroShade;
  vec2 driftOffset = vec2(0.0);
  if (uAnimActive > 0.5 && uAnimCloudDrift > 0.005) {
    effCloud = max(effCloud, uAnimCloudDrift * 0.55);
    vec2 wDir = vec2(cos(uWindRad), sin(uWindRad));
    vec2 stepVec = uTile ? vec2(floor(wDir.x + 0.5), floor(wDir.y + 0.5)) : wDir;
    if (uTile && dot(stepVec, stepVec) < 0.5) {
      stepVec = abs(wDir.x) >= abs(wDir.y)
        ? vec2(wDir.x >= 0.0 ? 1.0 : -1.0, 0.0)
        : vec2(0.0, wDir.y >= 0.0 ? 1.0 : -1.0);
    }
    driftOffset = -stepVec * uAnimPhase;
  }
  if (effCloud > 0.001) {
    vec2 worldUv = uUvRect.xy + uv * uUvRect.zw + driftOffset;
    if (uTile) worldUv = fract(worldUv);
    float cloud = fbm2(worldUv + vec2(0.37, 0.19), 3.0, 2, uTile, uSeed + 503u);
    col *= 1.0 - effCloud * 0.50 * (1.0 - cloud);
  }
  return clamp(col, 0.0, 1.0);
}

vec3 applyWeatherToColor(vec3 col, vec2 sUv, bool isLowLod) {
  if (uWetness <= 0.002 && uRainPuddles <= 0.002 && uDewDrops <= 0.002 && uFrostSnow <= 0.002) {
    return col;
  }

  vec2 wrappedWorld = wrapWeatherUv(uUvRect.xy + sUv * uUvRect.zw);
  DrySurface ds = evalDrySurface(sUv, wrappedWorld);
  WeatherField wf = evalWeatherFull(wrappedWorld, ds);

  // 1. Porous surface darkening & lush chroma deepening when wet (transitions to cool icy glaze when freezing)
  if (wf.wetRim > 0.005) {
    float luma = dot(col, vec3(0.299, 0.587, 0.114));
    vec3 saturated = mix(vec3(luma), col, 1.0 + wf.wetRim * 0.22 * (1.0 - wf.wetFreeze * 0.65));
    float darken = 1.0 - wf.wetRim * mix(0.30, 0.14, wf.wetFreeze);
    vec3 wetCol = saturated * darken;
    col = mix(wetCol, wetCol * vec3(0.86, 0.94, 1.06) + vec3(0.05, 0.08, 0.11), wf.wetRim * wf.wetFreeze * 0.52);
  }

  // 2. Rain Puddles & Frozen Ice
  if (wf.puddleMask > 0.005) {
    vec2 sunN = normalize(uSunDirXY + vec2(0.0001));
    float brightClamp = clamp(uBrightness, 0.24, 1.35);
    float liquidFrac = clamp(1.0 - wf.iceMask, 0.0, 1.0);

    vec3 underCol = col;
    if (!isLowLod && liquidFrac > 0.02 && length(wf.rippleGrad) > 0.002) {
      float refUvScale = 1.0 / max(0.1, uUvRect.z);
      vec2 refOff = wf.rippleGrad * (0.0022 + wf.waterDepth * 0.0045) * refUvScale;
      vec2 refractedUv = (uTile && uUvRect.z > 0.999)
        ? fract(sUv + refOff)
        : clamp(sUv + refOff, 0.0, 1.0);
      vec3 gndRef = texture(uGround, refractedUv).rgb;
      vec4 grRef = texture(uGrass, refractedUv);
      vec3 rawRef = mix(gndRef, grRef.rgb / max(0.01, grRef.a), clamp(grRef.a, 0.0, 1.0));
      float rLuma = dot(rawRef, vec3(0.299, 0.587, 0.114));
      rawRef = mix(vec3(rLuma), rawRef, 1.22) * 0.70;
      underCol = mix(col, rawRef, clamp(0.42 * wf.puddleMask * liquidFrac, 0.0, 0.42));
    }

    float opticalDepth = wf.waterDepth * 1.15 + 0.08;
    vec3 beerTrans = exp(-vec3(2.85, 1.85, 2.25) * opticalDepth);
    vec3 deepPondCol = vec3(0.024, 0.048, 0.044) * brightClamp * (1.0 - uMacroShade * 0.22);

    float caustic = 0.0;
    if (!isLowLod && liquidFrac > 0.02 && wf.waterDepth < 0.75) {
      float cPhase = uAnimActive > 0.5 ? (uAnimPhase * 6.2831853) : 0.0;
      float c1 = sin(dot(wrappedWorld, vec2(22.0, 14.0)) * 6.2831853 + cPhase + wf.rippleGrad.x * 4.0);
      float c2 = sin(dot(wrappedWorld, vec2(-16.0, 26.0)) * 6.2831853 - cPhase + wf.rippleGrad.y * 4.0);
      caustic = pow(clamp((c1 * c2) * 0.5 + 0.5, 0.0, 1.0), 4.0)
        * (1.0 - smoothstep(0.18, 0.72, wf.waterDepth))
        * (0.14 + uPuddleRipples * 0.20)
        * (1.0 - uMacroShade * 0.55)
        * liquidFrac;
    }

    vec3 submerged = mix(
      deepPondCol,
      underCol * (0.74 + caustic * 0.55) * beerTrans,
      clamp(beerTrans.g * 0.92 + 0.06, 0.08, 0.96)
    );

    float meniscus = smoothstep(0.0, 0.14, wf.puddleMask) * (1.0 - smoothstep(0.14, 0.44, wf.puddleMask));
    submerged *= (1.0 - meniscus * 0.28 * liquidFrac);

    vec2 reflUv = wrapWeatherUv(wrappedWorld + wf.rippleGrad * 0.024);
    vec4 wRefl = texture(uWeatherNoise, reflUv);
    float skyCloud = clamp(mix(wRefl.b, wRefl.a, 0.32), 0.0, 1.0);
    float sunSlope = clamp(dot(wf.rippleGrad, sunN) * 0.85 + 0.32, 0.0, 1.0);

    vec3 skyZenith = vec3(0.24, 0.38, 0.52);
    vec3 skyCloudCol = vec3(0.74, 0.82, 0.88);
    vec3 skySunHorizon = vec3(0.95, 0.89, 0.76);
    vec3 skyRefl = mix(skyZenith, skyCloudCol, smoothstep(0.28, 0.76, skyCloud));
    skyRefl = mix(skyRefl, skySunHorizon, sunSlope * 0.28 * (1.0 - uMacroShade * 0.45));
    skyRefl *= clamp(brightClamp * 0.94, 0.22, 1.32) * (1.0 - uMacroShade * 0.34);

    float rippleTilt = clamp(length(wf.rippleGrad) * 0.38, 0.0, 0.28);
    float reflStrength = clamp(0.20 + smoothstep(0.0, 0.68, wf.waterDepth) * 0.44 + rippleTilt, 0.18, 0.72);
    vec3 puddleCol = mix(submerged, skyRefl, reflStrength);

    float sunAlign = max(0.0, dot(wf.rippleGrad, sunN));
    float broadSheen = sunAlign * 0.42 + wf.rippleGlint * 0.20;
    float sharpSparkle = pow(clamp(sunAlign * 1.45, 0.0, 1.0), 4.0) * 0.75 + pow(wf.rippleGlint, 2.2) * 0.35;
    vec3 glintCol = mix(vec3(0.84, 0.92, 0.98), vec3(1.0, 0.96, 0.86), 0.55);
    puddleCol += glintCol * (broadSheen * 0.36 + sharpSparkle * 0.52) * clamp(uBrightness, 0.28, 1.25) * (1.0 - uMacroShade * 0.45) * liquidFrac;
    puddleCol += vec3(0.78, 0.86, 0.92) * meniscus * 0.055 * brightClamp * liquidFrac;

    if (wf.iceMask > 0.005) {
      vec3 iceDeepTint = vec3(0.22, 0.38, 0.48) * brightClamp * (1.0 - uMacroShade * 0.25);
      vec3 iceMilky = vec3(0.66, 0.78, 0.87) * brightClamp * (1.0 - uMacroShade * 0.22);
      vec3 iceSkyRefl = mix(vec3(0.46, 0.62, 0.76), vec3(0.84, 0.91, 0.96), smoothstep(0.25, 0.78, skyCloud))
        * clamp(brightClamp * 0.92, 0.26, 1.25) * (1.0 - uMacroShade * 0.30);

      float iceOpacity = clamp(0.32 + wf.iceMask * 0.30 + wf.iceFrost * 0.28 + (1.0 - wf.waterDepth) * 0.14, 0.28, 0.88);
      vec3 iceBody = mix(submerged * vec3(0.72, 0.86, 0.98) + iceDeepTint * 0.28, iceMilky, clamp(iceOpacity * 0.72, 0.22, 0.80));
      vec3 iceCol = mix(iceBody, iceSkyRefl, clamp(0.26 + (1.0 - wf.iceFrost) * 0.26, 0.18, 0.52));

      iceCol = mix(iceCol, vec3(0.86, 0.92, 0.97) * clamp(uBrightness, 0.38, 1.18), meniscus * 0.52 * wf.iceMask);

      vec3 iceSparkCol = mix(vec3(0.80, 0.93, 1.0), vec3(1.0, 0.98, 0.94), wf.sparkleHue);
      iceCol += iceSparkCol * wf.frostSparkle * 0.34 * wf.iceMask * clamp(uBrightness, 0.35, 1.28) * (1.0 - uMacroShade * 0.50);

      puddleCol = mix(puddleCol, iceCol, wf.iceMask);
    }

    col = mix(col, puddleCol, wf.puddleMask);
  }

  // 3. Morning Dew micro-droplets (freeze into crisp frost pearls under Frost & Snow)
  if (wf.dewMask > 0.01) {
    vec2 sunN = normalize(uSunDirXY + vec2(0.0001));
    float spec = pow(clamp(dot(normalize(wf.dewGrad + vec2(0.0001)), sunN) * 0.5 + 0.5, 0.0, 1.0), 4.0);
    vec3 liquidDewCol = mix(col * 0.88 + vec3(0.10, 0.15, 0.16), vec3(0.95, 0.99, 1.0), 0.35 + spec * 0.65);
    vec3 frozenDewCol = mix(vec3(0.76, 0.87, 0.96), vec3(0.98, 1.0, 1.0), 0.45 + spec * 0.55) * clamp(uBrightness, 0.40, 1.20);
    vec3 dewCol = mix(liquidDewCol, frozenDewCol, wf.wetFreeze);
    col = mix(col, dewCol, wf.dewMask * (0.55 + spec * 0.45));
  }

  // 4. Frost & Snow accumulation + dynamic micro-facet diamond glitter
  if (wf.frostMask > 0.005) {
    vec4 terr = texture(uTerrain, wrappedWorld);
    vec2 terrN = terr.gb * 2.0 - 1.0;
    float sunCatch = clamp(dot(terrN, normalize(uSunDirXY + vec2(0.0001))) * 0.65 + 0.55, 0.0, 1.0);
    float shadeLight = clamp(sunCatch * (1.0 - uMacroShade * 0.35), 0.0, 1.0);
    vec3 shadowSnow = vec3(0.64, 0.75, 0.88) * clamp(uBrightness, 0.35, 1.25);
    vec3 litSnow = vec3(0.94, 0.97, 0.99) * clamp(uBrightness, 0.40, 1.18);
    vec3 snowCol = mix(shadowSnow, litSnow, shadeLight);

    vec3 prismTint = mix(vec3(0.76, 0.92, 1.0), vec3(1.0, 0.97, 0.90), wf.sparkleHue);
    float glintBoost = (0.35 + 0.65 * shadeLight) * clamp(uBrightness, 0.35, 1.30);
    snowCol += prismTint * wf.frostSparkle * 0.56 * glintBoost;

    float blendAmt = clamp(wf.frostMask * mix(0.76, 0.97, wf.snowBlanket), 0.0, 0.98);
    col = mix(col, snowCol, blendAmt);
  }

  return clamp(col, 0.0, 1.0);
}
`;

// -------------------------------------------------------------------------
// PASS 5A: RAW COLOR COMPOSITOR (Startup default — compact & <5ms compile!)
// -------------------------------------------------------------------------
const COMPOSITE_COLOR_STD_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 outColor;

${GLSL_COMPOSITE_COMMON_UNIFORMS}
${GLSL_NOISE_LIB}
${GLSL_COMPOSITE_WEATHER_LIB}
${GLSL_COMPOSITE_COLOR_BASE}
${GLSL_COMPOSITE_SEAM_HELPER}

void main() {
  float g = float(max(1, uTileGrid));
  vec2 uv = uTileGrid > 1 ? fract(vUv * g) : (uSubRegion.xy + vUv * uSubRegion.zw);
  bool hasHue = abs(uHueShift) >= 0.01;
  mat3 hueMat = hasHue ? buildHueMat(uHueShift) : mat3(1.0);

  vec3 col = applyMacroShade(composeBasePixel(uv, hueMat, hasHue), uv);
  col = applyWeatherToColor(col, uv, false);
  col = applyTileSeamOverlay(col, vUv);
  outColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

// -------------------------------------------------------------------------
// PASS 5B: STYLIZED CARTOON / ANIME COMPOSITOR (Lazily compiled on Stylized use)
// Edge-preserving clump simplification, cel tone bands, anime hue-shifted color ramp,
// 5 art directions (Anime Meadow / Cel Cartoon / Ghibli Lush / Comic Ink / Pastel Art),
// sunlit rim & cel specular pop, and clean depth/luma-aware tinted ink contours.
// -------------------------------------------------------------------------
const COMPOSITE_COLOR_STYLIZED_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 outColor;

${GLSL_COMPOSITE_COMMON_UNIFORMS}
uniform int uStylizedLook;          // 0=Anime Meadow, 1=Cel Cartoon, 2=Ghibli Lush, 3=Comic Ink, 4=Pastel Art
uniform float uStylizedBands;       // 2..10 cel steps
uniform float uStylizedBandSoft;    // 0..1 band edge softness
uniform float uStylizedOutline;     // 0..1 ink contour strength
uniform float uStylizedHueShift;    // 0..1 anime cool-shadow / warm-highlight hue shift
uniform float uStylizedSimplify;    // 0..1 edge-preserving clump simplification
uniform float uStylizedRimPop;      // 0..1 sunlit rim & cel specular pop

${GLSL_NOISE_LIB}
${GLSL_COMPOSITE_WEATHER_LIB}
${GLSL_COMPOSITE_COLOR_BASE}
${GLSL_COMPOSITE_SEAM_HELPER}

vec3 sampleStyUv(vec2 uv, vec2 offset, mat3 hueMat, bool hasHue) {
  vec2 p = uv + offset;
  p = (uTile && uUvRect.z > 0.999) ? fract(p) : clamp(p, 0.0, 1.0);
  return composeBasePixel(p, hueMat, hasHue);
}

void main() {
  float g = float(max(1, uTileGrid));
  vec2 uv = uTileGrid > 1 ? fract(vUv * g) : (uSubRegion.xy + vUv * uSubRegion.zw);
  bool hasHue = abs(uHueShift) >= 0.01;
  mat3 hueMat = hasHue ? buildHueMat(uHueShift) : mat3(1.0);

  vec3 raw = composeBasePixel(uv, hueMat, hasHue);

  // UV-space filter step calibrated identically from 16px (supersampled) all the way to 8K chunks
  float uvScale = 1.0 / max(0.1, uUvRect.z);
  float baseStep = (1.0 / 360.0) * uvScale;

  // 1. Edge-preserving 4-quadrant Kuwahara clump simplification (clean graphic anime tufts!)
  vec3 col = raw;
  float effSimplify = clamp(uStylizedSimplify + (uStylizedLook == 1 ? 0.14 : (uStylizedLook == 2 ? 0.10 : 0.0)), 0.0, 1.0);
  if (effSimplify > 0.01) {
    float rad = baseStep * (0.55 + effSimplify * 1.15);
    vec3 nR  = sampleStyUv(uv, vec2( rad,  0.0), hueMat, hasHue);
    vec3 nL  = sampleStyUv(uv, vec2(-rad,  0.0), hueMat, hasHue);
    vec3 nU  = sampleStyUv(uv, vec2( 0.0,  rad), hueMat, hasHue);
    vec3 nD  = sampleStyUv(uv, vec2( 0.0, -rad), hueMat, hasHue);
    vec3 nRU = sampleStyUv(uv, vec2( rad,  rad), hueMat, hasHue);
    vec3 nLU = sampleStyUv(uv, vec2(-rad,  rad), hueMat, hasHue);
    vec3 nRD = sampleStyUv(uv, vec2( rad, -rad), hueMat, hasHue);
    vec3 nLD = sampleStyUv(uv, vec2(-rad, -rad), hueMat, hasHue);

    vec3 c2 = raw * raw;
    vec3 m0 = (raw + nR + nU + nRU) * 0.25;
    vec3 m1 = (raw + nL + nU + nLU) * 0.25;
    vec3 m2 = (raw + nR + nD + nRD) * 0.25;
    vec3 m3 = (raw + nL + nD + nLD) * 0.25;

    vec3 v0 = max(vec3(0.0), (c2 + nR * nR + nU * nU + nRU * nRU) * 0.25 - m0 * m0);
    vec3 v1 = max(vec3(0.0), (c2 + nL * nL + nU * nU + nLU * nLU) * 0.25 - m1 * m1);
    vec3 v2 = max(vec3(0.0), (c2 + nR * nR + nD * nD + nRD * nRD) * 0.25 - m2 * m2);
    vec3 v3 = max(vec3(0.0), (c2 + nL * nL + nD * nD + nLD * nLD) * 0.25 - m3 * m3);

    float s0 = v0.r + v0.g + v0.b + 1e-4;
    float s1 = v1.r + v1.g + v1.b + 1e-4;
    float s2 = v2.r + v2.g + v2.b + 1e-4;
    float s3 = v3.r + v3.g + v3.b + 1e-4;

    float kSharp = uStylizedLook == 1 || uStylizedLook == 3 ? 28.0 : 18.0;
    float w0 = exp(-s0 * kSharp * 16.0);
    float w1 = exp(-s1 * kSharp * 16.0);
    float w2 = exp(-s2 * kSharp * 16.0);
    float w3 = exp(-s3 * kSharp * 16.0);
    vec3 clean = (m0 * w0 + m1 * w1 + m2 * w2 + m3 * w3) / max(1e-5, w0 + w1 + w2 + w3);

    col = mix(raw, clean, clamp(effSimplify * 0.95, 0.0, 0.96));
  }

  // Apply sweeping cloud shadows before cel quantization so shadow bands read like anime films
  col = applyMacroShade(col, uv);

  // 2. Cel Tone Banding (preserves hue vibrancy while stepping luminance cleanly)
  float lum = dot(col, vec3(0.299, 0.587, 0.114));
  float bands = max(2.0, uStylizedBands);
  float soft = clamp(uStylizedBandSoft * 0.46 + (uStylizedLook == 2 ? 0.08 : (uStylizedLook == 1 ? -0.08 : 0.0)), 0.02, 0.48);
  float scaledL = lum * bands;
  float steppedLum = (floor(scaledL) + smoothstep(0.5 - soft, 0.5 + soft, fract(scaledL))) / bands;
  float bandStrength = uStylizedLook == 1 ? 0.92 : (uStylizedLook == 3 ? 0.88 : (uStylizedLook == 2 ? 0.72 : 0.82));
  float targetLum = mix(lum, steppedLum, bandStrength);
  col *= targetLum / max(0.015, lum);
  lum = targetLum;

  // 3. Anime / Cartoon Hue-Shifted Color Ramp (cool teal-indigo shadows -> vivid midtones -> sunlit gold tips)
  if (uStylizedHueShift > 0.01) {
    float rampDeg = (0.44 - lum) * 34.0 * uStylizedHueShift;
    col = rotateHueRGB(col, rampDeg);

    float shAmt = clamp(1.0 - lum * 2.15, 0.0, 1.0) * uStylizedHueShift;
    float hiAmt = clamp((lum - 0.44) * 1.95, 0.0, 1.0) * uStylizedHueShift;
    // Cool luminous shadow bounce + warm sunlit tip glow
    col += vec3(-0.028, 0.018, 0.056) * shAmt;
    col += vec3(0.052, 0.042, -0.024) * hiAmt;

    float cLum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(cLum), col, 1.0 + uStylizedHueShift * 0.24);
  }

  // 4. Art Direction Look Grading
  if (uStylizedLook == 0) {
    // 0: Anime Meadow — crisp Makoto Shinkai / Breath of the Wild emerald vibrancy
    float aLum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(aLum), col, 1.18);
    col = clamp((col - 0.34) * 1.10 + 0.36, 0.0, 1.0);
  } else if (uStylizedLook == 1) {
    // 1: Cel Cartoon — punchy bright saturated graphic shapes
    float cLum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(cLum), col, 1.26);
    col = clamp((col - 0.35) * 1.18 + 0.37, 0.0, 1.0);
  } else if (uStylizedLook == 2) {
    // 2: Ghibli Lush — velvety rich forest-teal lows & golden sunlit meadow warmth
    float ghLo = clamp(1.0 - lum * 2.1, 0.0, 1.0);
    float ghHi = clamp((lum - 0.42) * 1.9, 0.0, 1.0);
    col = mix(col, vec3(col.r * 0.90, col.g * 1.08, col.b * 0.96), 0.34);
    col += vec3(-0.020, 0.024, 0.058) * ghLo;
    col += vec3(0.056, 0.048, -0.018) * ghHi;
  } else if (uStylizedLook == 3) {
    // 3: Comic Ink — graphic high-contrast stylized illustration
    float cmLum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(cmLum), col, 1.12);
    col = clamp((col - 0.36) * 1.24 + 0.36, 0.0, 1.0);
  } else {
    // 4: Pastel Art — airy dreamy storybook mint & butter-cream palette
    float pLum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(pLum), col, 0.88);
    col = mix(col, vec3(0.74, 0.90, 0.78), 0.16);
    col = clamp(col * 0.92 + vec3(0.07, 0.09, 0.08), 0.0, 1.0);
  }

  // 5. Directional Sunlit Rim & Cel Specular Pop + Tinted Ink Contours
  float effOutline = clamp(uStylizedOutline + (uStylizedLook == 3 ? 0.32 : (uStylizedLook == 4 ? -0.18 : 0.0)), 0.0, 1.25);
  if (effOutline > 0.01 || uStylizedRimPop > 0.01) {
    float edgeStep = baseStep * (uStylizedLook == 3 ? 0.92 : 0.78);
    vec3 eL = sampleStyUv(uv, vec2(-edgeStep, 0.0), hueMat, hasHue);
    vec3 eR = sampleStyUv(uv, vec2( edgeStep, 0.0), hueMat, hasHue);
    vec3 eD = sampleStyUv(uv, vec2(0.0, -edgeStep), hueMat, hasHue);
    vec3 eU = sampleStyUv(uv, vec2(0.0,  edgeStep), hueMat, hasHue);

    float lL = dot(eL, vec3(0.299, 0.587, 0.114));
    float lR = dot(eR, vec3(0.299, 0.587, 0.114));
    float lD = dot(eD, vec3(0.299, 0.587, 0.114));
    float lU = dot(eU, vec3(0.299, 0.587, 0.114));
    float lC = dot(raw, vec3(0.299, 0.587, 0.114));

    // Sunlit rim light & crisp anime cel highlight flecks along sun-facing edges
    if (uStylizedRimPop > 0.01) {
      vec2 sunN = normalize(uSunDirXY + vec2(0.0001));
      float dirDiff = (lC - lL) * max(0.0, sunN.x) + (lC - lR) * max(0.0, -sunN.x)
                    + (lC - lD) * max(0.0, sunN.y) + (lC - lU) * max(0.0, -sunN.y);
      float rimEdge = smoothstep(0.045, 0.16, dirDiff) * smoothstep(0.22, 0.55, lum);
      float topSpec = smoothstep(0.56, 0.74, lum) * smoothstep(0.02, 0.10, max(0.0, lC - 0.25 * (lL + lR + lD + lU)));
      vec3 rimCol = uStylizedLook == 4 ? vec3(0.98, 0.99, 0.88) : vec3(0.86, 0.98, 0.54);
      col = mix(col, rimCol, clamp((rimEdge * 0.42 + topSpec * 0.36) * uStylizedRimPop, 0.0, 0.65));
    }

    // Tinted deep-teal / forest ink contours on significant tuft & flower silhouettes
    if (effOutline > 0.01) {
      float gx = lR - lL;
      float gy = lU - lD;
      float grad = length(vec2(gx, gy));
      // Accentuate outer edge on the darker side so lines stay razor-thin and never bloat bright tips
      float maxNeigh = max(max(lL, lR), max(lD, lU));
      float darkSide = smoothstep(0.03, 0.14, maxNeigh - lC);
      float edgeThresh = uStylizedLook == 3 ? 0.085 : 0.115;
      float inkMask = smoothstep(edgeThresh, edgeThresh + 0.14, grad * 0.72 + darkSide * 0.55);
      vec3 inkColor = uStylizedLook == 3
        ? vec3(0.03, 0.08, 0.08)
        : (uStylizedLook == 4 ? vec3(0.16, 0.28, 0.26) : vec3(0.04, 0.14, 0.13));
      col = mix(col, inkColor, clamp(inkMask * effOutline * 0.76, 0.0, 0.88));
    }
  }

  col = applyWeatherToColor(clamp(col, 0.0, 1.0), uv, false);
  col = applyTileSeamOverlay(clamp(col, 0.0, 1.0), vUv);
  outColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

// -------------------------------------------------------------------------
// PASS 5C: PAINTERLY OIL COMPOSITOR (Lazily compiled on Painterly use)
// -------------------------------------------------------------------------
const COMPOSITE_COLOR_OIL_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 outColor;

${GLSL_COMPOSITE_COMMON_UNIFORMS}
uniform int uOilBrushType;
uniform int uOilPaintStyle;
uniform float uOilBrushScale;
uniform float uOilBlend;
uniform float uOilWetness;
uniform float uOilSmudge;
uniform float uOilImpasto;
uniform float uOilToneSteps;

${GLSL_NOISE_LIB}
${GLSL_COMPOSITE_WEATHER_LIB}
${GLSL_COMPOSITE_COLOR_BASE}
${GLSL_COMPOSITE_SEAM_HELPER}

vec3 sampleOilUv(vec2 uv, vec2 offset, mat3 hueMat, bool hasHue) {
  vec2 p = uv + offset;
  p = (uTile && uUvRect.z > 0.999) ? fract(p) : clamp(p, 0.0, 1.0);
  return composeBasePixel(p, hueMat, hasHue);
}

void main() {
  float g = float(max(1, uTileGrid));
  vec2 uv = uTileGrid > 1 ? fract(vUv * g) : (uSubRegion.xy + vUv * uSubRegion.zw);
  bool hasHue = abs(uHueShift) >= 0.01;
  mat3 hueMat = hasHue ? buildHueMat(uHueShift) : mat3(1.0);

  vec3 raw = composeBasePixel(uv, hueMat, hasHue);
  // UV-space brushstroke unit calibrated identically across 16px..8K (including 8K chunks!)
  float uvScale = 1.0 / max(0.1, uUvRect.z);
  float sizeScale = clamp(0.72 + uOilBrushScale * 0.42, 0.75, 2.45);
  float baseUnit = (1.0 / 380.0) * uvScale * sizeScale;

  float effWet = clamp(uOilWetness + (uOilPaintStyle == 1 ? 0.42 : (uOilPaintStyle == 4 ? 0.12 : 0.0)), 0.0, 1.35);
  float effSmudge = clamp(uOilSmudge + (uOilPaintStyle == 1 ? 0.25 : 0.0), 0.0, 1.25);
  float effBlend = clamp(uOilBlend + (uOilPaintStyle == 3 ? 0.14 : (uOilPaintStyle == 1 ? 0.10 : 0.0)), 0.0, 1.0);
  float effImpasto = clamp(uOilImpasto + (uOilPaintStyle == 4 ? 0.48 : (uOilPaintStyle == 1 ? 0.16 : 0.0)), 0.0, 1.45);

  float gradRad = baseUnit * 0.92;
  vec3 cL  = sampleOilUv(uv, vec2(-gradRad, 0.0), hueMat, hasHue);
  vec3 cR  = sampleOilUv(uv, vec2( gradRad, 0.0), hueMat, hasHue);
  vec3 cD  = sampleOilUv(uv, vec2(0.0, -gradRad), hueMat, hasHue);
  vec3 cU  = sampleOilUv(uv, vec2(0.0,  gradRad), hueMat, hasHue);

  float lL = dot(cL, vec3(0.299, 0.587, 0.114));
  float lR = dot(cR, vec3(0.299, 0.587, 0.114));
  float lD = dot(cD, vec3(0.299, 0.587, 0.114));
  float lU = dot(cU, vec3(0.299, 0.587, 0.114));

  float gx = lR - lL;
  float gy = lU - lD;
  float gMag = length(vec2(gx, gy));
  vec2 fallbackDir = vec2(cos(uWindRad), sin(uWindRad));
  vec2 tang = gMag > 0.012 ? normalize(vec2(-gy, gx)) : fallbackDir;
  vec2 norm = vec2(-tang.y, tang.x);

  float aniso = uOilBrushType == 1 ? 1.08 : (uOilBrushType == 2 ? 1.85 : (uOilBrushType == 3 ? 1.75 : (uOilBrushType == 4 ? 1.35 : 1.55)));
  vec2 worldUv = uUvRect.xy + uv * uUvRect.zw;

  vec3 smudged = raw;
  if (effSmudge > 0.01) {
    float swirl = (fbm2(worldUv + vec2(0.23, 0.71), 6.0, 2, uTile, uSeed + 613u) - 0.5) * 1.4;
    float cs = cos(swirl * 0.55);
    float sn = sin(swirl * 0.55);
    vec2 dragDir = vec2(tang.x * cs - tang.y * sn, tang.x * sn + tang.y * cs);
    float dragLen = baseUnit * (1.2 + effSmudge * 3.1);

    vec3 s1 = sampleOilUv(uv, dragDir * (dragLen * 0.35), hueMat, hasHue);
    vec3 s2 = sampleOilUv(uv, dragDir * (dragLen * 0.85), hueMat, hasHue);
    vec3 s3 = sampleOilUv(uv, -dragDir * (dragLen * 0.45), hueMat, hasHue);
    vec3 s4 = sampleOilUv(uv, dragDir * (dragLen * 1.35) + norm * (dragLen * 0.16), hueMat, hasHue);

    vec3 dragMix = raw * 0.34 + s1 * 0.28 + s2 * 0.18 + s3 * 0.11 + s4 * 0.09;
    smudged = mix(raw, dragMix, clamp(effSmudge * 0.92, 0.0, 0.94));
  }

  vec3 col = smudged;
  if (effBlend > 0.01) {
    float kRad = baseUnit * (0.65 + effBlend * 1.35);
    vec2 tStep = tang * (kRad * aniso);
    vec2 nStep = norm * (kRad / sqrt(aniso));

    vec3 aT  = sampleOilUv(uv,  tStep, hueMat, hasHue);
    vec3 aTN = sampleOilUv(uv,  tStep + nStep, hueMat, hasHue);
    vec3 aN  = sampleOilUv(uv,  nStep, hueMat, hasHue);
    vec3 aMT = sampleOilUv(uv, -tStep, hueMat, hasHue);
    vec3 aMN = sampleOilUv(uv, -nStep, hueMat, hasHue);
    vec3 aMTN = sampleOilUv(uv, -tStep + nStep, hueMat, hasHue);
    vec3 aTMN = sampleOilUv(uv,  tStep - nStep, hueMat, hasHue);
    vec3 aMTMN = sampleOilUv(uv, -tStep - nStep, hueMat, hasHue);

    vec3 c0 = smudged;
    vec3 c02 = c0 * c0;

    vec3 m0 = (c0 + aT + aN + aTN) * 0.25;
    vec3 m1 = (c0 + aMT + aN + aMTN) * 0.25;
    vec3 m2 = (c0 + aT + aMN + aTMN) * 0.25;
    vec3 m3 = (c0 + aMT + aMN + aMTMN) * 0.25;

    vec3 v0 = max(vec3(0.0), (c02 + aT * aT + aN * aN + aTN * aTN) * 0.25 - m0 * m0);
    vec3 v1 = max(vec3(0.0), (c02 + aMT * aMT + aN * aN + aMTN * aMTN) * 0.25 - m1 * m1);
    vec3 v2 = max(vec3(0.0), (c02 + aT * aT + aMN * aMN + aTMN * aTMN) * 0.25 - m2 * m2);
    vec3 v3 = max(vec3(0.0), (c02 + aMT * aMT + aMN * aMN + aMTMN * aMTMN) * 0.25 - m3 * m3);

    float sig0 = v0.r + v0.g + v0.b + 1e-4;
    float sig1 = v1.r + v1.g + v1.b + 1e-4;
    float sig2 = v2.r + v2.g + v2.b + 1e-4;
    float sig3 = v3.r + v3.g + v3.b + 1e-4;

    float sharp = mix(14.0, 4.5, clamp(effWet * 0.75, 0.0, 1.0));
    if (uOilBrushType == 2 || uOilBrushType == 4) sharp *= 1.65;

    float w0 = exp(-sig0 * sharp * 18.0);
    float w1 = exp(-sig1 * sharp * 18.0);
    float w2 = exp(-sig2 * sharp * 18.0);
    float w3 = exp(-sig3 * sharp * 18.0);
    float wSum = max(1e-5, w0 + w1 + w2 + w3);
    vec3 kuwahara = (m0 * w0 + m1 * w1 + m2 * w2 + m3 * w3) / wSum;

    col = mix(smudged, kuwahara, clamp(effBlend * 0.94, 0.0, 0.96));
  }

  if (effWet > 0.05) {
    vec3 softPool = (cL + cR + cD + cU) * 0.25;
    float wetMix = clamp(effWet * 0.22, 0.0, 0.30);
    col = mix(col, max(col * 0.92, softPool), wetMix);
    float wLum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(wLum), col, 1.0 + effWet * 0.15);
  }

  col = applyMacroShade(col, uv);

  float lum = dot(col, vec3(0.299, 0.587, 0.114));
  float effTone = clamp(uOilToneSteps + (uOilPaintStyle == 3 ? 0.32 : (uOilBrushType == 4 ? 0.16 : 0.0)), 0.0, 1.0);
  if (effTone > 0.01) {
    float bands = mix(11.0, 4.2, effTone);
    float smoothEdge = uOilPaintStyle == 3 || uOilBrushType == 4 ? 0.22 : 0.34;
    float stepped = (floor(lum * bands) + smoothstep(smoothEdge, 1.0 - smoothEdge, fract(lum * bands))) / bands;
    float targetLum = mix(lum, stepped, effTone * 0.72);
    col *= targetLum / max(0.015, lum);
    lum = targetLum;

    float shadowAmt = clamp(1.0 - lum * 2.05, 0.0, 1.0) * effTone;
    float hiAmt = clamp((lum - 0.42) * 1.85, 0.0, 1.0) * effTone;
    col += vec3(-0.026, 0.009, 0.040) * shadowAmt;
    col += vec3(0.034, 0.025, -0.020) * hiAmt;
  }

  if (uOilPaintStyle == 1) {
    col = clamp((col - 0.36) * 1.08 + 0.36, 0.0, 1.0);
  } else if (uOilPaintStyle == 2) {
    float impHi = smoothstep(0.38, 0.85, lum);
    float impLo = 1.0 - smoothstep(0.05, 0.42, lum);
    float dabNoise = fbm2(worldUv + vec2(0.41, 0.13), 18.0, 2, uTile, uSeed + 809u) - 0.5;
    col += vec3(0.052, 0.044, -0.028) * impHi;
    col += vec3(0.012, 0.024, 0.068) * impLo;
    col += vec3(dabNoise * 0.065, dabNoise * 0.035, -dabNoise * 0.055);
    float iLum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(iLum), col, 1.18);
  } else if (uOilPaintStyle == 3) {
    float ghLo = clamp(1.0 - lum * 2.2, 0.0, 1.0);
    float ghHi = clamp((lum - 0.46) * 2.0, 0.0, 1.0);
    col = mix(col, vec3(col.r * 0.88, col.g * 1.08, col.b * 0.96), 0.38);
    col += vec3(-0.02, 0.024, 0.055) * ghLo;
    col += vec3(0.055, 0.048, -0.016) * ghHi;
  } else if (uOilPaintStyle == 4) {
    col = clamp((col - 0.38) * 1.16 + 0.38, 0.0, 1.0);
  }

  if (effImpasto > 0.01 || effWet > 0.05) {
    vec2 sunN = normalize(uSunDirXY + vec2(0.0001));
    float dirGrad = gx * sunN.x + gy * sunN.y;
    float brushFreq = uOilBrushType == 2 ? 28.0 : (uOilBrushType == 3 ? 64.0 : 44.0);
    float grooveA = fbm2(worldUv + tang * 0.008, brushFreq, 2, uTile, uSeed + 997u);
    float grooveB = fbm2(worldUv - tang * 0.008, brushFreq, 2, uTile, uSeed + 997u);
    float bristleRelief = (grooveA - grooveB) * (uOilBrushType == 1 ? 0.45 : (uOilBrushType == 4 ? 0.30 : 1.0));

    float ridge = clamp(dirGrad * 3.4 + bristleRelief * 1.6, -0.48, 0.48);
    if (effImpasto > 0.01) {
      float crest = max(0.0, ridge);
      float valley = max(0.0, -ridge);
      col *= 1.0 + crest * effImpasto * 0.62 - valley * effImpasto * 0.46;
    }

    if (effWet > 0.04) {
      float specSlope = max(0.0, dirGrad * 4.5 + bristleRelief * 1.4);
      float specPow = mix(3.2, 2.0, clamp(effWet, 0.0, 1.0));
      float wetSpec = pow(clamp(specSlope, 0.0, 1.0), specPow) * effWet * (0.28 + effImpasto * 0.42);
      col += vec3(0.95, 0.98, 0.88) * wetSpec * 0.55;
    }
  }

  col = applyWeatherToColor(col, uv, false);
  col = applyTileSeamOverlay(clamp(col, 0.0, 1.0), vUv);
  outColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

// -------------------------------------------------------------------------
// PASS 5D: PBR MATERIAL MAP COMPOSITOR (Normal / Height / Roughness / AO)
// Single-site evalWeatherFull + lightweight loop-rolled height-only neighbors
// -------------------------------------------------------------------------
const COMPOSITE_PBR_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 outColor;

${GLSL_COMPOSITE_COMMON_UNIFORMS}
uniform int uMapChannel; // 1 = Normal, 2 = Height, 3 = Roughness, 4 = AO
uniform float uRootAO;
uniform float uTipSpecular;
uniform float uSoilMoisture;
uniform float uOilWetness;
uniform float uOilImpasto;

${GLSL_NOISE_LIB}
${GLSL_COMPOSITE_WEATHER_LIB}
${GLSL_COMPOSITE_SEAM_HELPER}

float evalHeightFromWeather(DrySurface ds, WeatherField wf, bool includeDetails) {
  float h = ds.dryGroundH + ds.gndMicro + ds.canopyH;
  if (uRainPuddles > 0.002) {
    float waterH = wf.waterPlaneH + (includeDetails ? wf.rippleHeight : 0.0);
    h = mix(wf.solidSurfaceH, waterH, wf.puddleMask);
  }
  if (wf.frostMask > 0.005) {
    h = clamp(h + wf.frostMask * 0.035 + wf.snowBlanket * 0.14, 0.0, 1.0);
  }
  return clamp(h, 0.0, 1.0);
}

float evalSurfaceHeightBase(vec2 uv) {
  vec2 wrappedWorld = wrapWeatherUv(uUvRect.xy + uv * uUvRect.zw);
  DrySurface ds = evalDrySurface(uv, wrappedWorld);
  float h = ds.dryGroundH + ds.gndMicro + ds.canopyH;
  if (uRainPuddles > 0.002 || uFrostSnow > 0.002) {
    WeatherField wf = evalWeatherHeightOnly(wrappedWorld, ds);
    h = evalHeightFromWeather(ds, wf, false);
  }
  return clamp(h, 0.0, 1.0);
}

vec3 evalNormalMap(vec2 uv, WeatherField wf, vec4 cardH) {
  // 4-tap central-difference gradient scaled to match Sobel tangent-space strength
  float dx = (cardH.y - cardH.x) * 4.0;
  float dy = (cardH.z - cardH.w) * 4.0;

  float microStrength = uStyle == 1
    ? (1.45 + uOilImpasto * 1.1)
    : (uStyle == 2 ? 1.65 : 2.35);
  vec2 worldUv = uUvRect.xy + uv * uUvRect.zw;
  vec4 terr = texture(uTerrain, wrapWeatherUv(worldUv));
  vec2 terrN = (terr.gb * 2.0 - 1.0) * (0.45 + uReliefAmt * 0.75);

  vec3 n = normalize(vec3(-dx * microStrength + terrN.x * 0.65, -dy * microStrength + terrN.y * 0.65, 1.0));

  if (uRainPuddles > 0.002 || uFrostSnow > 0.002 || uDewDrops > 0.002) {
    if (wf.dewMask > 0.01) {
      vec3 dewN = normalize(vec3(wf.dewGrad * 0.85, 1.0));
      n = normalize(mix(n, dewN, wf.dewMask * 0.75));
    }
    if (wf.puddleMask > 0.005) {
      vec3 waterN = normalize(vec3(-wf.rippleGrad.x * 0.28, -wf.rippleGrad.y * 0.28, 1.0));
      vec3 iceN = normalize(vec3(
        (wf.iceFrost - 0.5) * 0.06,
        (wf.iceFrost - 0.5) * 0.06,
        1.0
      ));
      vec3 surfaceN = normalize(mix(waterN, iceN, wf.iceMask));
      n = normalize(mix(n, surfaceN, wf.puddleMask));
    }
    if (wf.snowBlanket > 0.01) {
      vec3 driftN = normalize(vec3(terrN.x * 0.48 - dx * 0.55, terrN.y * 0.48 - dy * 0.55, 1.0));
      n = normalize(mix(n, driftN, wf.snowBlanket * 0.78));
    }
  }

  return n * 0.5 + 0.5;
}

vec3 evalRoughnessMap(vec2 sUv, vec2 wrappedWorld, WeatherField wf) {
  vec4 terr = texture(uTerrain, wrappedWorld);
  vec4 grass = texture(uGrass, sUv);
  vec4 plant = texture(uClover, sUv);

  float damp = (1.0 - terr.r) * uSoilMoisture;
  float rough = clamp(0.88 - damp * 0.42, 0.36, 0.96);

  if (grass.a > 0.01) {
    vec3 gRgb = grass.rgb / grass.a;
    float gLum = dot(gRgb, vec3(0.299, 0.587, 0.114));
    float isBlade = smoothstep(0.04, 0.14, gLum);
    float dryness = clamp((gRgb.r - gRgb.g * 0.82) * 3.5, 0.0, 1.0);
    float bladeR = mix(0.62, 0.86, dryness);
    float tipSheen = smoothstep(0.28, 0.66, gLum) * (0.14 + uTipSpecular * 0.36);
    bladeR = clamp(bladeR - tipSheen, 0.22, 0.92);
    rough = mix(rough, bladeR, clamp(grass.a * isBlade, 0.0, 1.0));
  }

  if (plant.a > 0.01) {
    vec3 pRgb = plant.rgb / plant.a;
    float pLum = dot(pRgb, vec3(0.299, 0.587, 0.114));
    float isPlant = smoothstep(0.05, 0.16, pLum);
    float isPetal = smoothstep(0.45, 0.72, pLum);
    float plantR = mix(0.46, 0.66, isPetal);
    rough = mix(rough, plantR, clamp(plant.a * isPlant, 0.0, 1.0));
  }

  if (uStyle == 1 && uOilWetness > 0.02) {
    rough = mix(rough, max(0.18, rough * 0.45), uOilWetness * 0.72);
  }

  if (uWetness > 0.002 || uRainPuddles > 0.002 || uDewDrops > 0.002 || uFrostSnow > 0.002) {
    if (wf.wetRim > 0.005) {
      float wetTargetR = mix(clamp(rough * 0.32, 0.12, 0.34), clamp(rough * 0.44, 0.18, 0.42), wf.wetFreeze);
      rough = mix(rough, wetTargetR, wf.wetRim * 0.86);
    }
    if (wf.dewMask > 0.01) {
      rough = mix(rough, mix(0.06, 0.18, wf.wetFreeze), wf.dewMask * 0.92);
    }
    if (wf.puddleMask > 0.005) {
      float liquidR = mix(0.09, 0.03, smoothstep(0.04, 0.32, wf.puddleMask));
      float iceR = clamp(0.10 + wf.iceFrost * 0.22 - wf.frostSparkle * 0.05, 0.08, 0.44);
      rough = mix(rough, mix(liquidR, iceR, wf.iceMask), wf.puddleMask);
    }
    if (wf.frostMask > 0.005) {
      float snowR = mix(0.72, 0.16, clamp(wf.frostSparkle, 0.0, 1.0));
      rough = mix(rough, snowR, wf.frostMask * mix(0.7, 0.95, wf.snowBlanket));
    }
  }

  return vec3(clamp(rough, 0.03, 0.96));
}

vec3 evalAoMap(vec2 sUv, vec2 wrappedWorld, DrySurface ds, WeatherField wf, vec4 cardH) {
  vec4 terr = texture(uTerrain, wrappedWorld);
  vec4 grass = texture(uGrass, sUv);
  vec4 plant = texture(uClover, sUv);

  float hC = evalHeightFromWeather(ds, wf, false);
  float hAvg = (cardH.x + cardH.y + cardH.z + cardH.w) * 0.25;

  float cavity = clamp((hAvg - hC) * 4.2, 0.0, 0.55);
  float terrainAO = mix(0.68, 1.0, smoothstep(0.10, 0.82, terr.r));
  float canopyAO = 1.0;

  if (grass.a > 0.01) {
    vec3 gRgb = grass.rgb / grass.a;
    float gLum = dot(gRgb, vec3(0.299, 0.587, 0.114));
    float rootDark = mix(0.24 + (1.0 - uRootAO) * 0.32, 1.0, smoothstep(0.04, 0.44, gLum));
    canopyAO = mix(0.62, rootDark, clamp(grass.a, 0.0, 1.0));
  } else {
    canopyAO = 0.58;
  }

  if (plant.a > 0.01) {
    vec3 pRgb = plant.rgb / plant.a;
    float pLum = dot(pRgb, vec3(0.299, 0.587, 0.114));
    float pAO = mix(0.28, 0.98, smoothstep(0.05, 0.22, pLum));
    canopyAO = mix(canopyAO, pAO, clamp(plant.a * 0.85, 0.0, 0.92));
  }

  float ao = clamp(terrainAO * canopyAO - cavity * 0.65, 0.06, 1.0);

  if (uRainPuddles > 0.002 || uFrostSnow > 0.002) {
    if (wf.puddleMask > 0.005) {
      ao = mix(ao, mix(0.80, 0.98, wf.waterDepth), wf.puddleMask * 0.85);
    }
    if (wf.snowBlanket > 0.01) {
      ao = mix(ao, 0.74 + ao * 0.26, wf.snowBlanket * 0.65);
    }
  }

  return vec3(ao);
}

void main() {
  float g = float(max(1, uTileGrid));
  vec2 uv = uTileGrid > 1 ? fract(vUv * g) : (uSubRegion.xy + vUv * uSubRegion.zw);
  vec2 wrappedWorld = wrapWeatherUv(uUvRect.xy + uv * uUvRect.zw);
  DrySurface ds = evalDrySurface(uv, wrappedWorld);
  WeatherField wf = evalWeatherFull(wrappedWorld, ds);

  // Sample 4 cardinal neighbor heights in a compact loop ONLY when Normal, AO, or ORM channel is active
  vec4 cardH = vec4(0.0);
  if (uMapChannel == 1 || uMapChannel == 4 || uMapChannel == 6) {
    float uvScale = 1.0 / max(0.1, uUvRect.z);
    float baseRes = clamp(uWorkRes, 512.0, 2048.0);
    float stepUv = uMapChannel == 1
      ? (1.0 / baseRes) * uvScale * (uStyle == 1 ? 1.85 : (uStyle == 2 ? 1.55 : 1.15))
      : (2.2 / baseRes) * uvScale;
    vec2 offsets[4];
    offsets[0] = vec2(-stepUv, 0.0);
    offsets[1] = vec2( stepUv, 0.0);
    offsets[2] = vec2( 0.0,  stepUv);
    offsets[3] = vec2( 0.0, -stepUv);
    float hs[4];
    bool isFullTile = uUvRect.z > 0.999;
    for (int i = 0; i < 4; i++) {
      vec2 nUv = (uTile && isFullTile) ? fract(uv + offsets[i]) : clamp(uv + offsets[i], 0.0, 1.0);
      hs[i] = evalSurfaceHeightBase(nUv);
    }
    cardH = vec4(hs[0], hs[1], hs[2], hs[3]);
  }

  vec3 col;
  if (uMapChannel == 1) {
    col = evalNormalMap(uv, wf, cardH);
  } else if (uMapChannel == 2) {
    col = vec3(evalHeightFromWeather(ds, wf, true));
  } else if (uMapChannel == 3) {
    col = evalRoughnessMap(uv, wrappedWorld, wf);
  } else if (uMapChannel == 4) {
    col = evalAoMap(uv, wrappedWorld, ds, wf, cardH);
  } else if (uMapChannel == 5) {
    // True 16-bit RG-packed height (R = high byte, G = low byte)
    float h16 = floor(clamp(evalHeightFromWeather(ds, wf, true), 0.0, 1.0) * 65535.0 + 0.5);
    float hi = floor(h16 / 256.0);
    float lo = h16 - hi * 256.0;
    col = vec3(hi / 255.0, lo / 255.0, 0.0);
  } else {
    // uMapChannel == 6: Packed ORM (R = AO, G = Roughness, B = Metallic 0.0)
    float aoVal = evalAoMap(uv, wrappedWorld, ds, wf, cardH).r;
    float roughVal = evalRoughnessMap(uv, wrappedWorld, wf).r;
    col = vec3(aoVal, roughVal, 0.0);
  }

  col = applyTileSeamOverlay(clamp(col, 0.0, 1.0), vUv);
  outColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

// =========================================================================
// PASS 6A: AREA-AVERAGING MIPMAP DOWNSAMPLE BLIT (Strict 8K -> 16px Continuity)
// Samples a 2x2 sub-cell box filter at the exact mip level of the supersampled
// work FBO so every resolution step (512 -> 384 -> 256 -> ... -> 32 -> 16px)
// faithfully adheres to its step up with zero blade aliasing or shimmering!
// =========================================================================
const DOWNSAMPLE_BLIT_FS = /* glsl */ `#version 300 es
precision highp float;

in vec2 vUv;
out vec4 outColor;

uniform sampler2D uSrcTex;
uniform float uSrcRes;
uniform float uOutRes;
uniform int uTileGrid;
uniform bool uShowSeams;
uniform float uCanvasSize;
uniform bool uIsNormalMap;
uniform bool uPackHeight16;

void main() {
  float g = float(max(1, uTileGrid));
  vec2 tileUv = uTileGrid > 1 ? fract(vUv * g) : clamp(vUv, 0.0, 1.0);

  // Snap to exact output pixel grid cell centers so 2x2..4x4 tiled previews at 16px..384px stay razor-crisp
  float outR = max(16.0, uOutRes);
  vec2 cellCenter = (floor(tileUv * outR) + 0.5) / outR;
  float ratio = max(1.0, uSrcRes / outR);
  float logR = log2(ratio);
  float mipLod = max(0.0, logR - 1.0);
  float qOff = (ratio < 1.65 ? 0.16 : 0.25) / outR;

  vec3 s0 = textureLod(uSrcTex, cellCenter + vec2(-qOff, -qOff), mipLod).rgb;
  vec3 s1 = textureLod(uSrcTex, cellCenter + vec2( qOff, -qOff), mipLod).rgb;
  vec3 s2 = textureLod(uSrcTex, cellCenter + vec2(-qOff,  qOff), mipLod).rgb;
  vec3 s3 = textureLod(uSrcTex, cellCenter + vec2( qOff,  qOff), mipLod).rgb;
  vec3 boxAvg = (s0 + s1 + s2 + s3) * 0.25;
  vec3 col = boxAvg;

  if (uIsNormalMap) {
    vec3 n = boxAvg * 2.0 - 1.0;
    float len = max(0.0001, length(n));
    col = (n / len) * 0.5 + 0.5;
  } else {
    // Blend with a crisp center tap and restore local micro-contrast lost to box-filter variance
    // shrinkage so 16px..384px match the exact highlight punch and dark crevices of 512px..8K.
    vec3 sC = textureLod(uSrcTex, cellCenter, max(0.0, logR - 1.35)).rgb;
    float centerMix = clamp(1.0 - (ratio - 1.0) * 0.82, 0.22, 0.72);
    col = mix(boxAvg, sC, centerMix);

    vec3 coarse = textureLod(uSrcTex, cellCenter, mipLod + 1.45).rgb;
    float restoreAmt = clamp(0.28 + 0.15 * logR, 0.0, 0.72);
    col = col + (col - coarse) * restoreAmt;
  }

  if (uTileGrid > 1 && uShowSeams) {
    vec2 px = vUv * uCanvasSize;
    float cellPx = uCanvasSize / g;
    float lineW = max(1.1, uCanvasSize / 720.0);
    float dashPeriod = max(10.0, uCanvasSize / 90.0);
    float modX = mod(px.x + lineW, cellPx) - lineW;
    float modY = mod(px.y + lineW, cellPx) - lineW;
    bool innerX = px.x > cellPx * 0.5 && px.x < uCanvasSize - cellPx * 0.5;
    bool innerY = px.y > cellPx * 0.5 && px.y < uCanvasSize - cellPx * 0.5;
    bool onV = innerX && abs(modX) < lineW && mod(px.y, dashPeriod) < dashPeriod * 0.5;
    bool onH = innerY && abs(modY) < lineW && mod(px.x, dashPeriod) < dashPeriod * 0.5;
    if (onV || onH) {
      col = mix(col, vec3(0.51, 0.83, 0.45), 0.62);
    }
  }

  if (uPackHeight16) {
    float h16 = floor(clamp(col.r, 0.0, 1.0) * 65535.0 + 0.5);
    float hi = floor(h16 / 256.0);
    outColor = vec4(hi / 255.0, (h16 - hi * 256.0) / 255.0, 0.0, 1.0);
    return;
  }

  outColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

// =========================================================================
// PASS 6B: <0.1ms GPU BAKED ANIMATION PLAYBACK BLIT (1×1..4×4 + Seams)
// =========================================================================
const PLAYBACK_FS = /* glsl */ `#version 300 es
precision highp float;

in vec2 vUv;
out vec4 outColor;

uniform sampler2D uFrameTex;
uniform int uTileGrid;
uniform bool uShowSeams;
uniform float uCanvasSize;

void main() {
  float g = float(max(1, uTileGrid));
  vec2 uv = uTileGrid > 1 ? fract(vUv * g) : clamp(vUv, 0.0, 1.0);
  vec3 col = texture(uFrameTex, uv).rgb;

  if (uTileGrid > 1 && uShowSeams) {
    vec2 px = vUv * uCanvasSize;
    float cellPx = uCanvasSize / g;
    float lineW = max(1.1, uCanvasSize / 720.0);
    float dashPeriod = max(10.0, uCanvasSize / 90.0);
    float modX = mod(px.x + lineW, cellPx) - lineW;
    float modY = mod(px.y + lineW, cellPx) - lineW;
    bool innerX = px.x > cellPx * 0.5 && px.x < uCanvasSize - cellPx * 0.5;
    bool innerY = px.y > cellPx * 0.5 && px.y < uCanvasSize - cellPx * 0.5;
    bool onV = innerX && abs(modX) < lineW && mod(px.y, dashPeriod) < dashPeriod * 0.5;
    bool onH = innerY && abs(modY) < lineW && mod(px.x, dashPeriod) < dashPeriod * 0.5;
    if (onV || onH) {
      col = mix(col, vec3(0.51, 0.83, 0.45), 0.62);
    }
  }

  outColor = vec4(col, 1.0);
}
`;

// Exact 4×4 box-average downsample from an 8K quadrant chunk into the 2048×2048 mipmapped overview texture
const ATLAS_OVERVIEW_BLIT_FS = /* glsl */ `#version 300 es
precision highp float;

in vec2 vUv;
out vec4 outColor;

uniform sampler2D uQuadTex;
uniform vec4 uSrcRect;    // [xMin, yMin, xSpan, ySpan] inside the 4096×4096 quadrant
uniform float uQuadRes;   // 4096.0 (or 2048.0 for constrained split quads)

void main() {
  // Using 4 bilinear taps placed at ±1 texel from center covers the exact 4×4 texel block (100% coverage)
  vec2 baseUv = uSrcRect.xy + vUv * uSrcRect.zw;
  float stepUv = 1.0 / max(1.0, uQuadRes);
  vec3 c0 = texture(uQuadTex, baseUv + vec2(-stepUv, -stepUv)).rgb;
  vec3 c1 = texture(uQuadTex, baseUv + vec2( stepUv, -stepUv)).rgb;
  vec3 c2 = texture(uQuadTex, baseUv + vec2(-stepUv,  stepUv)).rgb;
  vec3 c3 = texture(uQuadTex, baseUv + vec2( stepUv,  stepUv)).rgb;
  outColor = vec4((c0 + c1 + c2 + c3) * 0.25, 1.0);
}
`;

// =========================================================================
// PASS 6C: HARDWARE-ZOOMED GENUINE 8K ATLAS PRESENTER (<0.2ms, 0×8K Canvas!)
// Samples 4 × 4096×4096 GPU quadrant textures (true 8192×8192) when zoomed in,
// and a lightweight 2048×2048 mipmapped overview texture when zoomed out so
// full-view 8K is razor-sharp with 100%-coverage anti-aliasing (21 MB VRAM!).
// Also supports uSingleMode=1 for 60fps interactive 1280px scrubbing and optional split wipe.
// =========================================================================
const TILED_8K_PRESENT_FS = /* glsl */ `#version 300 es
precision highp float;

in vec2 vUv;
out vec4 outColor;

uniform sampler2D uQuad0; // BL [0..0.5, 0..0.5] (or full texture when uSingleMode == 1)
uniform sampler2D uQuad1; // BR [0.5..1, 0..0.5]
uniform sampler2D uQuad2; // TL [0..0.5, 0.5..1]
uniform sampler2D uQuad3; // TR [0.5..1, 0.5..1]

uniform sampler2D uSplit0;
uniform sampler2D uSplit1;
uniform sampler2D uSplit2;
uniform sampler2D uSplit3;

uniform sampler2D uOverviewTex;
uniform sampler2D uSplitOverviewTex;

uniform vec4 uViewUvRect;   // [uMin, vMin, uSpan, vSpan] mapping viewport vUv -> stage [0..1]^2
uniform vec2 uViewportPx;   // canvas drawingBufferWidth, drawingBufferHeight
uniform float uAtlasRes;    // 8192.0 in tiled 8K mode, or workRes in single scrub mode
uniform float uQuadRes;     // 4096.0 in tiled 8K mode
uniform float uSplitQuadRes;
uniform float uOverviewRes; // 2048.0
uniform int uSingleMode;    // 1 = sample uQuad0/uSplit0 directly, 0 = 2x2 quadrant atlas
uniform int uHasOverview;
uniform int uHasSplitOverview;
uniform int uForceOverview;
uniform int uTileGrid;      // 1..4
uniform bool uShowSeams;
uniform int uHasSplit;
uniform float uSplitPos;

vec3 samplePrimaryTap(vec2 uv, bool snapNearest) {
  vec2 p = fract(uv);
  if (uSingleMode == 1) {
    vec2 su = clamp(p, 0.0, 1.0);
    if (snapNearest) su = (floor(su * uQuadRes) + 0.5) / uQuadRes;
    return texture(uQuad0, su).rgb;
  }
  bool rightHalf = p.x >= 0.5;
  bool topHalf = p.y >= 0.5;
  vec2 localUv = vec2(
    rightHalf ? (p.x - 0.5) * 2.0 : p.x * 2.0,
    topHalf ? (p.y - 0.5) * 2.0 : p.y * 2.0
  );
  if (snapNearest) {
    localUv = (floor(localUv * uQuadRes) + 0.5) / uQuadRes;
  } else {
    float halfTex = 0.5 / max(1.0, uQuadRes);
    localUv = clamp(localUv, vec2(halfTex), vec2(1.0 - halfTex));
  }
  if (!topHalf && !rightHalf) return texture(uQuad0, localUv).rgb;
  if (!topHalf &&  rightHalf) return texture(uQuad1, localUv).rgb;
  if ( topHalf && !rightHalf) return texture(uQuad2, localUv).rgb;
  return texture(uQuad3, localUv).rgb;
}

vec3 sampleSplitTap(vec2 uv, bool snapNearest) {
  vec2 p = fract(uv);
  if (uSingleMode == 1) {
    vec2 su = clamp(p, 0.0, 1.0);
    if (snapNearest) su = (floor(su * uSplitQuadRes) + 0.5) / uSplitQuadRes;
    return texture(uSplit0, su).rgb;
  }
  bool rightHalf = p.x >= 0.5;
  bool topHalf = p.y >= 0.5;
  vec2 localUv = vec2(
    rightHalf ? (p.x - 0.5) * 2.0 : p.x * 2.0,
    topHalf ? (p.y - 0.5) * 2.0 : p.y * 2.0
  );
  if (snapNearest) {
    localUv = (floor(localUv * uSplitQuadRes) + 0.5) / uSplitQuadRes;
  } else {
    float halfTex = 0.5 / max(1.0, uSplitQuadRes);
    localUv = clamp(localUv, vec2(halfTex), vec2(1.0 - halfTex));
  }
  if (!topHalf && !rightHalf) return texture(uSplit0, localUv).rgb;
  if (!topHalf &&  rightHalf) return texture(uSplit1, localUv).rgb;
  if ( topHalf && !rightHalf) return texture(uSplit2, localUv).rgb;
  return texture(uSplit3, localUv).rgb;
}

vec3 sampleOverviewMip(vec2 tileUv, float uvPerPx, bool useSplit) {
  float ovTexelsPerPx = uvPerPx * max(1.0, uOverviewRes);
  float lod = max(0.0, log2(max(1.0, ovTexelsPerPx)) - 0.55);
  float off = uvPerPx * 0.22;
  vec2 o0 = vec2( 0.375,  0.125) * (off * 2.0);
  vec2 o1 = vec2(-0.125,  0.375) * (off * 2.0);
  vec2 o2 = vec2(-0.375, -0.125) * (off * 2.0);
  vec2 o3 = vec2( 0.125, -0.375) * (off * 2.0);
  if (useSplit) {
    return (
      textureLod(uSplitOverviewTex, tileUv + o0, lod).rgb +
      textureLod(uSplitOverviewTex, tileUv + o1, lod).rgb +
      textureLod(uSplitOverviewTex, tileUv + o2, lod).rgb +
      textureLod(uSplitOverviewTex, tileUv + o3, lod).rgb
    ) * 0.25;
  }
  return (
    textureLod(uOverviewTex, tileUv + o0, lod).rgb +
    textureLod(uOverviewTex, tileUv + o1, lod).rgb +
    textureLod(uOverviewTex, tileUv + o2, lod).rgb +
    textureLod(uOverviewTex, tileUv + o3, lod).rgb
  ) * 0.25;
}

vec3 sampleFiltered(vec2 tileUv, float uvPerPx, bool useSplit) {
  float texelsPerPx = uvPerPx * uAtlasRes;

  // While a zoomed-in 8K animation frame is finishing its 4×4096 quad upload, briefly sample
  // the already-uploaded 2048×2048 overview of the SAME frame so there is zero frame mismatch.
  if (uSingleMode == 0 && uForceOverview == 1) {
    if (!useSplit && uHasOverview == 1) {
      return sampleOverviewMip(tileUv, uvPerPx, false);
    }
    if (useSplit && uHasSplitOverview == 1) {
      return sampleOverviewMip(tileUv, uvPerPx, true);
    }
  }

  // At 1:1 or zoomed-in magnification (>~88% native 8K pixels), snap to crisp exact native 8K pixels!
  if (texelsPerPx <= 1.15) {
    bool snap = texelsPerPx <= 1.02;
    return useSplit ? sampleSplitTap(tileUv, snap) : samplePrimaryTap(tileUv, snap);
  }

  // Zoomed-out full/wide view: sample from the 2048×2048 exact-box-averaged mipmapped overview
  // so 100% of 8K grass blades contribute with razor-sharp contrast and zero blur/aliasing!
  if (uSingleMode == 0 && texelsPerPx >= 3.25) {
    if (!useSplit && uHasOverview == 1) {
      return sampleOverviewMip(tileUv, uvPerPx, false);
    }
    if (useSplit && uHasSplitOverview == 1) {
      return sampleOverviewMip(tileUv, uvPerPx, true);
    }
  }

  // Medium zoom (1.15..3.25 texels/px): tight 4-tap supersample directly on the true 4×4096 quadrants
  vec2 o0 = vec2( 0.22,  0.08) * uvPerPx;
  vec2 o1 = vec2(-0.08,  0.22) * uvPerPx;
  vec2 o2 = vec2(-0.22, -0.08) * uvPerPx;
  vec2 o3 = vec2( 0.08, -0.22) * uvPerPx;
  if (useSplit) {
    return (
      sampleSplitTap(tileUv + o0, false) +
      sampleSplitTap(tileUv + o1, false) +
      sampleSplitTap(tileUv + o2, false) +
      sampleSplitTap(tileUv + o3, false)
    ) * 0.25;
  }
  return (
    samplePrimaryTap(tileUv + o0, false) +
    samplePrimaryTap(tileUv + o1, false) +
    samplePrimaryTap(tileUv + o2, false) +
    samplePrimaryTap(tileUv + o3, false)
  ) * 0.25;
}

void main() {
  vec2 stageUv = uViewUvRect.xy + vUv * uViewUvRect.zw;

  // Outside the texture stage: render exact CSS farthest-corner radial studio backdrop (#111814 -> #080b0a)
  if (stageUv.x < 0.0 || stageUv.x > 1.0 || stageUv.y < 0.0 || stageUv.y > 1.0) {
    vec2 deltaPx = (vUv - vec2(0.5)) * uViewportPx;
    float maxR = max(1.0, length(uViewportPx * 0.5));
    float d = clamp(length(deltaPx) / maxR, 0.0, 1.0);
    vec3 bg = mix(vec3(0.06667, 0.09412, 0.07843), vec3(0.03137, 0.04314, 0.03922), d);
    outColor = vec4(bg, 1.0);
    return;
  }

  float g = float(max(1, uTileGrid));
  vec2 tileUv = uTileGrid > 1 ? fract(stageUv * g) : clamp(stageUv, 0.0, 1.0);
  float stagePx = uViewportPx.x / max(0.0001, uViewUvRect.z);
  float uvPerPx = g / max(1.0, stagePx);

  bool useSplit = uHasSplit == 1 && stageUv.x >= uSplitPos;
  vec3 col = sampleFiltered(tileUv, uvPerPx, useSplit);

  if (uTileGrid > 1 && uShowSeams) {
    vec2 px = stageUv * stagePx;
    float cellPx = stagePx / g;
    float lineW = max(1.1, stagePx / 720.0);
    float dashPeriod = max(10.0, stagePx / 90.0);
    float modX = mod(px.x + lineW, cellPx) - lineW;
    float modY = mod(px.y + lineW, cellPx) - lineW;
    bool innerX = px.x > cellPx * 0.5 && px.x < stagePx - cellPx * 0.5;
    bool innerY = px.y > cellPx * 0.5 && px.y < stagePx - cellPx * 0.5;
    bool onV = innerX && abs(modX) < lineW && mod(px.y, dashPeriod) < dashPeriod * 0.5;
    bool onH = innerY && abs(modY) < lineW && mod(px.x, dashPeriod) < dashPeriod * 0.5;
    if (onV || onH) {
      col = mix(col, vec3(0.51, 0.83, 0.45), 0.62);
    }
  }

  outColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

// =========================================================================
// WEBGL2 UTILITIES
// =========================================================================
interface RenderTarget {
  fbo: WebGLFramebuffer;
  tex: WebGLTexture;
  size: number;
}

function compileShader(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) throw new Error('Failed to create WebGL shader');
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader) || 'Unknown shader compile error';
    gl.deleteShader(shader);
    throw new Error(`Shader compile error: ${info}`);
  }
  return shader;
}

function createProgram(gl: WebGL2RenderingContext, vsSrc: string, fsSrc: string): WebGLProgram {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  if (!prog) throw new Error('Failed to create WebGL program');
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog) || 'Unknown program link error';
    gl.deleteProgram(prog);
    throw new Error(`Program link error: ${info}`);
  }
  return prog;
}

function createRenderTarget(
  gl: WebGL2RenderingContext,
  size: number,
  wrapMode: number,
  filterMode: number,
  internalFormat: number = gl.RGBA8
): RenderTarget {
  while (gl.getError() !== gl.NO_ERROR) {
    // Clear any pre-existing GL error before verifying this allocation
  }
  const tex = gl.createTexture();
  const fbo = gl.createFramebuffer();
  if (!tex || !fbo) {
    if (tex) gl.deleteTexture(tex);
    if (fbo) gl.deleteFramebuffer(fbo);
    throw new Error('Failed to allocate GPU framebuffer');
  }

  gl.bindTexture(gl.TEXTURE_2D, tex);
  const texelType = internalFormat === gl.RGBA8 ? gl.UNSIGNED_BYTE : gl.HALF_FLOAT;
  gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, size, size, 0, gl.RGBA, texelType, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filterMode);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filterMode === gl.NEAREST ? gl.NEAREST : gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);

  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
  const err = gl.getError();
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.bindTexture(gl.TEXTURE_2D, null);

  if (status !== gl.FRAMEBUFFER_COMPLETE || err === gl.OUT_OF_MEMORY) {
    gl.deleteFramebuffer(fbo);
    gl.deleteTexture(tex);
    throw new Error(`GPU framebuffer allocation failed at ${size}px`);
  }

  return { fbo, tex, size };
}

function deleteRenderTarget(gl: WebGL2RenderingContext, rt: RenderTarget | null): void {
  if (!rt) return;
  gl.deleteFramebuffer(rt.fbo);
  gl.deleteTexture(rt.tex);
}

// =========================================================================
// MAIN WEBGL2 UNIFIED MULTI-STYLE GRASS ENGINE (16px – 8K)
// =========================================================================

interface SliceSpec {
  z: number;
  count: number;
  tBase: number;
  tMid: number;
  tTip: number;
  lenMul: number;
  wMul: number;
  shadow: number;
}

interface PackedGrassData {
  totalInstances: number;
  sliceOffsets: Uint32Array;
  sliceCounts: Uint32Array;
}

interface PackedCloverData {
  totalInstances: number;
  kindOffsets: [number, number, number];
  kindCounts: [number, number, number];
}

/** A heavy grass render that is spread over several frames. */
interface GrassRenderJob {
  style: TextureStyle;
  seed: number;
  tile: boolean;
  resolution: TextureResolution;
  workRes: number;
  interactive: boolean;
  suppressed: boolean;
  /** Latest params/view for ground, plants & compositing (light edits are merged in mid-render) */
  params: GrassParams;
  view: RenderViewOptions;
  needClover: boolean;
  onComplete: ((elapsedMs: number, totalBlades: number) => void)[];
  cancel: () => void;
}

/** Every parameter that is baked into a cached GPU layer rather than applied by the compositor */
const LAYER_PARAM_SCOPES: [ParamKey, LayerDirtyScope][] = SLIDER_SECTIONS.flatMap((section) =>
  section.sliders
    .filter((slider) => slider.scope !== 'composite')
    .map((slider): [ParamKey, LayerDirtyScope] => [slider.key, slider.scope])
);

function hasPlants(p: GrassParams): boolean {
  return p.cloverFlecks > 0 || p.weeds > 0 || p.wildflowers > 0;
}

function animPhaseKey(anim: AnimationRenderState | undefined, moves: boolean): string {
  return anim?.active && moves ? String(Math.round(anim.phase * 100000)) : 'static';
}

/** Loop pose baked into the grass layer */
function grassPoseKey(p: GrassParams, anim?: AnimationRenderState): string {
  return animPhaseKey(anim, p.animWindGust > 0 || p.animBladeFlutter > 0 || p.animWindSwirl > 0);
}

/** Loop pose baked into the plants layer */
function plantPoseKey(p: GrassParams, anim?: AnimationRenderState): string {
  return animPhaseKey(anim, hasPlants(p) && p.animPlantSway > 0);
}

/** Compositor params that also bend the grass layer (wet, submerged or frozen blades move less) */
function grassSurfaceKey(style: TextureStyle, p: GrassParams, anim?: AnimationRenderState): string {
  const weather =
    p.windStrength > 0 || anim?.active ? `${p.wetness}|${p.rainPuddles}|${p.frostSnow}` : '';
  return style === 'painterly' ? `${weather}|${p.oilWetness}` : weather;
}

const INV_2_24 = 1 / 16777216;
const TAU = Math.PI * 2;

/** Bit-exact 32-bit unsigned PCG hash matching GLSL pcgHash(uint) */
function pcgHash32(v: number): number {
  const state = (Math.imul(v, 747796405) + 2891336453) >>> 0;
  const word = Math.imul((state >>> ((state >>> 28) + 4)) ^ state, 277803737) >>> 0;
  return ((word >>> 22) ^ word) >>> 0;
}

export class WebGLGrassEngine {
  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext;
  private maxTextureSize: number;
  private emptyVao: WebGLVertexArrayObject | null;

  private terrainProg: WebGLProgram;
  private weatherNoiseProg: WebGLProgram | null = null;
  private flowNoiseProg: WebGLProgram | null = null;
  private groundProg: WebGLProgram;
  private grassProgRaw: WebGLProgram | null = null;
  private grassProgArt: WebGLProgram | null = null;
  private cloverProg: WebGLProgram;
  private compositeColorStdProg: WebGLProgram;
  private compositeColorStylizedProg: WebGLProgram | null = null;
  private compositeColorOilProg: WebGLProgram | null = null;
  private compositePbrProg: WebGLProgram | null = null;
  private downsampleBlitProg: WebGLProgram | null = null;
  private playbackProg: WebGLProgram | null = null;
  private tiledPresentProg: WebGLProgram | null = null;
  private atlasOverviewBlitProg: WebGLProgram | null = null;

  private terrainRT: RenderTarget | null = null;
  private weatherNoiseRT: RenderTarget | null = null;
  private flowMapRT: RenderTarget | null = null;
  private groundRT: RenderTarget | null = null;
  private grassRT: RenderTarget | null = null;
  private cloverRT: RenderTarget | null = null;
  private compositeTempRT: RenderTarget | null = null;

  // Compact toroidal border-only packed instance buffers (replaces 9x brute-force tiling with ~1.2x!)
  private packedGrassVao: WebGLVertexArrayObject | null = null;
  private packedGrassBuf: WebGLBuffer | null = null;
  private packedGrassBufCapacity = 0;
  private packedGrassCpu: Uint32Array | null = null;
  private packedGrassCacheKey = '';
  private packedGrassCachedMargins: [number, number, number, number] = [0, 0, 0, 0];
  private packedGrassData: PackedGrassData | null = null;

  private packedCloverVao: WebGLVertexArrayObject | null = null;
  private packedCloverBuf: WebGLBuffer | null = null;
  private packedCloverBufCapacity = 0;
  private packedCloverCpu: Uint32Array | null = null;
  private packedCloverCacheKey = '';
  private packedCloverCachedMargins: [number, number, number, number] = [0, 0, 0, 0];
  private packedCloverData: PackedCloverData | null = null;

  // Off-screen exact-resolution animation cache (3 tiers, never downgrades resolution):
  // - 'gpu': direct RGBA8 GPU textures when all frames fit safely inside VRAM budget (<0.1ms/frame)
  // - 'stream': GPU-resident instant playback proxy textures + exact full-res zero-flip Blobs (<= 4096px)
  // - 'tiled8k': GPU-resident mipmapped 8K overview frames + per-frame 4×4096 visible-quadrant Blobs
  private bakeFbo: WebGLFramebuffer | null = null;
  private bakedFrames: WebGLTexture[] = [];
  private bakedResolution = 0;
  private bakedMode: 'none' | 'gpu' | 'stream' | 'tiled8k' = 'none';
  private bakedSessionId = 0;
  private bakedLastPresentedIdx = -1;
  private bakedLastView: Pick<RenderViewOptions, 'tileGrid' | 'showSeams'> = {
    tileGrid: 1,
    showSeams: false,
  };

  private bakedStreamBlobs: Blob[] = [];
  private bakedStreamTex: WebGLTexture | null = null;
  private bakedStreamProxyTexs: WebGLTexture[] = [];
  private bakedStreamProxyRes = 0;
  private bakedStreamCurrentIdx = -1;
  private bakedStreamPendingIdx = -1;
  private bakedStreamDecoding = false;
  private bakedStreamPrefetch: {
    idx: number;
    session: number;
    promise: Promise<{ source: TexImageSource; cleanup: () => void } | null>;
    consumed: boolean;
  } | null = null;

  private bakedTiled8kFrames: {
    quads: [Blob, Blob, Blob, Blob];
    splitQuads?: [Blob, Blob, Blob, Blob];
  }[] = [];
  private bakedTiled8kOverviewTexs: WebGLTexture[] = [];
  private bakedTiled8kSplitOverviewTexs: WebGLTexture[] = [];
  private bakedTiled8kOverviewRes = 0;
  private bakedTiled8kOverviewIdx = -1;
  private bakedTiled8kQuadFrameIdx: [number, number, number, number] = [-1, -1, -1, -1];
  private bakedTiled8kPendingQuadsIdx = -1;
  private bakedTiled8kPendingQuadMask = 0;
  private bakedTiled8kDecodingQuads = false;
  private bakedTiled8kPrefetch: {
    idx: number;
    mask: number;
    session: number;
    promise: Promise<{
      quads: ({ source: TexImageSource; cleanup: () => void } | null)[];
      splitQuads: ({ source: TexImageSource; cleanup: () => void } | null)[] | null;
    }>;
    consumed: boolean;
  } | null = null;

  // Genuine 8K (8192×8192) 4×4096 GPU quadrant atlas & hardware-zoomed live viewport state
  private readonly constrainedGpu = isConstrainedGpuDevice();
  private tiledAtlasFbo: WebGLFramebuffer | null = null;
  private tiledAtlasQuads: [WebGLTexture, WebGLTexture, WebGLTexture, WebGLTexture] | null = null;
  private tiledAtlasQuadRes = 0;
  private tiledSplitQuads: [WebGLTexture, WebGLTexture, WebGLTexture, WebGLTexture] | null = null;
  private tiledSplitQuadRes = 0;
  private tiledOverviewTex: WebGLTexture | null = null;
  private tiledOverviewRes = 0;
  private tiledOverviewReady = false;
  private tiledSplitOverviewTex: WebGLTexture | null = null;
  private tiledSplitOverviewRes = 0;
  private tiledSplitOverviewReady = false;
  private tiledAtlasActive = false;
  private tiledAtlasReady = false;
  private tiledAtlasComplete = false;
  private tiledAtlasSize = 0;
  private tiledAtlasChannel: InternalRenderChannel = 'albedo';
  private tiledAtlasSplitChannel: PbrMapChannel | null = null;
  private tiledAtlasSeed = -1;
  private tiledAtlasTile = false;
  private tiledAtlasStyle: TextureStyle = 'raw';
  private tiledAtlasParamsSig = '';
  private tiledSinglePreviewRT: RenderTarget | null = null;
  private tiledSingleSplitRT: RenderTarget | null = null;
  private tiledShowingSinglePreview = false;
  private viewportCamera: ViewportCameraState | null = null;
  private lastTiledView: RenderViewOptions = {
    tileGrid: 1,
    showSeams: false,
    mapChannel: 'albedo',
    splitChannel: null,
    splitPos: 0.5,
  };

  private uniformCache = new Map<WebGLProgram, Map<string, WebGLUniformLocation | null>>();

  // Cached state to know exactly which GPU layers are already valid
  private currentWorkRes = 0;
  private currentSeed = 0;
  private currentTile = false;
  private currentStyle: TextureStyle = 'raw';
  private hasTerrain = false;
  private hasWeatherNoise = false;
  private weatherNoiseSeed = -1;
  private weatherNoiseTile = false;
  private hasFlowMap = false;
  private flowMapSeed = -1;
  private flowMapTile = false;
  private flowMapFreq = -1;
  private hasGround = false;
  private hasGrass = false;
  private hasClover = false;

  /** Params, loop pose & weather currently baked into the cached layers */
  private layerParams: GrassParams | null = null;
  private grassPose = 'static';
  private plantPose = 'static';
  private grassSurface = '';

  private activeCancel: (() => void) | null = null;
  private activeJob: GrassRenderJob | null = null;
  private tiledJobActive = false;
  /** True while the visible canvas shows a baked loop frame rather than the live render */
  private bakedOnScreen = false;
  /** Grows on GPUs that keep up with the display and shrinks back when frames start to drop */
  private frameBudgetScale = 1;
  private disposed = false;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    let creationReason = '';
    const onCreationError = (e: Event) => {
      const msg = (e as WebGLContextEvent).statusMessage;
      if (msg) creationReason = msg;
    };
    canvas.addEventListener('webglcontextcreationerror', onCreationError, false);
    let gl: WebGL2RenderingContext | null = null;
    try {
      gl =
        canvas.getContext('webgl2', {
          alpha: false,
          antialias: false,
          depth: false,
          stencil: false,
          preserveDrawingBuffer: true,
          powerPreference: 'high-performance',
        }) ||
        canvas.getContext('webgl2', {
          alpha: false,
          antialias: false,
          depth: false,
          stencil: false,
          preserveDrawingBuffer: true,
        }) ||
        canvas.getContext('webgl2');
    } finally {
      canvas.removeEventListener('webglcontextcreationerror', onCreationError, false);
    }
    if (!gl) {
      const hasWebGL2Api = typeof WebGL2RenderingContext !== 'undefined';
      if (hasWebGL2Api) {
        const detail = creationReason ? ` (${creationReason})` : '';
        throw new Error(
          `The browser temporarily blocked WebGL2 graphics for this tab${detail}. Refresh the browser tab or click Retry Graphics to reset the GPU session.`
        );
      }
      throw new Error('WebGL2 is not supported on this device or browser.');
    }
    this.gl = gl;
    // Cap single-pass FBOs & direct WebGL canvas backbuffers to 4096px max so no device
    // (especially iPadOS/iOS unified memory) ever allocates 3×8K FBOs + 8K double-buffered canvas (~1.5 GB).
    // 8K (8192×8192) always renders via the seamless 4×4 chunked pipeline into a genuine 4×4096 GPU atlas!
    const hwMaxTex = (gl.getParameter(gl.MAX_TEXTURE_SIZE) as number) || 4096;
    const hwMaxRb = (gl.getParameter(gl.MAX_RENDERBUFFER_SIZE) as number) || hwMaxTex;
    const hwMaxVp = gl.getParameter(gl.MAX_VIEWPORT_DIMS) as Int32Array | number[] | null;
    const hwMaxVpDim = hwMaxVp
      ? Math.min(hwMaxVp[0] || hwMaxTex, hwMaxVp[1] || hwMaxTex)
      : hwMaxTex;
    this.maxTextureSize = Math.min(4096, hwMaxTex, hwMaxRb, hwMaxVpDim);
    this.emptyVao = gl.createVertexArray();
    // Match `layout(location = 0) in uint aPackedInst` when emptyVao is bound (tile = false)
    gl.vertexAttribI4ui(0, 0, 0, 0, 0);

    // Compile lightweight core startup shaders eagerly; style-specific, PBR, downsample,
    // and playback programs compile lazily on first use to prevent GPU watchdog timeouts!
    this.terrainProg = createProgram(gl, FULLSCREEN_VS, TERRAIN_FS);
    this.groundProg = createProgram(gl, FULLSCREEN_VS, GROUND_FS);
    this.cloverProg = createProgram(gl, CLOVER_VS, CLOVER_FS);
    this.compositeColorStdProg = createProgram(gl, FULLSCREEN_VS, COMPOSITE_COLOR_STD_FS);

    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.DITHER);
  }

  public getMaxResolution(): number {
    // Any WebGL2 GPU supporting 4096px textures supports true genuine 8K via our 4×4096 tiled GPU atlas
    return this.maxTextureSize >= 4096 ? 8192 : this.maxTextureSize;
  }

  public isTiled8kResolution(resolution: number): boolean {
    return resolution > this.maxTextureSize;
  }

  public isTiledAtlasActive(): boolean {
    return this.tiledAtlasActive;
  }

  private buildTiledAtlasSig(
    style: TextureStyle,
    p: GrassParams,
    resolution: number,
    seed: number,
    tile: boolean,
    anim?: AnimationRenderState
  ): string {
    const animTag = anim?.active ? `1:${Math.round((anim.phase ?? 0) * 10000)}` : '0';
    return `${style}|${resolution}|${seed}|${tile ? 1 : 0}|${animTag}|${JSON.stringify(p)}`;
  }

  public hasTiledAtlasFor(
    resolution: number,
    channel: PbrMapChannel,
    splitChannel?: PbrMapChannel | null
  ): boolean {
    if (this.bakedMode === 'tiled8k') return false;
    if (!this.tiledAtlasActive || !this.tiledAtlasComplete || !this.tiledAtlasQuads) return false;
    if (this.tiledAtlasSize !== resolution) return false;
    if (this.tiledAtlasChannel !== channel) return false;
    const wantSplit = splitChannel ?? null;
    if (wantSplit && this.tiledAtlasSplitChannel !== wantSplit) return false;
    return true;
  }

  public setViewportCamera(camera: ViewportCameraState): void {
    this.viewportCamera = camera;

    if (!this.bakedOnScreen) {
      // A live render replaced the baked loop: zooming must not bring an old baked frame back
    } else if (this.bakedMode === 'tiled8k' && this.bakedTiled8kOverviewIdx >= 0) {
      const idx = this.bakedTiled8kOverviewIdx;
      const mask = this.getVisibleAtlasQuadrantMask(this.lastTiledView.tileGrid);
      if (
        this.isTiled8kQuadsNeeded(this.lastTiledView.tileGrid) &&
        !this.areAtlasQuadsReadyForFrame(idx, mask)
      ) {
        this.bakedTiled8kPendingQuadsIdx = idx;
        this.bakedTiled8kPendingQuadMask = mask;
        void this.pumpBakedTiled8kQuadsDecode();
      }
    } else if (this.bakedMode === 'stream' && this.bakedLastPresentedIdx >= 0) {
      const idx = this.bakedLastPresentedIdx;
      const needFull = this.isStreamFullResNeeded(this.bakedLastView.tileGrid);
      if (needFull && this.bakedStreamCurrentIdx !== idx) {
        this.bakedStreamPendingIdx = idx;
        void this.pumpBakedStreamDecode();
      }
      const tex =
        needFull && this.bakedStreamCurrentIdx === idx && this.bakedStreamTex
          ? this.bakedStreamTex
          : (this.bakedStreamProxyTexs[idx] ?? this.bakedStreamTex);
      if (tex) {
        const texRes = tex === this.bakedStreamTex ? this.bakedResolution : this.bakedStreamProxyRes;
        const desiredSize = this.computePlaybackCanvasSize(this.bakedLastView.tileGrid, texRes);
        if (
          this.canvas.width !== desiredSize ||
          this.canvas.height !== desiredSize ||
          (needFull && tex === this.bakedStreamTex)
        ) {
          this.drawPlaybackTexture(tex, this.bakedLastView, texRes);
        }
      }
    } else if (
      this.bakedMode === 'gpu' &&
      this.bakedLastPresentedIdx >= 0 &&
      this.bakedResolution >= 1536
    ) {
      const tex = this.bakedFrames[this.bakedLastPresentedIdx];
      if (tex) {
        const desiredSize = this.computePlaybackCanvasSize(
          this.bakedLastView.tileGrid,
          this.bakedResolution
        );
        if (this.canvas.width !== desiredSize || this.canvas.height !== desiredSize) {
          this.drawPlaybackTexture(tex, this.bakedLastView, this.bakedResolution);
        }
      }
    }

    if (this.tiledAtlasActive && (this.tiledAtlasReady || this.tiledShowingSinglePreview)) {
      this.presentTiledAtlas(this.lastTiledView);
    }
  }

  /** True while a slider-drag preview is still rendering and should be allowed to finish */
  public hasInteractiveJob(): boolean {
    return this.activeJob?.interactive ?? false;
  }

  /** True when the cached GPU layers fully match these settings (nothing stale, partial or running) */
  public isRenderCurrent(
    style: TextureStyle,
    p: GrassParams,
    resolution: TextureResolution,
    seed: number,
    tile: boolean,
    view: RenderViewOptions
  ): boolean {
    if (this.disposed || this.activeJob || this.tiledJobActive) return false;
    if (resolution > this.maxTextureSize) {
      return (
        this.hasTiledAtlasFor(resolution, view.mapChannel ?? 'albedo', view.splitChannel) &&
        this.tiledAtlasParamsSig ===
          this.buildTiledAtlasSig(style, p, resolution, seed, tile, view.anim)
      );
    }
    return (
      this.hasTerrain &&
      this.hasGround &&
      this.hasGrass &&
      this.hasClover &&
      this.currentWorkRes === Math.max(512, resolution) &&
      this.currentStyle === style &&
      this.currentSeed === seed &&
      this.currentTile === tile &&
      this.collectDirtyLayerScopes(p).size === 0 &&
      this.grassPose === grassPoseKey(p, view.anim) &&
      this.plantPose === plantPoseKey(p, view.anim) &&
      this.grassSurface === grassSurfaceKey(style, p, view.anim)
    );
  }

  /** Scopes whose cached layers were rendered with different params than `p` */
  private collectDirtyLayerScopes(p: GrassParams): Set<LayerDirtyScope> {
    const scopes = new Set<LayerDirtyScope>();
    const baked = this.layerParams;
    if (!baked) {
      scopes.add('terrain');
      return scopes;
    }
    for (const [key, scope] of LAYER_PARAM_SCOPES) {
      if (baked[key] !== p[key]) scopes.add(scope);
    }
    return scopes;
  }

  private tuneFrameBudget(frameMs: number): void {
    if (this.constrainedGpu) return;
    if (frameMs < 24) {
      this.frameBudgetScale = Math.min(4, this.frameBudgetScale * 1.4);
    } else if (frameMs > 45) {
      this.frameBudgetScale = Math.max(1, this.frameBudgetScale * 0.65);
    }
  }

  public getCurrentWorkResolution(): number {
    if (this.tiledAtlasActive && this.tiledAtlasComplete && this.tiledAtlasSize > 0) {
      return this.tiledAtlasSize;
    }
    return this.currentWorkRes;
  }

  private getLoc(prog: WebGLProgram, name: string): WebGLUniformLocation | null {
    let map = this.uniformCache.get(prog);
    if (!map) {
      map = new Map();
      this.uniformCache.set(prog, map);
    }
    if (!map.has(name)) {
      map.set(name, this.gl.getUniformLocation(prog, name));
    }
    return map.get(name) ?? null;
  }

  private releaseLayerTargets(): void {
    const gl = this.gl;
    if (!gl.isContextLost()) {
      deleteRenderTarget(gl, this.groundRT);
      deleteRenderTarget(gl, this.grassRT);
      deleteRenderTarget(gl, this.cloverRT);
      deleteRenderTarget(gl, this.compositeTempRT);
    }
    this.groundRT = null;
    this.grassRT = null;
    this.cloverRT = null;
    this.compositeTempRT = null;
    this.currentWorkRes = 0;
    this.hasGround = false;
    this.hasGrass = false;
    this.hasClover = false;
  }

  private ensureTargets(workRes: number, tile: boolean, cloverFullRes = true): boolean {
    const gl = this.gl;
    const clampedRes = Math.max(256, Math.min(workRes, this.maxTextureSize));
    const desiredCloverSize = cloverFullRes ? clampedRes : 4;
    const wrapMode = tile ? gl.REPEAT : gl.CLAMP_TO_EDGE;
    let reallocated = false;

    if (!this.terrainRT) {
      const terrainRes = this.constrainedGpu ? 512 : 1024;
      this.terrainRT = createRenderTarget(gl, terrainRes, wrapMode, gl.LINEAR);
      this.hasTerrain = false;
    } else {
      gl.bindTexture(gl.TEXTURE_2D, this.terrainRT.tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);
    }

    if (!this.weatherNoiseRT) {
      this.weatherNoiseRT = createRenderTarget(gl, 512, wrapMode, gl.LINEAR);
      this.hasWeatherNoise = false;
    } else {
      gl.bindTexture(gl.TEXTURE_2D, this.weatherNoiseRT.tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);
    }

    if (!this.flowMapRT) {
      this.flowMapRT = createRenderTarget(gl, 512, wrapMode, gl.LINEAR);
      this.hasFlowMap = false;
    } else {
      gl.bindTexture(gl.TEXTURE_2D, this.flowMapRT.tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);
    }

    if (this.currentWorkRes !== clampedRes || !this.groundRT || !this.grassRT) {
      deleteRenderTarget(gl, this.groundRT);
      deleteRenderTarget(gl, this.grassRT);
      deleteRenderTarget(gl, this.cloverRT);
      deleteRenderTarget(gl, this.compositeTempRT);
      this.groundRT = null;
      this.grassRT = null;
      this.cloverRT = null;
      this.compositeTempRT = null;

      this.groundRT = createRenderTarget(gl, clampedRes, wrapMode, gl.LINEAR);
      this.grassRT = createRenderTarget(gl, clampedRes, wrapMode, gl.LINEAR);
      this.cloverRT = createRenderTarget(gl, desiredCloverSize, wrapMode, gl.LINEAR);
      if (desiredCloverSize === 4) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.cloverRT.fbo);
        gl.viewport(0, 0, 4, 4);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      }

      this.currentWorkRes = clampedRes;
      this.hasGround = false;
      this.hasGrass = false;
      this.hasClover = false;
      reallocated = true;
    } else {
      if (!this.cloverRT || this.cloverRT.size !== desiredCloverSize) {
        deleteRenderTarget(gl, this.cloverRT);
        this.cloverRT = createRenderTarget(gl, desiredCloverSize, wrapMode, gl.LINEAR);
        if (desiredCloverSize === 4) {
          gl.bindFramebuffer(gl.FRAMEBUFFER, this.cloverRT.fbo);
          gl.viewport(0, 0, 4, 4);
          gl.clearColor(0, 0, 0, 0);
          gl.clear(gl.COLOR_BUFFER_BIT);
          gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        }
        this.hasClover = false;
      }
      for (const rt of [this.groundRT, this.grassRT, this.cloverRT]) {
        gl.bindTexture(gl.TEXTURE_2D, rt.tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);
      }
      if (this.compositeTempRT) {
        gl.bindTexture(gl.TEXTURE_2D, this.compositeTempRT.tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);
      }
    }

    gl.bindTexture(gl.TEXTURE_2D, null);
    return reallocated;
  }

  private ensureCompositeTempTarget(size: number, tile: boolean): RenderTarget | null {
    const gl = this.gl;
    const clamped = Math.max(64, Math.min(size, this.maxTextureSize));
    const wrapMode = tile ? gl.REPEAT : gl.CLAMP_TO_EDGE;

    if (!this.compositeTempRT || this.compositeTempRT.size !== clamped) {
      deleteRenderTarget(gl, this.compositeTempRT);
      const tex = gl.createTexture();
      const fbo = gl.createFramebuffer();
      if (!tex || !fbo) return null;

      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, clamped, clamped, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);

      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.bindTexture(gl.TEXTURE_2D, null);

      this.compositeTempRT = { fbo, tex, size: clamped };
    } else {
      gl.bindTexture(gl.TEXTURE_2D, this.compositeTempRT.tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);
      gl.bindTexture(gl.TEXTURE_2D, null);
    }

    return this.compositeTempRT;
  }

  private computeSunVectors(p: GrassParams) {
    const sunAz = (p.sunAngle * Math.PI) / 180;
    const sunEl = (p.sunElevation * Math.PI) / 180;
    const sunLx = Math.cos(sunAz) * Math.cos(sunEl);
    const sunLy = -Math.sin(sunAz) * Math.cos(sunEl);
    const sunLz = Math.sin(sunEl);

    const shadowRad = ((p.sunAngle + 180) * Math.PI) / 180;
    const sunShX = Math.cos(shadowRad);
    const sunShY = -Math.sin(shadowRad);
    const elevTan = Math.tan(sunEl);
    const shadowScale = (1 / Math.max(0.25, elevTan)) * p.shadowLength * 0.52;

    return { sunLx, sunLy, sunLz, sunShX, sunShY, shadowScale };
  }

  private getCombinedRelief(p: GrassParams): number {
    const lg = p.largeTerrainRelief / 100;
    const sm = p.terrainRelief / 100;
    const mc = (p.terrainMicroBump / 100) * 0.65;
    return Math.min(1, Math.max(lg, sm, mc) + Math.min(lg, sm) * 0.35 + mc * 0.2);
  }

  private computeSlices(
    p: GrassParams,
    style: TextureStyle
  ): { slices: SliceSpec[]; totalBlades: number } {
    let numSlices = Math.round(p.depthSlices);
    let densityMul = 1.0;

    if (style === 'painterly') {
      // Painterly oil: fewer, bolder brushstrokes scaling cleanly with thick brush sizes up to 4.5x
      numSlices = Math.max(4, Math.min(8, Math.round(numSlices * 0.65)));
      const brushComp = 1.0 / Math.pow(Math.max(0.75, p.oilBrushScale), 1.08);
      densityMul = 0.46 * brushComp;
    } else if (style === 'stylized') {
      // Stylized anime / cartoon: bold graphic ribbon clumps that scale smoothly with Blade Boldness
      numSlices = Math.max(4, Math.min(10, Math.round(numSlices * 0.72)));
      const chunkComp = 1.0 / (1.0 + (p.stylizedChunkiness / 100) * 0.52);
      densityMul = 0.62 * chunkComp;
    } else {
      // Unified Raw botanical detail (resolution-independent so 8K -> 16px stays 100% consistent)
      numSlices = Math.max(4, Math.min(18, numSlices));
      densityMul = 1.04;
    }

    const baseBladeTarget = Math.max(
      1200,
      Math.round(220000 * (p.density / 100) * densityMul)
    );

    const slices: SliceSpec[] = [];
    let totalWeight = 0;
    for (let s = 0; s < numSlices; s++) {
      const z = (s + 0.5) / numSlices;
      totalWeight += 1.15 - z * 0.45;
    }

    const contrast = p.rootTipContrast / 100;
    const aoFactor = p.rootAO / 100;
    const shBaseAlpha =
      (p.shadowOpacity / 100) *
      (style === 'painterly' ? 0.36 : style === 'stylized' ? 0.4 : 0.42);

    let totalBlades = 0;
    for (let s = 0; s < numSlices; s++) {
      const z = (s + 0.5) / numSlices;
      const w = 1.15 - z * 0.45;
      const count = Math.max(80, Math.round(baseBladeTarget * (w / totalWeight)));
      totalBlades += count;

      const layerBaseT = Math.max(
        0.02,
        z * (0.62 + (1 - aoFactor) * 0.25) - aoFactor * 0.14
      );
      const span = 0.16 + contrast * 0.44;
      const tBase = Math.max(0.02, layerBaseT);
      const tMid = Math.min(0.96, tBase + span * 0.52);
      const tTip = Math.min(1.0, tBase + span);

      slices.push({
        z,
        count,
        tBase,
        tMid,
        tTip,
        lenMul: 0.78 + z * 0.32,
        wMul: 1.18 - z * 0.44,
        shadow:
          s === 0 ? 0 : shBaseAlpha * (0.45 + Math.sin(z * Math.PI) * 0.55),
      });
    }

    return { slices, totalBlades };
  }

  // -----------------------------------------------------------------------
  // PASS 1: Terrain Heightmap (512×512, <0.5ms)
  // -----------------------------------------------------------------------
  private renderTerrainPass(
    p: GrassParams,
    seed: number,
    tile: boolean
  ): void {
    const gl = this.gl;
    if (!this.terrainRT) return;

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.terrainRT.fbo);
    gl.viewport(0, 0, this.terrainRT.size, this.terrainRT.size);
    gl.disable(gl.BLEND);

    gl.useProgram(this.terrainProg);
    gl.uniform1ui(this.getLoc(this.terrainProg, 'uSeed'), seed >>> 0);
    gl.uniform1i(this.getLoc(this.terrainProg, 'uTile'), tile ? 1 : 0);
    gl.uniform1f(this.getLoc(this.terrainProg, 'uLargeRelief'), p.largeTerrainRelief / 100);
    gl.uniform1f(this.getLoc(this.terrainProg, 'uLargeScale'), p.largeTerrainScale);
    gl.uniform1f(this.getLoc(this.terrainProg, 'uSmallRelief'), p.terrainRelief / 100);
    gl.uniform1f(this.getLoc(this.terrainProg, 'uSmallScale'), p.terrainScale);
    gl.uniform1f(this.getLoc(this.terrainProg, 'uMicro'), p.terrainMicroBump / 100);

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.hasTerrain = true;
  }

  // -----------------------------------------------------------------------
  // PASS 1B: Cached Weather Noise LUT (512×512, baked once per seed/tile)
  // -----------------------------------------------------------------------
  private ensureWeatherNoise(seed: number, tile: boolean): void {
    const gl = this.gl;
    if (!this.weatherNoiseRT) return;
    if (this.hasWeatherNoise && this.weatherNoiseSeed === seed && this.weatherNoiseTile === tile) {
      return;
    }
    if (!this.weatherNoiseProg) {
      this.weatherNoiseProg = createProgram(gl, FULLSCREEN_VS, WEATHER_NOISE_FS);
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.weatherNoiseRT.fbo);
    gl.viewport(0, 0, this.weatherNoiseRT.size, this.weatherNoiseRT.size);
    gl.disable(gl.BLEND);

    gl.useProgram(this.weatherNoiseProg);
    gl.uniform1ui(this.getLoc(this.weatherNoiseProg, 'uSeed'), seed >>> 0);
    gl.uniform1i(this.getLoc(this.weatherNoiseProg, 'uTile'), tile ? 1 : 0);

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    this.hasWeatherNoise = true;
    this.weatherNoiseSeed = seed;
    this.weatherNoiseTile = tile;
  }

  // -----------------------------------------------------------------------
  // PASS 1C: Cached Organic Flow LUT (512×512, <0.15ms, baked once per seed/tile/freq)
  // -----------------------------------------------------------------------
  private ensureFlowMap(seed: number, tile: boolean, flowFreq: number): void {
    const gl = this.gl;
    if (!this.flowMapRT) return;
    if (
      this.hasFlowMap &&
      this.flowMapSeed === seed &&
      this.flowMapTile === tile &&
      this.flowMapFreq === flowFreq
    ) {
      return;
    }
    if (!this.flowNoiseProg) {
      this.flowNoiseProg = createProgram(gl, FULLSCREEN_VS, FLOW_NOISE_FS);
    }

    const wrapMode = tile ? gl.REPEAT : gl.CLAMP_TO_EDGE;
    gl.bindTexture(gl.TEXTURE_2D, this.flowMapRT.tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);
    gl.bindTexture(gl.TEXTURE_2D, null);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.flowMapRT.fbo);
    gl.viewport(0, 0, this.flowMapRT.size, this.flowMapRT.size);
    gl.disable(gl.BLEND);

    gl.useProgram(this.flowNoiseProg);
    gl.uniform1ui(this.getLoc(this.flowNoiseProg, 'uSeed'), seed >>> 0);
    gl.uniform1i(this.getLoc(this.flowNoiseProg, 'uTile'), tile ? 1 : 0);
    gl.uniform1f(this.getLoc(this.flowNoiseProg, 'uFlowFreq'), flowFreq);

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    this.hasFlowMap = true;
    this.flowMapSeed = seed;
    this.flowMapTile = tile;
    this.flowMapFreq = flowFreq;
  }

  // -----------------------------------------------------------------------
  // COMPACT TOROIDAL INSTANCE PACKING (Border-Only Seamless Wrapping)
  // Emits (bladeId, wrapIdx) in exact bladeId & wrapIdx order so blending and
  // visuals are 100% identical to 9x brute-force tiling at ~1.2x GPU cost!
  // -----------------------------------------------------------------------
  private computeGrassWrapMargins(
    p: GrassParams,
    style: TextureStyle,
    animActive: boolean
  ): [number, number, number, number] {
    const { sunShX, sunShY, shadowScale } = this.computeSunVectors(p);
    const lenBaseUV = (16.5 * p.bladeLength * p.grassScale) / 1024;
    const widthBaseUV = (1.05 * p.bladeWidth * p.grassScale) / 1024;
    const lenVar = p.lengthVar / 100;

    let maxLenUV = lenBaseUV * (1 + 0.675 * lenVar) * 1.12 * 1.15 * 1.18;
    if (style === 'painterly') {
      maxLenUV *= 1.35 * Math.max(1, 0.76 + 0.24 * p.oilBrushScale);
    } else if (style === 'stylized') {
      maxLenUV *= 1.25 * (1 + (p.stylizedChunkiness / 100) * 0.35);
    }

    const animCurveAdd = animActive
      ? ((p.animWindGust ?? 50) / 100) * 0.34 +
        ((p.animBladeFlutter ?? 38) / 100) * 0.52 +
        ((p.animWindSwirl ?? 22) / 100) * 0.18
      : 0;
    const maxLatMul =
      (p.bladeCurvature / 100) * 0.95 + (p.bladeSBend / 100) * 0.65 + animCurveAdd;
    const bladeSpanMul = Math.hypot(1.14, maxLatMul);
    const extraArtWidth =
      style === 'painterly'
        ? widthBaseUV * 10 * Math.max(1, p.oilBrushScale)
        : style === 'stylized'
          ? widthBaseUV * 8 * (1 + (p.stylizedChunkiness / 100) * 0.85)
          : 0;
    const bladeReach = maxLenUV * bladeSpanMul + widthBaseUV * 6 + extraArtWidth;
    const maxShadowLen = p.shadowOpacity > 0 ? maxLenUV * shadowScale * 1.55 : 0;

    const safety = 0.004;
    const mLeft = Math.min(1.0, bladeReach + Math.max(0, -sunShX * maxShadowLen) + safety);
    const mRight = Math.min(1.0, bladeReach + Math.max(0, sunShX * maxShadowLen) + safety);
    const mBottom = Math.min(1.0, bladeReach + Math.max(0, -sunShY * maxShadowLen) + safety);
    const mTop = Math.min(1.0, bladeReach + Math.max(0, sunShY * maxShadowLen) + safety);
    return [mLeft, mRight, mBottom, mTop];
  }

  private ensurePackedGrassVao(): boolean {
    const gl = this.gl;
    if (this.packedGrassVao && this.packedGrassBuf) return true;
    const vao = gl.createVertexArray();
    const buf = gl.createBuffer();
    if (!vao || !buf) {
      if (vao) gl.deleteVertexArray(vao);
      if (buf) gl.deleteBuffer(buf);
      return false;
    }
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(0, 1);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    this.packedGrassVao = vao;
    this.packedGrassBuf = buf;
    return true;
  }

  private ensurePackedCloverVao(): boolean {
    const gl = this.gl;
    if (this.packedCloverVao && this.packedCloverBuf) return true;
    const vao = gl.createVertexArray();
    const buf = gl.createBuffer();
    if (!vao || !buf) {
      if (vao) gl.deleteVertexArray(vao);
      if (buf) gl.deleteBuffer(buf);
      return false;
    }
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(0, 1);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    this.packedCloverVao = vao;
    this.packedCloverBuf = buf;
    return true;
  }

  private ensurePackedGrassInstances(
    p: GrassParams,
    style: TextureStyle,
    slices: SliceSpec[],
    seed: number,
    uvRect: [number, number, number, number],
    animActive: boolean,
    tile = true
  ): PackedGrassData | null {
    if (!this.ensurePackedGrassVao()) return null;

    const [mL, mR, mB, mT] = this.computeGrassWrapMargins(p, style, animActive);
    // Keep tuft anchor grid fixed (independent of grassScale) so scaling blades never re-seeds or teleports tufts!
    const tuftCells = 64;
    const tuftRadMax = (1 / tuftCells) * 0.58 * p.tuftSpread;
    const baseTuftProb = p.tuftClustering / 100;
    const chunkiness = p.stylizedChunkiness / 100;
    const effectiveTuftProb =
      style === 'stylized'
        ? baseTuftProb + (Math.min(1, baseTuftProb + 0.22) - baseTuftProb) * chunkiness
        : baseTuftProb;
    const effectiveRadMax =
      style === 'stylized' ? tuftRadMax * (1 - chunkiness * 0.28) : tuftRadMax;

    let countSig = `${slices.length}:`;
    let totalBlades = 0;
    for (let s = 0; s < slices.length; s++) {
      countSig += `${slices[s].count},`;
      totalBlades += slices[s].count;
    }
    const cacheKey = `${seed >>> 0}|${tile ? 1 : 0}|${style}|${tuftCells}|${effectiveTuftProb.toFixed(5)}|${effectiveRadMax.toFixed(6)}|${countSig}|${uvRect[0].toFixed(4)},${uvRect[1].toFixed(4)},${uvRect[2].toFixed(4)},${uvRect[3].toFixed(4)}`;

    if (this.packedGrassData && this.packedGrassCacheKey === cacheKey) {
      const [cL, cR, cB, cT] = this.packedGrassCachedMargins;
      if (
        mL <= cL &&
        mR <= cR &&
        mB <= cB &&
        mT <= cT &&
        cL - mL < 0.06 &&
        cR - mR < 0.06 &&
        cB - mB < 0.06 &&
        cT - mT < 0.06
      ) {
        return this.packedGrassData;
      }
    }

    // Add tiny hysteresis pad so slight sun/shadow tweaks hit the GPU buffer cache without rebuild
    const pad = 0.004;
    const effL = Math.min(1.0, mL + pad);
    const effR = Math.min(1.0, mR + pad);
    const effB = Math.min(1.0, mB + pad);
    const effT = Math.min(1.0, mT + pad);

    const seedU = seed >>> 0;
    const totalCells = tuftCells * tuftCells;
    const tuftX = new Float32Array(totalCells);
    const tuftY = new Float32Array(totalCells);
    const tuftBorder = new Uint8Array(totalCells);

    const isFullTile =
      uvRect[0] <= 0.0001 &&
      uvRect[1] <= 0.0001 &&
      uvRect[2] >= 0.9999 &&
      uvRect[3] >= 0.9999;

    const minU = uvRect[0];
    const maxU = uvRect[0] + uvRect[2];
    const minV = uvRect[1];
    const maxV = uvRect[1] + uvRect[3];

    const seamEps = 0.0015;
    const minInnerX = effL + effectiveRadMax + seamEps;
    const maxInnerX = 1 - effR - effectiveRadMax - seamEps;
    const minInnerY = effB + effectiveRadMax + seamEps;
    const maxInnerY = 1 - effT - effectiveRadMax - seamEps;

    const tuftSeedTerm = Math.imul((seedU + 307) >>> 0, 2246822519);
    for (let gy = 0; gy < tuftCells; gy++) {
      const gyTerm = Math.imul(gy, 668265263) + tuftSeedTerm;
      const rowOff = gy * tuftCells;
      for (let gx = 0; gx < tuftCells; gx++) {
        const th0 = pcgHash32((Math.imul(gx, 374761393) + gyTerm) >>> 0);
        const th1 = pcgHash32((th0 + 17) >>> 0);
        const tx = (gx + 0.08 + (th0 & 0xffffff) * INV_2_24 * 0.84) / tuftCells;
        const ty = (gy + 0.08 + (th1 & 0xffffff) * INV_2_24 * 0.84) / tuftCells;
        const idx = rowOff + gx;
        tuftX[idx] = tx;
        tuftY[idx] = ty;
        tuftBorder[idx] =
          tx <= minInnerX || tx >= maxInnerX || ty <= minInnerY || ty >= maxInnerY ? 1 : 0;
      }
    }

    const estCapacity = Math.max(4096, Math.ceil(totalBlades * (isFullTile ? 1.5 : 0.75)));
    if (!this.packedGrassCpu || this.packedGrassCpu.length < estCapacity) {
      this.packedGrassCpu = new Uint32Array(estCapacity);
    }
    let out = this.packedGrassCpu;

    const ensureOutSpace = (needed: number) => {
      if (needed <= out.length) return;
      const grown = new Uint32Array(Math.max(out.length * 2, needed + 65536));
      grown.set(out);
      out = grown;
      this.packedGrassCpu = grown;
    };

    const sliceOffsets = new Uint32Array(slices.length);
    const sliceCounts = new Uint32Array(slices.length);
    let writeIdx = 0;

    const tuftProbU = Math.round(effectiveTuftProb * 16777216);
    const xMinU = Math.floor((effL + seamEps) * 16777216);
    const xMaxU = Math.ceil((1 - effR - seamEps) * 16777216);
    const yMinU = Math.floor((effB + seamEps) * 16777216);
    const yMaxU = Math.ceil((1 - effT - seamEps) * 16777216);
    const seedPart = Math.imul(seedU, 747796405);

    if (isFullTile) {
      for (let s = 0; s < slices.length; s++) {
        sliceOffsets[s] = writeIdx;
        const sliceCount = slices[s].count;
        const sPart = (Math.imul(s, 1013904223) + seedPart) >>> 0;

        for (let i = 0; i < sliceCount; i++) {
          if (writeIdx + 9 > out.length) ensureOutSpace(writeIdx + 9);
          out[writeIdx++] = i;

          const bh = pcgHash32((Math.imul(i, 1664525) + sPart) >>> 0);
          const h1 = pcgHash32((bh + 1) >>> 0) & 0xffffff;
          const h2 = pcgHash32((bh + 2) >>> 0) & 0xffffff;

          const nearTuftBoundary = Math.abs(h1 - tuftProbU) <= 16;

          if (h1 < tuftProbU && !nearTuftBoundary) {
            const ti = Math.min(totalCells - 1, ((h2 * INV_2_24) * totalCells) | 0);
            if (tuftBorder[ti] === 0) continue;

            const rPosB = (pcgHash32((bh + 3) >>> 0) & 0xffffff) * INV_2_24;
            const rAng = (pcgHash32((bh + 4) >>> 0) & 0xffffff) * INV_2_24 * TAU;
            const dist = Math.sqrt(rPosB) * effectiveRadMax;
            let px = tuftX[ti] + Math.cos(rAng) * dist;
            let py = tuftY[ti] + Math.sin(rAng) * dist;
            px -= Math.floor(px);
            if (px >= 1) px = 0;
            py -= Math.floor(py);
            if (py >= 1) py = 0;

            const nPX = px <= effL || px >= 1 - seamEps;
            const nNX = px >= 1 - effR || px <= seamEps;
            const nPY = py <= effB || py >= 1 - seamEps;
            const nNY = py >= 1 - effT || py <= seamEps;
            if (nPX) out[writeIdx++] = i | (1 << 28);
            if (nNX) out[writeIdx++] = i | (2 << 28);
            if (nPY) out[writeIdx++] = i | (3 << 28);
            if (nNY) out[writeIdx++] = i | (4 << 28);
            if (nPX && nPY) out[writeIdx++] = i | (5 << 28);
            if (nNX && nPY) out[writeIdx++] = i | (6 << 28);
            if (nPX && nNY) out[writeIdx++] = i | (7 << 28);
            if (nNX && nNY) out[writeIdx++] = i | (8 << 28);
          } else if (h1 >= tuftProbU && !nearTuftBoundary) {
            const h3 = pcgHash32((bh + 3) >>> 0) & 0xffffff;
            if (h2 > xMinU && h2 < xMaxU && h3 > yMinU && h3 < yMaxU) continue;

            const px = h2 * INV_2_24;
            const py = h3 * INV_2_24;
            const nPX = px <= effL || px >= 1 - seamEps;
            const nNX = px >= 1 - effR || px <= seamEps;
            const nPY = py <= effB || py >= 1 - seamEps;
            const nNY = py >= 1 - effT || py <= seamEps;
            if (nPX) out[writeIdx++] = i | (1 << 28);
            if (nNX) out[writeIdx++] = i | (2 << 28);
            if (nPY) out[writeIdx++] = i | (3 << 28);
            if (nNY) out[writeIdx++] = i | (4 << 28);
            if (nPX && nPY) out[writeIdx++] = i | (5 << 28);
            if (nNX && nPY) out[writeIdx++] = i | (6 << 28);
            if (nPX && nNY) out[writeIdx++] = i | (7 << 28);
            if (nNX && nNY) out[writeIdx++] = i | (8 << 28);
          } else {
            // Exact boundary guard (~1 in 100k blades): union of tuft & scatter wraps
            const rPosA = h2 * INV_2_24;
            const rPosB = (pcgHash32((bh + 3) >>> 0) & 0xffffff) * INV_2_24;
            const ti = Math.min(totalCells - 1, (rPosA * totalCells) | 0);
            const rAng = (pcgHash32((bh + 4) >>> 0) & 0xffffff) * INV_2_24 * TAU;
            const dist = Math.sqrt(rPosB) * effectiveRadMax;
            let tx = tuftX[ti] + Math.cos(rAng) * dist;
            let ty = tuftY[ti] + Math.sin(rAng) * dist;
            tx -= Math.floor(tx);
            if (tx >= 1) tx = 0;
            ty -= Math.floor(ty);
            if (ty >= 1) ty = 0;

            const nPX = tx <= effL || tx >= 1 - seamEps || rPosA <= effL || rPosA >= 1 - seamEps;
            const nNX = tx >= 1 - effR || tx <= seamEps || rPosA >= 1 - effR || rPosA <= seamEps;
            const nPY = ty <= effB || ty >= 1 - seamEps || rPosB <= effB || rPosB >= 1 - seamEps;
            const nNY = ty >= 1 - effT || ty <= seamEps || rPosB >= 1 - effT || rPosB <= seamEps;
            if (nPX) out[writeIdx++] = i | (1 << 28);
            if (nNX) out[writeIdx++] = i | (2 << 28);
            if (nPY) out[writeIdx++] = i | (3 << 28);
            if (nNY) out[writeIdx++] = i | (4 << 28);
            if (nPX && nPY) out[writeIdx++] = i | (5 << 28);
            if (nNX && nPY) out[writeIdx++] = i | (6 << 28);
            if (nPX && nNY) out[writeIdx++] = i | (7 << 28);
            if (nNX && nNY) out[writeIdx++] = i | (8 << 28);
          }
        }
        sliceCounts[s] = writeIdx - sliceOffsets[s];
      }
    } else {
      // Sub-quadrant (8K 2×2 export): cull to ONLY blades & wrapped copies intersecting uvRect!
      for (let s = 0; s < slices.length; s++) {
        sliceOffsets[s] = writeIdx;
        const sliceCount = slices[s].count;
        const sPart = (Math.imul(s, 1013904223) + seedPart) >>> 0;

        for (let i = 0; i < sliceCount; i++) {
          if (writeIdx + 9 > out.length) ensureOutSpace(writeIdx + 9);

          const bh = pcgHash32((Math.imul(i, 1664525) + sPart) >>> 0);
          const h1 = pcgHash32((bh + 1) >>> 0) & 0xffffff;
          const h2 = pcgHash32((bh + 2) >>> 0) & 0xffffff;
          const h3 = pcgHash32((bh + 3) >>> 0) & 0xffffff;
          const rPosA = h2 * INV_2_24;
          const rPosB = h3 * INV_2_24;

          let px: number;
          let py: number;
          if (h1 < tuftProbU) {
            const ti = Math.min(totalCells - 1, (rPosA * totalCells) | 0);
            const rAng = (pcgHash32((bh + 4) >>> 0) & 0xffffff) * INV_2_24 * TAU;
            const dist = Math.sqrt(rPosB) * effectiveRadMax;
            px = tuftX[ti] + Math.cos(rAng) * dist;
            py = tuftY[ti] + Math.sin(rAng) * dist;
            px -= Math.floor(px);
            if (px >= 1) px = 0;
            py -= Math.floor(py);
            if (py >= 1) py = 0;
          } else {
            px = rPosA;
            py = rPosB;
          }

          if (!tile) {
            if (px + effR >= minU && px - effL <= maxU && py + effT >= minV && py - effB <= maxV) {
              out[writeIdx++] = i;
            }
            continue;
          }

          const nearXSeam = px <= seamEps || px >= 1 - seamEps;
          const nearYSeam = py <= seamEps || py >= 1 - seamEps;

          const x0 = (px + effR >= minU && px - effL <= maxU) || (nearXSeam && (effR >= minU && 1 - effL <= maxU));
          const xP = (px + 1 + effR >= minU && px + 1 - effL <= maxU) || (nearXSeam && (1 + effR >= minU && 1 - effL <= maxU));
          const xN = (px - 1 + effR >= minU && px - 1 - effL <= maxU) || (nearXSeam && (effR >= minU && -effL <= maxU));

          if (!x0 && !xP && !xN) continue;

          const y0 = (py + effT >= minV && py - effB <= maxV) || (nearYSeam && (effT >= minV && 1 - effB <= maxV));
          const yP = (py + 1 + effT >= minV && py + 1 - effB <= maxV) || (nearYSeam && (1 + effT >= minV && 1 - effB <= maxV));
          const yN = (py - 1 + effT >= minV && py - 1 - effB <= maxV) || (nearYSeam && (effT >= minV && -effB <= maxV));

          if (!y0 && !yP && !yN) continue;

          if (x0 && y0) out[writeIdx++] = i;
          if (xP && y0) out[writeIdx++] = i | (1 << 28);
          if (xN && y0) out[writeIdx++] = i | (2 << 28);
          if (x0 && yP) out[writeIdx++] = i | (3 << 28);
          if (x0 && yN) out[writeIdx++] = i | (4 << 28);
          if (xP && yP) out[writeIdx++] = i | (5 << 28);
          if (xN && yP) out[writeIdx++] = i | (6 << 28);
          if (xP && yN) out[writeIdx++] = i | (7 << 28);
          if (xN && yN) out[writeIdx++] = i | (8 << 28);
        }
        sliceCounts[s] = writeIdx - sliceOffsets[s];
      }
    }

    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.packedGrassBuf);
    const uploadView = out.subarray(0, writeIdx);
    if (writeIdx > this.packedGrassBufCapacity) {
      const nextCap = Math.max(writeIdx, Math.ceil(writeIdx * 1.25));
      gl.bufferData(gl.ARRAY_BUFFER, nextCap * 4, gl.DYNAMIC_DRAW);
      this.packedGrassBufCapacity = nextCap;
    }
    if (writeIdx > 0) {
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, uploadView);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, null);

    this.packedGrassCacheKey = cacheKey;
    this.packedGrassCachedMargins = [effL, effR, effB, effT];
    this.packedGrassData = {
      totalInstances: writeIdx,
      sliceOffsets,
      sliceCounts,
    };
    return this.packedGrassData;
  }

  private ensurePackedCloverInstances(
    p: GrassParams,
    style: TextureStyle,
    seed: number,
    uvRect: [number, number, number, number],
    counts: [number, number, number],
    plantShadowAlpha: number,
    sunShX: number,
    sunShY: number,
    shadowScale: number,
    animActive: boolean,
    tile = true
  ): PackedCloverData | null {
    if (!this.ensurePackedCloverVao()) return null;

    const styleScale = style === 'painterly' ? 1.25 : style === 'stylized' ? 1.18 : 1.0;
    const maxR = ((11.6 * p.grassScale * p.plantScale) / 1024) * styleScale;
    const maxPlantH = ((11.5 * p.grassScale * p.plantScale) / 1024) * 1.6;
    const maxShLen = plantShadowAlpha > 0.005 ? maxPlantH * shadowScale * 1.55 : 0;
    const maxAnimShift = animActive
      ? maxR * (0.42 + 1.6 * 0.36) * ((p.animPlantSway ?? 36) / 100) * 1.4
      : 0;
    const bodyReach = maxR * 1.85 + maxAnimShift + 0.005;

    const mL = Math.min(1.0, bodyReach + Math.max(0, -sunShX * maxShLen));
    const mR = Math.min(1.0, bodyReach + Math.max(0, sunShX * maxShLen));
    const mB = Math.min(1.0, bodyReach + Math.max(0, -sunShY * maxShLen));
    const mT = Math.min(1.0, bodyReach + Math.max(0, sunShY * maxShLen));

    const plantCluster = p.plantClustering / 100;
    const cacheKey = `${seed >>> 0}|${tile ? 1 : 0}|${counts[0]},${counts[1]},${counts[2]}|${plantCluster.toFixed(5)}|${uvRect[0].toFixed(4)},${uvRect[1].toFixed(4)},${uvRect[2].toFixed(4)},${uvRect[3].toFixed(4)}`;

    if (this.packedCloverData && this.packedCloverCacheKey === cacheKey) {
      const [cL, cR, cB, cT] = this.packedCloverCachedMargins;
      if (
        mL <= cL &&
        mR <= cR &&
        mB <= cB &&
        mT <= cT &&
        cL - mL < 0.06 &&
        cR - mR < 0.06 &&
        cB - mB < 0.06 &&
        cT - mT < 0.06
      ) {
        return this.packedCloverData;
      }
    }

    const pad = 0.004;
    const effL = Math.min(1.0, mL + pad);
    const effR = Math.min(1.0, mR + pad);
    const effB = Math.min(1.0, mB + pad);
    const effT = Math.min(1.0, mT + pad);

    const totalPlants = counts[0] + counts[1] + counts[2];
    const estCap = Math.max(256, Math.ceil(totalPlants * 2.5));
    if (!this.packedCloverCpu || this.packedCloverCpu.length < estCap) {
      this.packedCloverCpu = new Uint32Array(estCap);
    }
    let out = this.packedCloverCpu;
    const ensureSpace = (needed: number) => {
      if (needed <= out.length) return;
      const grown = new Uint32Array(Math.max(out.length * 2, needed + 4096));
      grown.set(out);
      out = grown;
      this.packedCloverCpu = grown;
    };

    const seedU = seed >>> 0;
    const minU = uvRect[0];
    const maxU = uvRect[0] + uvRect[2];
    const minV = uvRect[1];
    const maxV = uvRect[1] + uvRect[3];
    const isFullTile =
      uvRect[0] <= 0.0001 &&
      uvRect[1] <= 0.0001 &&
      uvRect[2] >= 0.9999 &&
      uvRect[3] >= 0.9999;
    const seamEps = 0.0015;
    const clusterThresh = plantCluster * 0.86;

    const kindOffsets: [number, number, number] = [0, 0, 0];
    const kindCounts: [number, number, number] = [0, 0, 0];
    let writeIdx = 0;

    for (let kind = 0; kind < 3; kind++) {
      kindOffsets[kind] = writeIdx;
      const cnt = counts[kind];
      if (cnt <= 0) {
        kindCounts[kind] = 0;
        continue;
      }
      const kindSalt = (Math.imul(kind, 1597334677) + 4127) >>> 0;
      const seedSaltTerm = Math.imul((seedU + kindSalt) >>> 0, 3266489917);
      const clusterCells = kind === 1 ? 10 : kind === 2 ? 12 : 14;
      const totalC = clusterCells * clusterCells;
      const spread = (1 / clusterCells) * (0.42 + (1 - plantCluster) * 0.55);
      const cellSeedTerm = Math.imul((seedU + kindSalt + 911) >>> 0, 2246822519);

      for (let cid = 0; cid < cnt; cid++) {
        if (writeIdx + 9 > out.length) ensureSpace(writeIdx + 9);
        const baseH = pcgHash32((Math.imul(cid, 2246822519) + seedSaltTerm) >>> 0);
        const r1 = (pcgHash32((baseH + 1) >>> 0) & 0xffffff) * INV_2_24;
        const r2 = (pcgHash32((baseH + 2) >>> 0) & 0xffffff) * INV_2_24;
        const r7 = (pcgHash32((baseH + 7) >>> 0) & 0xffffff) * INV_2_24;

        let px: number;
        let py: number;
        if (r7 < clusterThresh) {
          const ci = Math.min(totalC - 1, (r1 * totalC) | 0);
          const gx = ci % clusterCells;
          const gy = (ci / clusterCells) | 0;
          const ch0 = pcgHash32((Math.imul(gx, 374761393) + Math.imul(gy, 668265263) + cellSeedTerm) >>> 0);
          const ch1 = pcgHash32((ch0 + 19) >>> 0);
          const cx = (gx + 0.12 + (ch0 & 0xffffff) * INV_2_24 * 0.76) / clusterCells;
          const cy = (gy + 0.12 + (ch1 & 0xffffff) * INV_2_24 * 0.76) / clusterCells;
          const r4 = (pcgHash32((baseH + 4) >>> 0) & 0xffffff) * INV_2_24;
          const ang = r4 * TAU;
          const dist = Math.sqrt(r2) * spread;
          px = cx + Math.cos(ang) * dist;
          py = cy + Math.sin(ang) * dist;
          px -= Math.floor(px);
          if (px >= 1) px = 0;
          py -= Math.floor(py);
          if (py >= 1) py = 0;
        } else {
          px = r1;
          py = r2;
        }

        if (isFullTile) {
          out[writeIdx++] = cid;
          const nPX = px <= effL || px >= 1 - seamEps;
          const nNX = px >= 1 - effR || px <= seamEps;
          const nPY = py <= effB || py >= 1 - seamEps;
          const nNY = py >= 1 - effT || py <= seamEps;
          if (nPX) out[writeIdx++] = cid | (1 << 28);
          if (nNX) out[writeIdx++] = cid | (2 << 28);
          if (nPY) out[writeIdx++] = cid | (3 << 28);
          if (nNY) out[writeIdx++] = cid | (4 << 28);
          if (nPX && nPY) out[writeIdx++] = cid | (5 << 28);
          if (nNX && nPY) out[writeIdx++] = cid | (6 << 28);
          if (nPX && nNY) out[writeIdx++] = cid | (7 << 28);
          if (nNX && nNY) out[writeIdx++] = cid | (8 << 28);
        } else {
          if (!tile) {
            if (px + effR >= minU && px - effL <= maxU && py + effT >= minV && py - effB <= maxV) {
              out[writeIdx++] = cid;
            }
            continue;
          }
          const nearXSeam = px <= seamEps || px >= 1 - seamEps;
          const nearYSeam = py <= seamEps || py >= 1 - seamEps;
          const x0 = (px + effR >= minU && px - effL <= maxU) || (nearXSeam && (effR >= minU && 1 - effL <= maxU));
          const xP = (px + 1 + effR >= minU && px + 1 - effL <= maxU) || (nearXSeam && (1 + effR >= minU && 1 - effL <= maxU));
          const xN = (px - 1 + effR >= minU && px - 1 - effL <= maxU) || (nearXSeam && (effR >= minU && -effL <= maxU));
          if (!x0 && !xP && !xN) continue;
          const y0 = (py + effT >= minV && py - effB <= maxV) || (nearYSeam && (effT >= minV && 1 - effB <= maxV));
          const yP = (py + 1 + effT >= minV && py + 1 - effB <= maxV) || (nearYSeam && (1 + effT >= minV && 1 - effB <= maxV));
          const yN = (py - 1 + effT >= minV && py - 1 - effB <= maxV) || (nearYSeam && (effT >= minV && -effB <= maxV));
          if (!y0 && !yP && !yN) continue;
          if (x0 && y0) out[writeIdx++] = cid;
          if (xP && y0) out[writeIdx++] = cid | (1 << 28);
          if (xN && y0) out[writeIdx++] = cid | (2 << 28);
          if (x0 && yP) out[writeIdx++] = cid | (3 << 28);
          if (x0 && yN) out[writeIdx++] = cid | (4 << 28);
          if (xP && yP) out[writeIdx++] = cid | (5 << 28);
          if (xN && yP) out[writeIdx++] = cid | (6 << 28);
          if (xP && yN) out[writeIdx++] = cid | (7 << 28);
          if (xN && yN) out[writeIdx++] = cid | (8 << 28);
        }
      }
      kindCounts[kind] = writeIdx - kindOffsets[kind];
    }

    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.packedCloverBuf);
    const uploadView = out.subarray(0, writeIdx);
    if (writeIdx > this.packedCloverBufCapacity) {
      const nextCap = Math.max(writeIdx, Math.ceil(writeIdx * 1.25));
      gl.bufferData(gl.ARRAY_BUFFER, nextCap * 4, gl.DYNAMIC_DRAW);
      this.packedCloverBufCapacity = nextCap;
    }
    if (writeIdx > 0) {
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, uploadView);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, null);

    this.packedCloverCacheKey = cacheKey;
    this.packedCloverCachedMargins = [effL, effR, effB, effT];
    this.packedCloverData = {
      totalInstances: writeIdx,
      kindOffsets,
      kindCounts,
    };
    return this.packedCloverData;
  }

  // -----------------------------------------------------------------------
  // PASS 2: Ground / Soil / Pebbles / Thatch / Hill-Shading
  // -----------------------------------------------------------------------
  private renderGroundPass(
    p: GrassParams,
    seed: number,
    tile: boolean,
    style: TextureStyle,
    uvRect: [number, number, number, number] = [0, 0, 1, 1]
  ): void {
    const gl = this.gl;
    if (!this.groundRT || !this.terrainRT) return;

    const { sunLx, sunLy, sunLz } = this.computeSunVectors(p);
    const combinedRelief = this.getCombinedRelief(p);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.groundRT.fbo);
    gl.viewport(0, 0, this.groundRT.size, this.groundRT.size);
    gl.disable(gl.BLEND);

    gl.useProgram(this.groundProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.terrainRT.tex);
    gl.uniform1i(this.getLoc(this.groundProg, 'uTerrain'), 0);

    const effectiveTexRes = Math.round(this.groundRT.size / Math.max(0.05, uvRect[2]));
    gl.uniform4f(this.getLoc(this.groundProg, 'uUvRect'), uvRect[0], uvRect[1], uvRect[2], uvRect[3]);
    gl.uniform1i(this.getLoc(this.groundProg, 'uStyle'), styleToInt(style));
    gl.uniform1ui(this.getLoc(this.groundProg, 'uSeed'), seed >>> 0);
    gl.uniform1i(this.getLoc(this.groundProg, 'uTile'), tile ? 1 : 0);
    gl.uniform1f(this.getLoc(this.groundProg, 'uTexRes'), effectiveTexRes);
    gl.uniform1f(this.getLoc(this.groundProg, 'uSoilBri'), p.soilBrightness / 100);
    gl.uniform1f(this.getLoc(this.groundProg, 'uSoilWarmth'), p.soilWarmth / 50);
    gl.uniform1f(this.getLoc(this.groundProg, 'uSoilGrit'), p.soilGrit / 100);
    gl.uniform1f(this.getLoc(this.groundProg, 'uSoilMoisture'), p.soilMoisture / 100);
    gl.uniform1f(this.getLoc(this.groundProg, 'uBareAmt'), p.bareSoil / 100);
    gl.uniform1f(this.getLoc(this.groundProg, 'uReliefAmt'), combinedRelief);
    gl.uniform1f(this.getLoc(this.groundProg, 'uTerrainShadow'), p.terrainShadow / 100);
    gl.uniform1f(this.getLoc(this.groundProg, 'uMaxThatch'), p.maxGroundThatch / 100);
    gl.uniform3f(this.getLoc(this.groundProg, 'uSunDir'), sunLx, sunLy, sunLz);

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.hasGround = true;
  }

  // -----------------------------------------------------------------------
  // PASS 4: Other Plants — Shadowed Clovers, 5 Weed Species & 5 Small Flowers
  // Layered low→mid→high so every plant casts shadows onto grass, soil & below!
  // -----------------------------------------------------------------------
  private renderCloverPass(
    p: GrassParams,
    seed: number,
    tile: boolean,
    style: TextureStyle,
    uvRect: [number, number, number, number] = [0, 0, 1, 1],
    anim?: AnimationRenderState
  ): void {
    const gl = this.gl;
    if (!this.cloverRT || !this.terrainRT) return;

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.cloverRT.fbo);
    gl.viewport(0, 0, this.cloverRT.size, this.cloverRT.size);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    if (p.cloverFlecks <= 0 && p.weeds <= 0 && p.wildflowers <= 0) {
      this.hasClover = true;
      return;
    }

    const baseBladeTarget = Math.round(220000 * (p.density / 100));
    const styleMul = style === 'painterly' ? 0.72 : style === 'stylized' ? 0.84 : 1.05;

    const { sunLx, sunLy, sunLz, sunShX, sunShY, shadowScale } = this.computeSunVectors(p);
    const reliefAmt = this.getCombinedRelief(p);
    const heightCoupling =
      (p.heightGrassInfluence / 100) * Math.max(reliefAmt, p.terrainMicroBump / 200);
    const useTerrain = reliefAmt > 0.005 || p.terrainMicroBump > 0.5;

    // Match grass shadow level cleanly, modulated by Plant Shadows slider
    const plantShadowAlpha = Math.min(
      0.86,
      (p.shadowOpacity / 100) *
        (p.plantShadow / 100) *
        (style === 'painterly' ? 0.58 : style === 'stylized' ? 0.64 : 0.68)
    );

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    gl.useProgram(this.cloverProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.terrainRT.tex);
    gl.uniform1i(this.getLoc(this.cloverProg, 'uTerrain'), 0);

    if (this.weatherNoiseRT) {
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.weatherNoiseRT.tex);
      gl.uniform1i(this.getLoc(this.cloverProg, 'uWeatherNoise'), 1);
    }

    gl.uniform4f(this.getLoc(this.cloverProg, 'uUvRect'), uvRect[0], uvRect[1], uvRect[2], uvRect[3]);
    gl.uniform1i(this.getLoc(this.cloverProg, 'uStyle'), styleToInt(style));
    gl.uniform1ui(this.getLoc(this.cloverProg, 'uSeed'), seed >>> 0);
    gl.uniform1i(this.getLoc(this.cloverProg, 'uTile'), tile ? 1 : 0);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uScaleFactor'), p.grassScale);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uPlantScale'), p.plantScale);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uPlantCluster'), p.plantClustering / 100);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uBareAmt'), p.bareSoil / 100);
    gl.uniform3f(this.getLoc(this.cloverProg, 'uSunDir'), sunLx, sunLy, sunLz);
    gl.uniform2f(this.getLoc(this.cloverProg, 'uSunShadowDir'), sunShX, sunShY);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uShadowScale'), shadowScale);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uShadowAlpha'), plantShadowAlpha);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uTerrainShadow'), p.terrainShadow / 100);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uHeightCoupling'), heightCoupling);
    gl.uniform1i(this.getLoc(this.cloverProg, 'uUseTerrain'), useTerrain ? 1 : 0);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uColorVar'), p.colorVar / 100);
    gl.uniform1i(this.getLoc(this.cloverProg, 'uWeedVariety'), Math.round(p.weedVariety));
    gl.uniform1i(this.getLoc(this.cloverProg, 'uFlowerPalette'), Math.round(p.flowerPalette));

    const windRad = (-p.windDir * Math.PI) / 180;
    gl.uniform1f(this.getLoc(this.cloverProg, 'uWindRad'), windRad);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uAnimPhase'), anim?.phase ?? 0);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uAnimActive'), anim?.active ? 1 : 0);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uAnimGust'), (p.animWindGust ?? 50) / 100);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uAnimWaveScale'), p.animWaveScale ?? 2);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uAnimPlantSway'), (p.animPlantSway ?? 36) / 100);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uWetness'), (p.wetness ?? 0) / 100);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uRainPuddles'), (p.rainPuddles ?? 0) / 100);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uFrostSnow'), (p.frostSnow ?? 0) / 100);
    gl.uniform1f(this.getLoc(this.cloverProg, 'uReliefAmt'), reliefAmt);

    const cloverCount =
      p.cloverFlecks > 0
        ? Math.max(4, Math.round(baseBladeTarget * 0.24 * (p.cloverFlecks / 100) * 0.014 * styleMul))
        : 0;
    const weedCount =
      p.weeds > 0
        ? Math.max(3, Math.round(baseBladeTarget * 0.24 * (p.weeds / 100) * 0.0052 * styleMul))
        : 0;
    const flowerCount =
      p.wildflowers > 0
        ? Math.max(3, Math.round(baseBladeTarget * 0.24 * (p.wildflowers / 100) * 0.0095 * styleMul))
        : 0;

    if (cloverCount === 0 && weedCount === 0 && flowerCount === 0) {
      this.hasClover = true;
      return;
    }

    const isFullTile =
      uvRect[0] <= 0.0001 &&
      uvRect[1] <= 0.0001 &&
      uvRect[2] >= 0.9999 &&
      uvRect[3] >= 0.9999;

    const packedClover =
      tile || !isFullTile
        ? this.ensurePackedCloverInstances(
            p,
            style,
            seed,
            uvRect,
            [cloverCount, weedCount, flowerCount],
            plantShadowAlpha,
            sunShX,
            sunShY,
            shadowScale,
            Boolean(anim?.active),
            tile
          )
        : null;

    const usePacked = packedClover !== null;
    gl.uniform1i(this.getLoc(this.cloverProg, 'uUsePackedInst'), usePacked ? 1 : 0);

    const firstVert = plantShadowAlpha <= 0.005 ? 6 : 0;
    const drawVerts = plantShadowAlpha <= 0.005 ? 6 : 12;
    const locKind = this.getLoc(this.cloverProg, 'uPlantKind');

    if (usePacked && packedClover) {
      gl.bindVertexArray(this.packedCloverVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.packedCloverBuf);
      for (let kind = 0; kind < 3; kind++) {
        const instCnt = packedClover.kindCounts[kind];
        if (instCnt <= 0) continue;
        gl.uniform1i(locKind, kind);
        gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 0, packedClover.kindOffsets[kind] * 4);
        gl.drawArraysInstanced(gl.TRIANGLES, firstVert, drawVerts, instCnt);
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      gl.bindVertexArray(this.emptyVao);
    } else {
      gl.bindVertexArray(this.emptyVao);
      const wrapMultiplier = tile ? 9 : 1;
      if (cloverCount > 0) {
        gl.uniform1i(locKind, 0);
        gl.drawArraysInstanced(gl.TRIANGLES, firstVert, drawVerts, cloverCount * wrapMultiplier);
      }
      if (weedCount > 0) {
        gl.uniform1i(locKind, 1);
        gl.drawArraysInstanced(gl.TRIANGLES, firstVert, drawVerts, weedCount * wrapMultiplier);
      }
      if (flowerCount > 0) {
        gl.uniform1i(locKind, 2);
        gl.drawArraysInstanced(gl.TRIANGLES, firstVert, drawVerts, flowerCount * wrapMultiplier);
      }
    }

    this.hasClover = true;
  }

  private getGrassProgramForStyle(style: TextureStyle): { prog: WebGLProgram; vertsPerInstance: number } {
    if (style === 'raw') {
      if (!this.grassProgRaw) {
        this.grassProgRaw = createProgram(this.gl, GRASS_RAW_VS, GRASS_RAW_FS);
      }
      return { prog: this.grassProgRaw, vertsPerInstance: 69 };
    }
    if (!this.grassProgArt) {
      this.grassProgArt = createProgram(this.gl, GRASS_ART_VS, GRASS_ART_FS);
    }
    return { prog: this.grassProgArt, vertsPerInstance: 21 };
  }

  private getCompositeProgram(
    channel: InternalRenderChannel | undefined,
    style: TextureStyle
  ): WebGLProgram {
    if (mapChannelToInt(channel) !== 0) {
      if (!this.compositePbrProg) {
        this.compositePbrProg = createProgram(this.gl, FULLSCREEN_VS, COMPOSITE_PBR_FS);
      }
      return this.compositePbrProg;
    }
    if (style === 'stylized') {
      if (!this.compositeColorStylizedProg) {
        this.compositeColorStylizedProg = createProgram(
          this.gl,
          FULLSCREEN_VS,
          COMPOSITE_COLOR_STYLIZED_FS
        );
      }
      return this.compositeColorStylizedProg;
    }
    if (style === 'painterly') {
      if (!this.compositeColorOilProg) {
        this.compositeColorOilProg = createProgram(this.gl, FULLSCREEN_VS, COMPOSITE_COLOR_OIL_FS);
      }
      return this.compositeColorOilProg;
    }
    return this.compositeColorStdProg;
  }

  private getDownsampleBlitProgram(): WebGLProgram {
    if (!this.downsampleBlitProg) {
      this.downsampleBlitProg = createProgram(this.gl, FULLSCREEN_VS, DOWNSAMPLE_BLIT_FS);
    }
    return this.downsampleBlitProg;
  }

  private getPlaybackProgram(): WebGLProgram {
    if (!this.playbackProg) {
      this.playbackProg = createProgram(this.gl, FULLSCREEN_VS, PLAYBACK_FS);
    }
    return this.playbackProg;
  }

  private bindGrassUniforms(
    prog: WebGLProgram,
    p: GrassParams,
    seed: number,
    tile: boolean,
    style: TextureStyle,
    uvRect: [number, number, number, number],
    anim?: AnimationRenderState,
    usePackedInst = false
  ): void {
    const gl = this.gl;
    if (!this.grassRT || !this.terrainRT) return;

    const { sunLx, sunLy, sunLz, sunShX, sunShY, shadowScale } = this.computeSunVectors(p);
    const tuftCells = 64;
    const tuftRadMax = (1 / tuftCells) * 0.58 * p.tuftSpread;
    const windRad = (-p.windDir * Math.PI) / 180;
    const flowFreq = Math.max(1, Math.round(3 * p.flowScale));
    const reliefAmt = this.getCombinedRelief(p);
    const heightCoupling =
      (p.heightGrassInfluence / 100) * Math.max(reliefAmt, p.terrainMicroBump / 200);
    const useTerrain = reliefAmt > 0.005 || p.terrainMicroBump > 0.5;

    const lenBaseUV = (16.5 * p.bladeLength * p.grassScale) / 1024;
    const widthBaseUV = (1.05 * p.bladeWidth * p.grassScale) / 1024;
    const lenVar = p.lengthVar / 100;

    if (p.organicFlow > 0.1) {
      this.ensureFlowMap(seed, tile, flowFreq);
    }

    const [mL, mR, mB, mT] = this.computeGrassWrapMargins(p, style, Boolean(anim?.active));
    const wrapMargin = Math.min(1.0, Math.max(mL, mR, mB, mT) + 0.008);

    const dryProb = p.dryStrawMix / 100;
    const emProb = dryProb + p.emeraldMix / 100;

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.grassRT.fbo);
    gl.viewport(0, 0, this.grassRT.size, this.grassRT.size);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    gl.useProgram(prog);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.terrainRT.tex);
    gl.uniform1i(this.getLoc(prog, 'uTerrain'), 0);

    if (this.weatherNoiseRT) {
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.weatherNoiseRT.tex);
      gl.uniform1i(this.getLoc(prog, 'uWeatherNoise'), 1);
    }

    if (this.flowMapRT) {
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.flowMapRT.tex);
      gl.uniform1i(this.getLoc(prog, 'uFlowMap'), 2);
    }

    gl.uniform4f(this.getLoc(prog, 'uUvRect'), uvRect[0], uvRect[1], uvRect[2], uvRect[3]);
    gl.uniform1ui(this.getLoc(prog, 'uSeed'), seed >>> 0);
    gl.uniform1i(this.getLoc(prog, 'uTile'), tile ? 1 : 0);
    gl.uniform1i(this.getLoc(prog, 'uUsePackedInst'), usePackedInst ? 1 : 0);
    gl.uniform1f(this.getLoc(prog, 'uWrapMargin'), wrapMargin);

    gl.uniform1f(this.getLoc(prog, 'uTuftCells'), tuftCells);
    gl.uniform1f(this.getLoc(prog, 'uTuftProb'), p.tuftClustering / 100);
    gl.uniform1f(this.getLoc(prog, 'uTuftRadMax'), tuftRadMax);
    gl.uniform1f(this.getLoc(prog, 'uBareAmt'), p.bareSoil / 100);
    gl.uniform1f(this.getLoc(prog, 'uSplay'), p.radialSplay / 100);
    gl.uniform1f(this.getLoc(prog, 'uChaos'), p.dirChaos / 100);
    gl.uniform1f(this.getLoc(prog, 'uWindStr'), p.windStrength / 100);
    gl.uniform1f(this.getLoc(prog, 'uWindRad'), windRad);
    gl.uniform1f(this.getLoc(prog, 'uFlowStr'), p.organicFlow / 100);
    gl.uniform1f(this.getLoc(prog, 'uFlowFreq'), flowFreq);
    gl.uniform1f(this.getLoc(prog, 'uUpright'), p.uprightness / 100);
    gl.uniform1f(this.getLoc(prog, 'uLenBase'), lenBaseUV);
    gl.uniform1f(this.getLoc(prog, 'uLenVar'), lenVar);
    gl.uniform1f(this.getLoc(prog, 'uWidthBase'), widthBaseUV);
    gl.uniform1f(this.getLoc(prog, 'uTipTaper'), p.tipTaper / 100);
    gl.uniform1f(this.getLoc(prog, 'uCurvBase'), (p.bladeCurvature / 100) * 0.85);
    gl.uniform1f(this.getLoc(prog, 'uSBendBase'), (p.bladeSBend / 100) * 0.55);

    gl.uniform1f(this.getLoc(prog, 'uColorVar'), p.colorVar / 100);
    gl.uniform1f(this.getLoc(prog, 'uDryProb'), dryProb);
    gl.uniform1f(this.getLoc(prog, 'uEmProb'), emProb);
    gl.uniform1f(this.getLoc(prog, 'uTipSpecular'), p.tipSpecular / 100);
    gl.uniform3f(this.getLoc(prog, 'uSunDir'), sunLx, sunLy, sunLz);
    gl.uniform2f(this.getLoc(prog, 'uSunShadowDir'), sunShX, sunShY);
    gl.uniform1f(this.getLoc(prog, 'uShadowScale'), shadowScale);
    gl.uniform1f(this.getLoc(prog, 'uTerrainShadow'), p.terrainShadow / 100);
    gl.uniform1f(this.getLoc(prog, 'uHeightCoupling'), heightCoupling);
    gl.uniform1i(this.getLoc(prog, 'uUseTerrain'), useTerrain ? 1 : 0);

    gl.uniform1f(this.getLoc(prog, 'uAnimPhase'), anim?.phase ?? 0);
    gl.uniform1f(this.getLoc(prog, 'uAnimActive'), anim?.active ? 1 : 0);
    gl.uniform1f(this.getLoc(prog, 'uAnimGust'), (p.animWindGust ?? 50) / 100);
    gl.uniform1f(this.getLoc(prog, 'uAnimFlutter'), (p.animBladeFlutter ?? 38) / 100);
    gl.uniform1f(this.getLoc(prog, 'uAnimSwirl'), (p.animWindSwirl ?? 22) / 100);
    gl.uniform1f(this.getLoc(prog, 'uAnimWaveScale'), p.animWaveScale ?? 2);
    gl.uniform1f(this.getLoc(prog, 'uWetness'), (p.wetness ?? 0) / 100);
    gl.uniform1f(this.getLoc(prog, 'uRainPuddles'), (p.rainPuddles ?? 0) / 100);
    gl.uniform1f(this.getLoc(prog, 'uFrostSnow'), (p.frostSnow ?? 0) / 100);
    gl.uniform1f(this.getLoc(prog, 'uReliefAmt'), reliefAmt);

    if (style === 'raw') {
      gl.uniform1f(this.getLoc(prog, 'uMaxSubsurface'), p.maxSubsurface / 100);
      gl.uniform1f(this.getLoc(prog, 'uMaxLeafVeins'), p.maxLeafVeins / 100);
    } else {
      gl.uniform1i(this.getLoc(prog, 'uStyle'), styleToInt(style));
      gl.uniform1f(this.getLoc(prog, 'uOilBrushScale'), p.oilBrushScale);
      gl.uniform1i(this.getLoc(prog, 'uOilBrushType'), Math.round(p.oilBrushType));
      gl.uniform1f(this.getLoc(prog, 'uOilColorJitter'), p.oilColorJitter / 100);
      gl.uniform1f(this.getLoc(prog, 'uOilWetness'), p.oilWetness / 100);
      gl.uniform1f(this.getLoc(prog, 'uStylizedChunkiness'), p.stylizedChunkiness / 100);
    }

    if (usePackedInst && this.packedGrassVao && this.packedGrassBuf) {
      gl.bindVertexArray(this.packedGrassVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.packedGrassBuf);
    } else {
      gl.bindVertexArray(this.emptyVao);
    }
  }

  // -----------------------------------------------------------------------
  // PASS 5: <0.5ms Compositor + Raw/Painterly/Stylized + Mipmap Downsample
  // -----------------------------------------------------------------------
  private getTiledPresentProgram(): WebGLProgram {
    if (!this.tiledPresentProg) {
      this.tiledPresentProg = createProgram(this.gl, FULLSCREEN_VS, TILED_8K_PRESENT_FS);
    }
    return this.tiledPresentProg;
  }

  private getAtlasOverviewBlitProgram(): WebGLProgram {
    if (!this.atlasOverviewBlitProg) {
      this.atlasOverviewBlitProg = createProgram(this.gl, FULLSCREEN_VS, ATLAS_OVERVIEW_BLIT_FS);
    }
    return this.atlasOverviewBlitProg;
  }

  private createMipmappedOverviewTex(size: number): WebGLTexture | null {
    const gl = this.gl;
    const tex = gl.createTexture();
    if (!tex) return null;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.bindTexture(gl.TEXTURE_2D, null);
    return tex;
  }

  private ensureTiledOverviewTex(size: number): boolean {
    if (!this.ensureTiledAtlasFbo()) return false;
    if (this.tiledOverviewTex && this.tiledOverviewRes === size) return true;
    if (this.tiledOverviewTex && !this.gl.isContextLost()) {
      this.gl.deleteTexture(this.tiledOverviewTex);
    }
    this.tiledOverviewTex = this.createMipmappedOverviewTex(size);
    this.tiledOverviewRes = this.tiledOverviewTex ? size : 0;
    this.tiledOverviewReady = false;
    return this.tiledOverviewTex !== null;
  }

  private ensureTiledSplitOverviewTex(size: number): boolean {
    if (!this.ensureTiledAtlasFbo()) return false;
    if (this.tiledSplitOverviewTex && this.tiledSplitOverviewRes === size) return true;
    if (this.tiledSplitOverviewTex && !this.gl.isContextLost()) {
      this.gl.deleteTexture(this.tiledSplitOverviewTex);
    }
    this.tiledSplitOverviewTex = this.createMipmappedOverviewTex(size);
    this.tiledSplitOverviewRes = this.tiledSplitOverviewTex ? size : 0;
    this.tiledSplitOverviewReady = false;
    return this.tiledSplitOverviewTex !== null;
  }

  private updateOverviewChunkFromQuad(
    overviewTex: WebGLTexture,
    overviewRes: number,
    quadTex: WebGLTexture,
    quadRes: number,
    gx: number,
    gy: number,
    gridN: number
  ): void {
    if (!this.tiledAtlasFbo) return;
    const gl = this.gl;
    const tileRes = Math.round(overviewRes / gridN);
    const dstX = gx * tileRes;
    const dstY = gy * tileRes;
    const srcX = (gx & 1) * 0.5;
    const srcY = (gy & 1) * 0.5;

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.tiledAtlasFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, overviewTex, 0);
    gl.viewport(dstX, dstY, tileRes, tileRes);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);

    const prog = this.getAtlasOverviewBlitProgram();
    gl.useProgram(prog);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, quadTex);
    gl.uniform1i(this.getLoc(prog, 'uQuadTex'), 0);
    gl.uniform4f(this.getLoc(prog, 'uSrcRect'), srcX, srcY, 0.5, 0.5);
    gl.uniform1f(this.getLoc(prog, 'uQuadRes'), quadRes);

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    gl.bindTexture(gl.TEXTURE_2D, overviewTex);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  private createAtlasQuadSet(
    quadRes: number
  ): [WebGLTexture, WebGLTexture, WebGLTexture, WebGLTexture] | null {
    const gl = this.gl;
    const textures: WebGLTexture[] = [];
    for (let i = 0; i < 4; i++) {
      const tex = gl.createTexture();
      if (!tex) {
        for (const t of textures) gl.deleteTexture(t);
        return null;
      }
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.RGBA8,
        quadRes,
        quadRes,
        0,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        null
      );
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      textures.push(tex);
    }
    gl.bindTexture(gl.TEXTURE_2D, null);
    return textures as [WebGLTexture, WebGLTexture, WebGLTexture, WebGLTexture];
  }

  private deleteAtlasQuadSet(
    quads: [WebGLTexture, WebGLTexture, WebGLTexture, WebGLTexture] | null
  ): void {
    if (!quads || this.gl.isContextLost()) return;
    for (const tex of quads) {
      this.gl.deleteTexture(tex);
    }
  }

  private clearTiledSplitQuads(): void {
    this.deleteAtlasQuadSet(this.tiledSplitQuads);
    this.tiledSplitQuads = null;
    this.tiledSplitQuadRes = 0;
    if (this.tiledSplitOverviewTex && !this.gl.isContextLost()) {
      this.gl.deleteTexture(this.tiledSplitOverviewTex);
    }
    this.tiledSplitOverviewTex = null;
    this.tiledSplitOverviewRes = 0;
    this.tiledSplitOverviewReady = false;
    this.tiledAtlasSplitChannel = null;
  }

  private clearTiledSinglePreviews(): void {
    if (!this.gl.isContextLost()) {
      deleteRenderTarget(this.gl, this.tiledSinglePreviewRT);
      deleteRenderTarget(this.gl, this.tiledSingleSplitRT);
    }
    this.tiledSinglePreviewRT = null;
    this.tiledSingleSplitRT = null;
    this.tiledShowingSinglePreview = false;
  }

  public clearTiledAtlas(): void {
    this.deleteAtlasQuadSet(this.tiledAtlasQuads);
    this.tiledAtlasQuads = null;
    this.tiledAtlasQuadRes = 0;
    if (this.tiledOverviewTex && !this.gl.isContextLost()) {
      this.gl.deleteTexture(this.tiledOverviewTex);
    }
    this.tiledOverviewTex = null;
    this.tiledOverviewRes = 0;
    this.tiledOverviewReady = false;
    this.clearTiledSplitQuads();
    this.clearTiledSinglePreviews();
    this.tiledAtlasActive = false;
    this.tiledAtlasReady = false;
    this.tiledAtlasComplete = false;
    this.tiledAtlasSize = 0;
    this.tiledAtlasParamsSig = '';
  }

  private ensureTiledAtlasFbo(): WebGLFramebuffer | null {
    if (!this.tiledAtlasFbo) {
      this.tiledAtlasFbo = this.gl.createFramebuffer();
    }
    return this.tiledAtlasFbo;
  }

  private ensureTiledAtlasQuads(quadRes: number): boolean {
    if (!this.ensureTiledAtlasFbo()) return false;
    if (this.tiledAtlasQuads && this.tiledAtlasQuadRes === quadRes) return true;
    this.deleteAtlasQuadSet(this.tiledAtlasQuads);
    this.tiledAtlasQuads = this.createAtlasQuadSet(quadRes);
    this.tiledAtlasQuadRes = this.tiledAtlasQuads ? quadRes : 0;
    this.tiledAtlasReady = false;
    this.tiledAtlasComplete = false;
    return this.tiledAtlasQuads !== null;
  }

  private ensureTiledSplitQuads(quadRes: number): boolean {
    if (!this.ensureTiledAtlasFbo()) return false;
    if (this.tiledSplitQuads && this.tiledSplitQuadRes === quadRes) return true;
    this.deleteAtlasQuadSet(this.tiledSplitQuads);
    this.tiledSplitQuads = this.createAtlasQuadSet(quadRes);
    this.tiledSplitQuadRes = this.tiledSplitQuads ? quadRes : 0;
    return this.tiledSplitQuads !== null;
  }

  private ensureTiledSinglePreviewRT(size: number, tile: boolean): RenderTarget | null {
    const gl = this.gl;
    const clamped = Math.max(64, Math.min(size, this.maxTextureSize));
    const wrapMode = tile ? gl.REPEAT : gl.CLAMP_TO_EDGE;
    if (!this.tiledSinglePreviewRT || this.tiledSinglePreviewRT.size !== clamped) {
      deleteRenderTarget(gl, this.tiledSinglePreviewRT);
      this.tiledSinglePreviewRT = createRenderTarget(gl, clamped, wrapMode, gl.LINEAR);
    }
    return this.tiledSinglePreviewRT;
  }

  private ensureTiledSingleSplitRT(size: number, tile: boolean): RenderTarget | null {
    const gl = this.gl;
    const clamped = Math.max(64, Math.min(size, this.maxTextureSize));
    const wrapMode = tile ? gl.REPEAT : gl.CLAMP_TO_EDGE;
    if (!this.tiledSingleSplitRT || this.tiledSingleSplitRT.size !== clamped) {
      deleteRenderTarget(gl, this.tiledSingleSplitRT);
      this.tiledSingleSplitRT = createRenderTarget(gl, clamped, wrapMode, gl.LINEAR);
    }
    return this.tiledSingleSplitRT;
  }

  public presentTiledAtlas(view: RenderViewOptions = this.lastTiledView): boolean {
    if (this.disposed || this.gl.isContextLost()) return false;
    this.lastTiledView = view;

    const useSingle = this.tiledShowingSinglePreview && this.tiledSinglePreviewRT !== null;
    if (!useSingle && (!this.tiledAtlasQuads || !this.tiledAtlasReady)) {
      return false;
    }

    const gl = this.gl;
    const cam = this.viewportCamera;
    // Match native Retina pixels (2732 = 13" iPad Pro native width, 3840 = 4K desktop) so zoomed-out display has zero CSS blur
    const maxCanvasDim = this.constrainedGpu ? 2732 : 3840;

    let canvasW = 1024;
    let canvasH = 1024;
    let uMin = 0;
    let vMin = 0;
    let uSpan = 1;
    let vSpan = 1;

    if (cam && cam.vpWidth > 8 && cam.vpHeight > 8 && cam.fitSide > 8) {
      const effDpr = Math.min(Math.max(1, cam.dpr || 1), 2);
      const rawW = Math.max(64, Math.round(cam.vpWidth * effDpr));
      const rawH = Math.max(64, Math.round(cam.vpHeight * effDpr));
      const scale = Math.min(1, maxCanvasDim / Math.max(rawW, rawH));
      canvasW = Math.max(64, Math.round(rawW * scale));
      canvasH = Math.max(64, Math.round(rawH * scale));

      const stagePx = Math.max(1, cam.fitSide * cam.zoom);
      uMin = 0.5 - (cam.vpWidth * 0.5 + cam.panX) / stagePx;
      uSpan = cam.vpWidth / stagePx;
      vMin = 0.5 - (cam.vpHeight * 0.5 - cam.panY) / stagePx;
      vSpan = cam.vpHeight / stagePx;
    }

    if (this.canvas.width !== canvasW || this.canvas.height !== canvasH) {
      this.canvas.width = canvasW;
      this.canvas.height = canvasH;
    }

    const vpW = Math.max(1, gl.drawingBufferWidth);
    const vpH = Math.max(1, gl.drawingBufferHeight);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, vpW, vpH);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);

    const prog = this.getTiledPresentProgram();
    gl.useProgram(prog);

    const primaryQuads = useSingle
      ? ([
          this.tiledSinglePreviewRT!.tex,
          this.tiledSinglePreviewRT!.tex,
          this.tiledSinglePreviewRT!.tex,
          this.tiledSinglePreviewRT!.tex,
        ] as const)
      : this.tiledAtlasQuads!;

    const hasSplit = useSingle
      ? Boolean(view.splitChannel && this.tiledSingleSplitRT)
      : Boolean(
          view.splitChannel &&
            this.tiledSplitQuads &&
            this.tiledAtlasSplitChannel === view.splitChannel
        );

    const splitQuads = hasSplit
      ? useSingle
        ? ([
            this.tiledSingleSplitRT!.tex,
            this.tiledSingleSplitRT!.tex,
            this.tiledSingleSplitRT!.tex,
            this.tiledSingleSplitRT!.tex,
          ] as const)
        : this.tiledSplitQuads!
      : primaryQuads;

    for (let i = 0; i < 4; i++) {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(gl.TEXTURE_2D, primaryQuads[i]);
      gl.uniform1i(this.getLoc(prog, `uQuad${i}`), i);
    }
    for (let i = 0; i < 4; i++) {
      gl.activeTexture(gl.TEXTURE4 + i);
      gl.bindTexture(gl.TEXTURE_2D, splitQuads[i]);
      gl.uniform1i(this.getLoc(prog, `uSplit${i}`), 4 + i);
    }

    const showingBaked8k = this.bakedOnScreen && this.bakedMode === 'tiled8k';
    const usingBaked8kOverview =
      !useSingle &&
      showingBaked8k &&
      this.bakedTiled8kOverviewIdx >= 0 &&
      Boolean(this.bakedTiled8kOverviewTexs[this.bakedTiled8kOverviewIdx]);

    const activeOverviewTex = usingBaked8kOverview
      ? this.bakedTiled8kOverviewTexs[this.bakedTiled8kOverviewIdx]
      : this.tiledOverviewTex;
    const activeOverviewRes = usingBaked8kOverview
      ? this.bakedTiled8kOverviewRes || 1024
      : this.tiledOverviewRes || 2048;
    const activeSplitOverviewTex = usingBaked8kOverview
      ? (this.bakedTiled8kSplitOverviewTexs[this.bakedTiled8kOverviewIdx] ?? null)
      : this.tiledSplitOverviewTex;

    const hasOverview =
      !useSingle &&
      Boolean(activeOverviewTex && (usingBaked8kOverview || this.tiledOverviewReady));
    const hasSplitOverview =
      !useSingle &&
      hasSplit &&
      Boolean(activeSplitOverviewTex && (usingBaked8kOverview || this.tiledSplitOverviewReady));

    gl.activeTexture(gl.TEXTURE8);
    gl.bindTexture(gl.TEXTURE_2D, hasOverview ? activeOverviewTex! : primaryQuads[0]);
    gl.uniform1i(this.getLoc(prog, 'uOverviewTex'), 8);

    gl.activeTexture(gl.TEXTURE9);
    gl.bindTexture(gl.TEXTURE_2D, hasSplitOverview ? activeSplitOverviewTex! : splitQuads[0]);
    gl.uniform1i(this.getLoc(prog, 'uSplitOverviewTex'), 9);

    gl.uniform4f(this.getLoc(prog, 'uViewUvRect'), uMin, vMin, uSpan, vSpan);
    gl.uniform2f(this.getLoc(prog, 'uViewportPx'), vpW, vpH);
    gl.uniform1f(
      this.getLoc(prog, 'uAtlasRes'),
      useSingle ? this.tiledSinglePreviewRT!.size : this.tiledAtlasSize || 8192
    );
    gl.uniform1f(
      this.getLoc(prog, 'uQuadRes'),
      useSingle ? this.tiledSinglePreviewRT!.size : this.tiledAtlasQuadRes || 4096
    );
    gl.uniform1f(
      this.getLoc(prog, 'uSplitQuadRes'),
      useSingle
        ? (this.tiledSingleSplitRT?.size ?? this.tiledSinglePreviewRT!.size)
        : this.tiledSplitQuadRes || 2048
    );

    const visibleMask = showingBaked8k ? this.getVisibleAtlasQuadrantMask(view.tileGrid) : 0;
    const forceOverview =
      showingBaked8k &&
      this.bakedTiled8kOverviewIdx >= 0 &&
      hasOverview &&
      !this.areAtlasQuadsReadyForFrame(this.bakedTiled8kOverviewIdx, visibleMask);

    gl.uniform1f(this.getLoc(prog, 'uOverviewRes'), activeOverviewRes);
    gl.uniform1i(this.getLoc(prog, 'uSingleMode'), useSingle ? 1 : 0);
    gl.uniform1i(this.getLoc(prog, 'uHasOverview'), hasOverview ? 1 : 0);
    gl.uniform1i(this.getLoc(prog, 'uHasSplitOverview'), hasSplitOverview ? 1 : 0);
    gl.uniform1i(this.getLoc(prog, 'uForceOverview'), forceOverview ? 1 : 0);
    gl.uniform1i(this.getLoc(prog, 'uTileGrid'), Math.max(1, view.tileGrid));
    gl.uniform1i(this.getLoc(prog, 'uShowSeams'), view.showSeams ? 1 : 0);
    gl.uniform1i(this.getLoc(prog, 'uHasSplit'), hasSplit ? 1 : 0);
    gl.uniform1f(this.getLoc(prog, 'uSplitPos'), view.splitPos ?? 0.5);

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    return true;
  }

  public compositeToCanvas(
    style: TextureStyle,
    p: GrassParams,
    resolution: TextureResolution,
    seed: number,
    tile: boolean,
    view: RenderViewOptions,
    outputSize?: number,
    uvRect: [number, number, number, number] = [0, 0, 1, 1]
  ): void {
    if (this.disposed || this.gl.isContextLost()) return;
    this.bakedOnScreen = false;

    // Hardware-zoomed 8K viewport path: never size the visible <canvas> to 8192×8192!
    if (resolution > this.maxTextureSize && outputSize === undefined) {
      if (this.tiledShowingSinglePreview && this.groundRT && this.grassRT && this.cloverRT) {
        const previewSize = Math.max(256, Math.min(this.currentWorkRes || 1280, this.maxTextureSize));
        const previewRT = this.ensureTiledSinglePreviewRT(previewSize, tile);
        if (previewRT) {
          this.compositeToFramebuffer(
            previewRT.fbo,
            previewRT.size,
            style,
            p,
            previewRT.size,
            seed,
            tile,
            { tileGrid: 1, showSeams: false, mapChannel: view.mapChannel, anim: view.anim },
            uvRect
          );
        }
        if (view.splitChannel) {
          const splitRT = this.ensureTiledSingleSplitRT(previewSize, tile);
          if (splitRT) {
            this.compositeToFramebuffer(
              splitRT.fbo,
              splitRT.size,
              style,
              p,
              splitRT.size,
              seed,
              tile,
              { tileGrid: 1, showSeams: false, mapChannel: view.splitChannel, anim: view.anim },
              uvRect
            );
          }
        } else if (this.tiledSingleSplitRT) {
          deleteRenderTarget(this.gl, this.tiledSingleSplitRT);
          this.tiledSingleSplitRT = null;
        }
        this.presentTiledAtlas(view);
        return;
      }
      if (this.tiledAtlasActive && this.tiledAtlasReady) {
        this.presentTiledAtlas(view);
        return;
      }
    }

    if (!this.groundRT || !this.grassRT || !this.cloverRT) return;

    let targetSize: number;
    if (outputSize !== undefined) {
      targetSize = Math.max(16, Math.min(outputSize, this.maxTextureSize));
    } else if (resolution < this.currentWorkRes) {
      // For low resolutions (16px..384px), render exact native size at 1×1 and scale cleanly for 2×2..4×4 tiled preview
      targetSize =
        view.tileGrid > 1
          ? Math.min(this.maxTextureSize, Math.max(256, resolution * view.tileGrid))
          : Math.min(this.maxTextureSize, resolution);
    } else {
      targetSize = Math.max(256, Math.min(this.currentWorkRes, this.maxTextureSize));
    }

    if (this.canvas.width !== targetSize || this.canvas.height !== targetSize) {
      this.canvas.width = targetSize;
      this.canvas.height = targetSize;
    }

    const outTileRes =
      outputSize !== undefined && view.tileGrid <= 1
        ? Math.min(resolution, targetSize)
        : Math.min(resolution, this.maxTextureSize);

    this.compositeToFramebuffer(
      null,
      targetSize,
      style,
      p,
      outTileRes,
      seed,
      tile,
      view,
      uvRect
    );
  }

  private drawCompositeChannel(
    channel: InternalRenderChannel | undefined,
    targetSize: number,
    style: TextureStyle,
    p: GrassParams,
    seed: number,
    tile: boolean,
    view: RenderViewOptions,
    uvRect: [number, number, number, number],
    sunLx: number,
    sunLy: number,
    subRegion: [number, number, number, number] = [0, 0, 1, 1]
  ): void {
    if (!this.groundRT || !this.grassRT || !this.cloverRT) return;
    const gl = this.gl;
    const effChannel: InternalRenderChannel | undefined = view.internalChannelOverride ?? channel;
    const channelId = mapChannelToInt(effChannel);
    const prog = this.getCompositeProgram(effChannel, style);

    gl.useProgram(prog);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.groundRT.tex);
    gl.uniform1i(this.getLoc(prog, 'uGround'), 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.grassRT.tex);
    gl.uniform1i(this.getLoc(prog, 'uGrass'), 1);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.cloverRT.tex);
    gl.uniform1i(this.getLoc(prog, 'uClover'), 2);

    if (this.terrainRT) {
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.terrainRT.tex);
      gl.uniform1i(this.getLoc(prog, 'uTerrain'), 3);
    }

    if (this.weatherNoiseRT) {
      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, this.weatherNoiseRT.tex);
      gl.uniform1i(this.getLoc(prog, 'uWeatherNoise'), 4);
    }

    // Shared compositor & weather uniforms
    gl.uniform1i(this.getLoc(prog, 'uStyle'), styleToInt(style));
    gl.uniform4f(this.getLoc(prog, 'uUvRect'), uvRect[0], uvRect[1], uvRect[2], uvRect[3]);
    gl.uniform4f(
      this.getLoc(prog, 'uSubRegion'),
      subRegion[0],
      subRegion[1],
      subRegion[2],
      subRegion[3]
    );
    // Resolution of the whole texture, also when only a chunk of it is loaded: it sets the sampling
    // distance of normals and AO, which must not depend on how the texture is split up
    gl.uniform1f(this.getLoc(prog, 'uWorkRes'), this.currentWorkRes / Math.max(0.001, uvRect[2]));
    gl.uniform1f(this.getLoc(prog, 'uReliefAmt'), this.getCombinedRelief(p));
    gl.uniform1i(this.getLoc(prog, 'uTile'), tile ? 1 : 0);
    gl.uniform1ui(this.getLoc(prog, 'uSeed'), seed >>> 0);
    gl.uniform2f(this.getLoc(prog, 'uSunDirXY'), sunLx, sunLy);

    gl.uniform1f(this.getLoc(prog, 'uWetness'), (p.wetness ?? 0) / 100);
    gl.uniform1f(this.getLoc(prog, 'uRainPuddles'), (p.rainPuddles ?? 0) / 100);
    gl.uniform1f(this.getLoc(prog, 'uPuddleRipples'), (p.puddleRipples ?? 35) / 100);
    gl.uniform1f(this.getLoc(prog, 'uDewDrops'), (p.dewDrops ?? 0) / 100);
    gl.uniform1f(this.getLoc(prog, 'uFrostSnow'), (p.frostSnow ?? 0) / 100);

    gl.uniform1f(this.getLoc(prog, 'uAnimPhase'), view.anim?.phase ?? 0);
    gl.uniform1f(this.getLoc(prog, 'uAnimActive'), view.anim?.active ? 1 : 0);
    gl.uniform1f(this.getLoc(prog, 'uAnimRippleLoop'), (p.animRippleLoop ?? 60) / 100);

    gl.uniform1i(this.getLoc(prog, 'uTileGrid'), view.tileGrid);
    gl.uniform1i(this.getLoc(prog, 'uShowSeams'), view.showSeams ? 1 : 0);
    gl.uniform1f(this.getLoc(prog, 'uCanvasSize'), targetSize);

    if (channelId !== 0) {
      // PBR-only uniforms
      gl.uniform1i(this.getLoc(prog, 'uMapChannel'), channelId);
      gl.uniform1f(this.getLoc(prog, 'uRootAO'), p.rootAO / 100);
      gl.uniform1f(this.getLoc(prog, 'uTipSpecular'), p.tipSpecular / 100);
      gl.uniform1f(this.getLoc(prog, 'uSoilMoisture'), p.soilMoisture / 100);
      gl.uniform1f(this.getLoc(prog, 'uOilWetness'), p.oilWetness / 100);
      gl.uniform1f(this.getLoc(prog, 'uOilImpasto'), p.oilImpasto / 100);
    } else {
      // Color-only uniforms
      gl.uniform1f(this.getLoc(prog, 'uHueShift'), p.hueShift);
      gl.uniform1f(this.getLoc(prog, 'uSaturation'), p.saturation / 100);
      gl.uniform1f(this.getLoc(prog, 'uBrightness'), p.brightness / 100);
      gl.uniform1f(this.getLoc(prog, 'uTipClamp'), p.tipClamp / 100);
      gl.uniform1f(this.getLoc(prog, 'uMacroShade'), p.macroShade / 100);
      gl.uniform1f(this.getLoc(prog, 'uWindRad'), (-p.windDir * Math.PI) / 180);
      gl.uniform1f(this.getLoc(prog, 'uAnimCloudDrift'), (p.animCloudDrift ?? 0) / 100);

      if (style === 'stylized') {
        gl.uniform1i(this.getLoc(prog, 'uStylizedLook'), Math.round(p.stylizedLook));
        gl.uniform1f(this.getLoc(prog, 'uStylizedBands'), p.stylizedBands);
        gl.uniform1f(this.getLoc(prog, 'uStylizedBandSoft'), p.stylizedBandSoftness / 100);
        gl.uniform1f(this.getLoc(prog, 'uStylizedOutline'), p.stylizedOutline / 100);
        gl.uniform1f(this.getLoc(prog, 'uStylizedHueShift'), p.stylizedHueShift / 100);
        gl.uniform1f(this.getLoc(prog, 'uStylizedSimplify'), p.stylizedSimplify / 100);
        gl.uniform1f(this.getLoc(prog, 'uStylizedRimPop'), p.stylizedRimPop / 100);
      } else if (style === 'painterly') {
        gl.uniform1i(this.getLoc(prog, 'uOilBrushType'), Math.round(p.oilBrushType));
        gl.uniform1i(this.getLoc(prog, 'uOilPaintStyle'), Math.round(p.oilPaintStyle));
        gl.uniform1f(this.getLoc(prog, 'uOilBrushScale'), p.oilBrushScale);
        gl.uniform1f(this.getLoc(prog, 'uOilBlend'), p.oilBlend / 100);
        gl.uniform1f(this.getLoc(prog, 'uOilWetness'), p.oilWetness / 100);
        gl.uniform1f(this.getLoc(prog, 'uOilSmudge'), p.oilSmudge / 100);
        gl.uniform1f(this.getLoc(prog, 'uOilImpasto'), p.oilImpasto / 100);
        gl.uniform1f(this.getLoc(prog, 'uOilToneSteps'), p.oilToneSteps / 100);
      }
    }

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  private drawDownsampledChannel(
    targetFbo: WebGLFramebuffer | null,
    targetSize: number,
    channel: InternalRenderChannel | undefined,
    style: TextureStyle,
    p: GrassParams,
    outTileRes: number,
    seed: number,
    tile: boolean,
    view: RenderViewOptions,
    uvRect: [number, number, number, number],
    sunLx: number,
    sunLy: number,
    scissorRect?: [number, number, number, number]
  ): void {
    const gl = this.gl;
    // Packed 16-bit height cannot be filtered byte-wise: average it as half floats and pack at the end
    const packHeight16 = channel === 'height16';
    const tempRT = packHeight16
      ? createRenderTarget(
          gl,
          this.currentWorkRes,
          tile ? gl.REPEAT : gl.CLAMP_TO_EDGE,
          gl.LINEAR_MIPMAP_LINEAR,
          gl.RGBA16F
        )
      : this.ensureCompositeTempTarget(this.currentWorkRes, tile);
    if (!tempRT) return;

    // Step 1: Composite full supersampled single-tile channel into mipmapped temp FBO
    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, tempRT.fbo);
    gl.viewport(0, 0, tempRT.size, tempRT.size);
    gl.disable(gl.BLEND);

    this.drawCompositeChannel(
      packHeight16 ? 'height' : channel,
      tempRT.size,
      style,
      p,
      seed,
      tile,
      {
        tileGrid: 1,
        showSeams: false,
        anim: view.anim,
      },
      uvRect,
      sunLx,
      sunLy
    );

    // Step 2: Generate hardware mipmap chain on supersampled FBO for alias-free area averaging
    gl.bindTexture(gl.TEXTURE_2D, tempRT.tex);
    gl.generateMipmap(gl.TEXTURE_2D);

    // Step 3: Blit area-averaged downsampled result to destination FBO with optional tiling/seams & normal re-norm
    const dstW = targetFbo === null ? Math.max(1, gl.drawingBufferWidth) : targetSize;
    const dstH = targetFbo === null ? Math.max(1, gl.drawingBufferHeight) : targetSize;
    const dstCanvasSize = targetFbo === null ? Math.min(dstW, dstH) : targetSize;

    gl.bindFramebuffer(gl.FRAMEBUFFER, targetFbo);
    gl.viewport(0, 0, dstW, dstH);
    if (scissorRect) {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(scissorRect[0], scissorRect[1], scissorRect[2], scissorRect[3]);
    }

    const blitProg = this.getDownsampleBlitProgram();
    gl.useProgram(blitProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tempRT.tex);
    gl.uniform1i(this.getLoc(blitProg, 'uSrcTex'), 0);
    gl.uniform1f(this.getLoc(blitProg, 'uSrcRes'), tempRT.size);
    gl.uniform1f(this.getLoc(blitProg, 'uOutRes'), outTileRes);
    gl.uniform1i(this.getLoc(blitProg, 'uTileGrid'), view.tileGrid);
    gl.uniform1i(this.getLoc(blitProg, 'uShowSeams'), view.showSeams ? 1 : 0);
    gl.uniform1f(this.getLoc(blitProg, 'uCanvasSize'), dstCanvasSize);
    gl.uniform1i(this.getLoc(blitProg, 'uIsNormalMap'), mapChannelToInt(channel) === 1 ? 1 : 0);
    gl.uniform1i(this.getLoc(blitProg, 'uPackHeight16'), packHeight16 ? 1 : 0);

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    if (scissorRect) {
      gl.disable(gl.SCISSOR_TEST);
    }
    if (packHeight16) deleteRenderTarget(gl, tempRT);
  }

  private compositeToFramebuffer(
    targetFbo: WebGLFramebuffer | null,
    targetSize: number,
    style: TextureStyle,
    p: GrassParams,
    outTileRes: number,
    seed: number,
    tile: boolean,
    view: RenderViewOptions,
    uvRect: [number, number, number, number] = [0, 0, 1, 1]
  ): void {
    if (this.disposed || this.gl.isContextLost() || !this.groundRT || !this.grassRT || !this.cloverRT) return;
    const gl = this.gl;

    this.ensureWeatherNoise(seed, tile);
    const { sunLx, sunLy } = this.computeSunVectors(p);

    const dstW = targetFbo === null ? Math.max(1, gl.drawingBufferWidth) : targetSize;
    const dstH = targetFbo === null ? Math.max(1, gl.drawingBufferHeight) : targetSize;
    const dstCanvasSize = targetFbo === null ? Math.min(dstW, dstH) : targetSize;

    const primaryChannel: InternalRenderChannel | undefined =
      view.internalChannelOverride ?? view.mapChannel;
    const isFullTile = uvRect[2] > 0.999 && uvRect[3] > 0.999;
    const needsDownsample = isFullTile && outTileRes < this.currentWorkRes;

    if (needsDownsample) {
      if (view.splitChannel) {
        const splitPx = Math.max(0, Math.min(dstW, Math.round((view.splitPos ?? 0.5) * dstW)));
        if (splitPx > 0) {
          this.drawDownsampledChannel(
            targetFbo,
            targetSize,
            primaryChannel,
            style,
            p,
            outTileRes,
            seed,
            tile,
            view,
            uvRect,
            sunLx,
            sunLy,
            [0, 0, splitPx, dstH]
          );
        }
        if (splitPx < dstW) {
          this.drawDownsampledChannel(
            targetFbo,
            targetSize,
            view.splitChannel,
            style,
            p,
            outTileRes,
            seed,
            tile,
            view,
            uvRect,
            sunLx,
            sunLy,
            [splitPx, 0, dstW - splitPx, dstH]
          );
        }
      } else {
        this.drawDownsampledChannel(
          targetFbo,
          targetSize,
          primaryChannel,
          style,
          p,
          outTileRes,
          seed,
          tile,
          view,
          uvRect,
          sunLx,
          sunLy
        );
      }
      return;
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, targetFbo);
    gl.viewport(0, 0, dstW, dstH);
    gl.disable(gl.BLEND);

    if (view.splitChannel) {
      const splitPx = Math.max(0, Math.min(dstW, Math.round((view.splitPos ?? 0.5) * dstW)));
      gl.enable(gl.SCISSOR_TEST);
      if (splitPx > 0) {
        gl.scissor(0, 0, splitPx, dstH);
        this.drawCompositeChannel(
          primaryChannel,
          dstCanvasSize,
          style,
          p,
          seed,
          tile,
          view,
          uvRect,
          sunLx,
          sunLy
        );
      }
      if (splitPx < dstW) {
        gl.scissor(splitPx, 0, dstW - splitPx, dstH);
        this.drawCompositeChannel(
          view.splitChannel,
          dstCanvasSize,
          style,
          p,
          seed,
          tile,
          view,
          uvRect,
          sunLx,
          sunLy
        );
      }
      gl.disable(gl.SCISSOR_TEST);
    } else {
      this.drawCompositeChannel(
        primaryChannel,
        dstCanvasSize,
        style,
        p,
        seed,
        tile,
        view,
        uvRect,
        sunLx,
        sunLy
      );
    }
  }

  private computeTiledChunkPadPx(
    style: TextureStyle,
    p: GrassParams,
    resolution: number,
    channel: InternalRenderChannel,
    splitChannel: PbrMapChannel | null
  ): number {
    const samplesNeighbors = (ch: InternalRenderChannel | null) =>
      ch === 'normal' || ch === 'ao' || ch === 'orm';
    const minimumPx = samplesNeighbors(channel) || samplesNeighbors(splitChannel) ? 24 : 12;
    return computeChunkHaloPx(style, p, resolution, minimumPx);
  }

  /**
   * 4×4 Chunked Genuine 8K (8192×8192) GPU Atlas Renderer.
   * Renders 16 seamless padded 2048px chunks one by one into 4×4096×4096 GPU quadrant textures,
   * then frees transient scratch FBOs immediately. Peak VRAM is ~330 MB (vs ~1.5 GB native 8K),
   * eliminating iPadOS/iOS Jetsam crashes & GPU watchdog resets while preserving genuine 8K pixels!
   */
  private renderTiled8kAtlas(options: IncrementalRenderOptions): RenderHandle {
    const gl = this.gl;
    const {
      style,
      params: p,
      resolution,
      seed,
      tile,
      view,
      suppressCanvasComposite = false,
      onProgress,
      onComplete,
      onCancel,
    } = options;

    const tStart = performance.now();
    const gridN = 4;
    const totalChunks = gridN * gridN; // 16 chunks of 2048×2048
    const innerRes = Math.round(resolution / gridN); // 2048 for 8K
    const quadRes = innerRes * 2; // 4096 for 8K
    const primaryChannel: InternalRenderChannel =
      view.internalChannelOverride ?? view.mapChannel ?? 'albedo';
    const splitChannel: PbrMapChannel | null = view.splitChannel ?? null;

    this.clearTiledSinglePreviews();
    this.tiledAtlasActive = true;
    this.tiledAtlasComplete = false;
    this.tiledAtlasSize = resolution;
    this.lastTiledView = view;
    // The atlas quads are about to be overwritten, so no baked 8K frame is resident in them anymore
    this.bakedTiled8kQuadFrameIdx = [-1, -1, -1, -1];
    if (!suppressCanvasComposite) this.bakedOnScreen = false;
    // Chunk passes reuse the layer targets for sub-rects, so the full-tile layer cache is void
    this.layerParams = null;

    if (!this.ensureTiledAtlasQuads(quadRes)) {
      onComplete?.(performance.now() - tStart, 0);
      return { cancel: () => {} };
    }
    this.ensureTiledOverviewTex(2048);

    const splitQuadRes = this.constrainedGpu ? Math.min(2048, quadRes) : quadRes;
    const splitInnerRes = Math.round(splitQuadRes / 2);
    if (splitChannel) {
      if (!this.ensureTiledSplitQuads(splitQuadRes)) {
        this.clearTiledSplitQuads();
      } else {
        this.ensureTiledSplitOverviewTex(2048);
      }
    } else {
      this.clearTiledSplitQuads();
    }

    const padPx = this.computeTiledChunkPadPx(style, p, resolution, primaryChannel, splitChannel);
    const chunkFboRes = innerRes + padPx * 2;
    const padUv = padPx / resolution;
    const subMin = padPx / chunkFboRes;
    const subSpan = innerRes / chunkFboRes;
    const subRegion: [number, number, number, number] = [subMin, subMin, subSpan, subSpan];

    const hasAnyPlants = p.cloverFlecks > 0 || p.weeds > 0 || p.wildflowers > 0;
    this.ensureTargets(chunkFboRes, tile, hasAnyPlants);
    this.currentSeed = seed;
    this.currentTile = tile;
    this.currentStyle = style;

    this.ensureWeatherNoise(seed, tile);
    this.renderTerrainPass(p, seed, tile);

    const { slices, totalBlades } = this.computeSlices(p, style);
    const { prog: grassProg, vertsPerInstance } = this.getGrassProgramForStyle(style);
    const locOffset = this.getLoc(grassProg, 'uInstanceOffset');
    const locSliceIdx = this.getLoc(grassProg, 'uSliceIndex');
    const locSliceZ = this.getLoc(grassProg, 'uSliceZ');
    const locTBase = this.getLoc(grassProg, 'uTBase');
    const locTMid = this.getLoc(grassProg, 'uTMid');
    const locTTip = this.getLoc(grassProg, 'uTTip');
    const locLenMul = this.getLoc(grassProg, 'uLenMul');
    const locWMul = this.getLoc(grassProg, 'uWMul');
    const locShadowA = this.getLoc(grassProg, 'uShadowAlpha');
    const locUpper = this.getLoc(grassProg, 'uIsUpperLayer');
    const shadowVerts = style === 'raw' ? 33 : 9;
    const bladeOnlyVerts = vertsPerInstance - shadowVerts;
    const vertWeight = vertsPerInstance / 33;

    // Conservative per-frame GPU dispatch budget on Apple TBDR mobile GPUs to prevent watchdog resets
    const costBudgetPerTick = this.constrainedGpu ? 34000 : 88000;
    const baseInstPerTick = Math.max(1800, Math.floor(costBudgetPerTick / vertWeight));
    const chunkBatchSize = Math.max(
      1000,
      Math.min(baseInstPerTick, Math.floor(40000 / vertWeight))
    );

    const { sunLx, sunLy } = this.computeSunVectors(p);

    // Reveal smoothly top-to-bottom (row 0 = top gy=3, row 3 = bottom gy=0)
    const chunkOrder: { gx: number; gy: number }[] = [];
    for (let row = 0; row < gridN; row++) {
      const gy = gridN - 1 - row;
      for (let gx = 0; gx < gridN; gx++) {
        chunkOrder.push({ gx, gy });
      }
    }

    let cancelled = false;
    let cancelFrame: (() => void) | null = null;
    let lastStepTs = 0;
    let chunkIndex = 0;
    let chunkStarted = false;
    let currentUvRect: [number, number, number, number] = [0, 0, 0.25, 0.25];
    let currentPacked: PackedGrassData | null = null;
    let sliceIdx = 0;
    let sliceLocalOffset = 0;

    const cancel = () => {
      if (cancelled) return;
      cancelled = true;
      cancelFrame?.();
      if (this.activeCancel === cancel) {
        this.activeCancel = null;
        this.tiledJobActive = false;
      }
      this.releaseLayerTargets();
      onCancel?.();
    };
    this.activeCancel = cancel;
    this.tiledJobActive = true;

    const stepChunkFrame = (now = performance.now()) => {
      if (cancelled) return;
      if (
        this.disposed ||
        gl.isContextLost() ||
        !this.grassRT ||
        !this.groundRT ||
        !this.cloverRT ||
        !this.tiledAtlasQuads ||
        !this.tiledAtlasFbo
      ) {
        cancel();
        return;
      }
      if (lastStepTs > 0) this.tuneFrameBudget(now - lastStepTs);
      lastStepTs = now;
      const instPerTick = Math.floor(baseInstPerTick * this.frameBudgetScale);

      const { gx, gy } = chunkOrder[chunkIndex];

      if (!chunkStarted) {
        const innerSpan = 1 / gridN;
        currentUvRect = [
          gx * innerSpan - padUv,
          gy * innerSpan - padUv,
          innerSpan + padUv * 2,
          innerSpan + padUv * 2,
        ];

        this.renderGroundPass(p, seed, tile, style, currentUvRect);

        gl.bindFramebuffer(gl.FRAMEBUFFER, this.grassRT.fbo);
        gl.viewport(0, 0, this.grassRT.size, this.grassRT.size);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);

        currentPacked = this.ensurePackedGrassInstances(
          p,
          style,
          slices,
          seed,
          currentUvRect,
          Boolean(view.anim?.active),
          tile
        );
        sliceIdx = 0;
        sliceLocalOffset = 0;
        chunkStarted = true;
      }

      const usePacked = currentPacked !== null;
      const fallbackWrapMul = tile && !usePacked ? 9 : 1;

      this.bindGrassUniforms(
        grassProg,
        p,
        seed,
        tile,
        style,
        currentUvRect,
        view.anim,
        usePacked
      );

      let dispatchedThisTick = 0;
      while (sliceIdx < slices.length && dispatchedThisTick < instPerTick) {
        const L = slices[sliceIdx];
        const sliceLimit = usePacked ? currentPacked!.sliceCounts[sliceIdx] : L.count;
        if (sliceLimit <= 0) {
          sliceIdx++;
          sliceLocalOffset = 0;
          continue;
        }

        gl.uniform1ui(locSliceIdx, sliceIdx >>> 0);
        gl.uniform1f(locSliceZ, L.z);
        gl.uniform1f(locTBase, L.tBase);
        gl.uniform1f(locTMid, L.tMid);
        gl.uniform1f(locTTip, L.tTip);
        gl.uniform1f(locLenMul, L.lenMul);
        gl.uniform1f(locWMul, L.wMul);
        gl.uniform1f(locShadowA, L.shadow);
        gl.uniform1i(locUpper, L.z > 0.72 ? 1 : 0);

        const skipShadow = L.shadow <= 0.005;
        const firstVert = skipShadow ? shadowVerts : 0;
        const drawVerts = skipShadow ? bladeOnlyVerts : vertsPerInstance;

        const remainingInSlice = sliceLimit - sliceLocalOffset;
        const remainingBudget = instPerTick - dispatchedThisTick;

        if (usePacked) {
          const batch = Math.min(remainingInSlice, Math.max(400, Math.min(chunkBatchSize, remainingBudget)));
          const bufIdx = currentPacked!.sliceOffsets[sliceIdx] + sliceLocalOffset;
          gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 0, bufIdx * 4);
          gl.drawArraysInstanced(gl.TRIANGLES, firstVert, drawVerts, batch);
          sliceLocalOffset += batch;
          dispatchedThisTick += batch;
        } else {
          const allowedBlades = Math.max(
            400,
            Math.floor(Math.min(chunkBatchSize, remainingBudget) / fallbackWrapMul)
          );
          const batch = Math.min(remainingInSlice, allowedBlades);
          gl.uniform1ui(locOffset, sliceLocalOffset >>> 0);
          gl.drawArraysInstanced(gl.TRIANGLES, firstVert, drawVerts, batch * fallbackWrapMul);
          sliceLocalOffset += batch;
          dispatchedThisTick += batch * fallbackWrapMul;
        }

        if (sliceLocalOffset >= sliceLimit) {
          sliceIdx++;
          sliceLocalOffset = 0;
        }
      }

      if (usePacked) {
        gl.bindBuffer(gl.ARRAY_BUFFER, null);
        gl.bindVertexArray(this.emptyVao);
      }

      if (sliceIdx < slices.length) {
        // Chunk still has remaining grass slices — yield frame to keep GPU & iPadOS responsive
        gl.flush();
        const sliceFrac = sliceIdx / Math.max(1, slices.length);
        const overallFrac = (chunkIndex + sliceFrac * 0.85) / totalChunks;
        const pct = Math.min(99, Math.max(1, Math.round(overallFrac * 100)));
        onProgress?.({
          label: `8K ${chunkIndex + 1}/${totalChunks}`,
          pct,
          renderedBlades: Math.min(totalBlades, Math.round(overallFrac * totalBlades)),
          totalBlades,
        });
        cancelFrame = scheduleFrame(stepChunkFrame);
        return;
      }

      // Grass done for this chunk -> render clovers/plants -> composite inner 2048×2048 directly into quadrant atlas!
      if (hasAnyPlants) {
        this.renderCloverPass(p, seed, tile, style, currentUvRect, view.anim);
      }

      const qCol = gx >> 1; // 0 = left, 1 = right
      const qRow = gy >> 1; // 0 = bottom, 1 = top
      const qIdx = qRow * 2 + qCol; // 0=BL, 1=BR, 2=TL, 3=TR
      const dstX = (gx & 1) * innerRes;
      const dstY = (gy & 1) * innerRes;

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.tiledAtlasFbo);
      gl.framebufferTexture2D(
        gl.FRAMEBUFFER,
        gl.COLOR_ATTACHMENT0,
        gl.TEXTURE_2D,
        this.tiledAtlasQuads[qIdx],
        0
      );
      gl.viewport(dstX, dstY, innerRes, innerRes);
      gl.disable(gl.BLEND);
      gl.disable(gl.SCISSOR_TEST);

      this.drawCompositeChannel(
        primaryChannel,
        resolution,
        style,
        p,
        seed,
        tile,
        { tileGrid: 1, showSeams: false, anim: view.anim },
        currentUvRect,
        sunLx,
        sunLy,
        subRegion
      );

      if (splitChannel && this.tiledSplitQuads) {
        const splitDstX = (gx & 1) * splitInnerRes;
        const splitDstY = (gy & 1) * splitInnerRes;
        gl.framebufferTexture2D(
          gl.FRAMEBUFFER,
          gl.COLOR_ATTACHMENT0,
          gl.TEXTURE_2D,
          this.tiledSplitQuads[qIdx],
          0
        );
        gl.viewport(splitDstX, splitDstY, splitInnerRes, splitInnerRes);
        this.drawCompositeChannel(
          splitChannel,
          splitQuadRes * 2,
          style,
          p,
          seed,
          tile,
          { tileGrid: 1, showSeams: false, mapChannel: splitChannel, anim: view.anim },
          currentUvRect,
          sunLx,
          sunLy,
          subRegion
        );
      }

      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);

      // Update the matching 512×512 tile of the 2048×2048 mipmapped overview via exact 4×4 box downsample
      if (this.tiledOverviewTex && this.tiledOverviewRes > 0) {
        this.updateOverviewChunkFromQuad(
          this.tiledOverviewTex,
          this.tiledOverviewRes,
          this.tiledAtlasQuads[qIdx],
          quadRes,
          gx,
          gy,
          gridN
        );
        this.tiledOverviewReady = true;
      }
      if (splitChannel && this.tiledSplitQuads && this.tiledSplitOverviewTex && this.tiledSplitOverviewRes > 0) {
        this.updateOverviewChunkFromQuad(
          this.tiledSplitOverviewTex,
          this.tiledSplitOverviewRes,
          this.tiledSplitQuads[qIdx],
          splitQuadRes,
          gx,
          gy,
          gridN
        );
        this.tiledSplitOverviewReady = true;
      }

      this.tiledAtlasReady = true;
      this.tiledAtlasChannel = primaryChannel;
      this.tiledAtlasSplitChannel = splitChannel && this.tiledSplitQuads ? splitChannel : null;

      chunkIndex++;
      chunkStarted = false;

      if (!suppressCanvasComposite) {
        this.presentTiledAtlas(view);
      }
      gl.flush();

      if (chunkIndex < totalChunks) {
        const overallFrac = chunkIndex / totalChunks;
        const pct = Math.min(99, Math.max(1, Math.round(overallFrac * 100)));
        onProgress?.({
          label: `8K ${chunkIndex}/${totalChunks}`,
          pct,
          renderedBlades: Math.min(totalBlades, Math.round(overallFrac * totalBlades)),
          totalBlades,
        });
        cancelFrame = scheduleFrame(stepChunkFrame);
      } else {
        this.tiledAtlasComplete = true;
        this.tiledAtlasSeed = seed;
        this.tiledAtlasTile = tile;
        this.tiledAtlasStyle = style;
        this.tiledAtlasParamsSig = this.buildTiledAtlasSig(
          style,
          p,
          resolution,
          seed,
          tile,
          view.anim
        );
        // Immediately free ~35–57 MB of scratch chunk FBOs so steady-state VRAM stays minimal!
        this.releaseLayerTargets();
        if (!suppressCanvasComposite) {
          this.presentTiledAtlas(view);
        }
        gl.flush();
        this.activeCancel = null;
        this.tiledJobActive = false;
        onProgress?.({
          label: '100%',
          pct: 100,
          renderedBlades: totalBlades,
          totalBlades,
        });
        onComplete?.(performance.now() - tStart, totalBlades);
      }
    };

    stepChunkFrame();
    return { cancel };
  }

  // -----------------------------------------------------------------------
  // INCREMENTAL MULTI-LAYER ORCHESTRATOR
  // -----------------------------------------------------------------------
  public renderDirty(options: IncrementalRenderOptions): RenderHandle {
    if (this.disposed || this.gl.isContextLost()) {
      options.onCancel?.();
      return { cancel: () => {} };
    }

    const merged = this.mergeIntoActiveJob(options);
    if (merged) return merged;

    this.activeCancel?.();
    this.activeCancel = null;

    const {
      scope,
      style,
      params: p,
      resolution,
      workResolution,
      seed,
      tile,
      view,
      suppressCanvasComposite = false,
      interactive = false,
      onProgress,
      onComplete,
      onCancel,
    } = options;

    // Route full genuine 8K (> 4096px) through our low-memory 4×4 chunked GPU atlas pipeline!
    if (resolution > this.maxTextureSize && workResolution === undefined) {
      return this.renderTiled8kAtlas(options);
    }

    const is8kScrubPreview =
      resolution > this.maxTextureSize && workResolution !== undefined && !suppressCanvasComposite;
    if (is8kScrubPreview) {
      // Free full 8K quads during interactive slider scrubbing on constrained devices to minimize peak RAM
      if (this.constrainedGpu && this.tiledAtlasQuads) {
        this.deleteAtlasQuadSet(this.tiledAtlasQuads);
        this.tiledAtlasQuads = null;
        this.tiledAtlasQuadRes = 0;
        this.clearTiledSplitQuads();
        this.tiledAtlasReady = false;
      }
      this.tiledAtlasActive = true;
      this.tiledAtlasComplete = false;
      this.tiledShowingSinglePreview = true;
      this.lastTiledView = view;
    } else if (this.tiledAtlasActive && !suppressCanvasComposite) {
      // User switched down from 8K to <= 4K: immediately reclaim 256 MB+ of 8K atlas VRAM!
      this.clearTiledAtlas();
    }

    const tStart = performance.now();

    // Always render internal FBOs at a supersampled floor (>= 512px for normal renders,
    // >= 256px when an explicit workResolution requests fast animation bake) so every
    // resolution step down from 8K -> 4K -> ... -> 32px -> 16px faithfully adheres to its step up!
    const desiredWorkRes =
      workResolution !== undefined
        ? Math.max(256, Math.min(workResolution, this.maxTextureSize))
        : Math.max(512, Math.min(resolution, this.maxTextureSize));

    const reallocated = this.ensureTargets(desiredWorkRes, tile, hasPlants(p));
    const styleChanged = style !== this.currentStyle;
    const globalChanged =
      reallocated || seed !== this.currentSeed || tile !== this.currentTile || styleChanged;

    this.currentSeed = seed;
    this.currentTile = tile;
    this.currentStyle = style;

    // Edits made while Live Update was off (or lost to a cancelled frame) widen the scope here, so a
    // single-layer update can never leave another layer showing old settings.
    const dirty = this.collectDirtyLayerScopes(p);
    if (scope !== 'all') dirty.add(scope);
    const allLit = dirty.has('all-lit');
    const grassPose = grassPoseKey(p, view.anim);
    const plantPose = plantPoseKey(p, view.anim);

    const needTerrain =
      !this.hasTerrain || globalChanged || scope === 'all' || dirty.has('terrain');
    const needGround = !this.hasGround || needTerrain || allLit || dirty.has('ground');
    const needGrass =
      !this.hasGrass ||
      needTerrain ||
      allLit ||
      dirty.has('grass') ||
      this.grassPose !== grassPose;
    const needClover =
      !this.hasClover ||
      needTerrain ||
      allLit ||
      dirty.has('grass') ||
      dirty.has('clover') ||
      this.plantPose !== plantPose;

    this.layerParams = { ...p };
    this.plantPose = plantPose;
    if (needGrass) {
      this.grassPose = grassPose;
      this.grassSurface = grassSurfaceKey(style, p, view.anim);
    }

    this.ensureWeatherNoise(seed, tile);

    if (needTerrain) {
      this.renderTerrainPass(p, seed, tile);
    }
    if (needGround) {
      this.renderGroundPass(p, seed, tile, style);
    }
    if (needClover && !needGrass) {
      this.renderCloverPass(p, seed, tile, style, [0, 0, 1, 1], view.anim);
    }

    if (!needGrass) {
      if (!suppressCanvasComposite) {
        this.compositeToCanvas(style, p, resolution, seed, tile, view);
      }
      onComplete?.(performance.now() - tStart, 0);
      return { cancel: () => {} };
    }

    const gl = this.gl;
    if (!this.grassRT || !this.terrainRT) {
      onCancel?.();
      return { cancel: () => {} };
    }
    // The layer is incomplete until the last blade is drawn: a cancelled render must be redone
    this.hasGrass = false;
    if (needClover) this.hasClover = false;

    const { slices, totalBlades } = this.computeSlices(p, style);
    const { prog: grassProg, vertsPerInstance } = this.getGrassProgramForStyle(style);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.grassRT.fbo);
    gl.viewport(0, 0, this.grassRT.size, this.grassRT.size);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    const fullUvRect: [number, number, number, number] = [0, 0, 1, 1];
    const locOffset = this.getLoc(grassProg, 'uInstanceOffset');
    const locSliceIdx = this.getLoc(grassProg, 'uSliceIndex');
    const locSliceZ = this.getLoc(grassProg, 'uSliceZ');
    const locTBase = this.getLoc(grassProg, 'uTBase');
    const locTMid = this.getLoc(grassProg, 'uTMid');
    const locTTip = this.getLoc(grassProg, 'uTTip');
    const locLenMul = this.getLoc(grassProg, 'uLenMul');
    const locWMul = this.getLoc(grassProg, 'uWMul');
    const locShadowA = this.getLoc(grassProg, 'uShadowAlpha');
    const locUpper = this.getLoc(grassProg, 'uIsUpperLayer');

    const packedGrass = tile
      ? this.ensurePackedGrassInstances(
          p,
          style,
          slices,
          seed,
          fullUvRect,
          Boolean(view.anim?.active)
        )
      : null;
    const usePacked = packedGrass !== null;
    const fallbackWrapMul = tile && !usePacked ? 9 : 1;
    const totalGpuInstances = usePacked
      ? packedGrass.totalInstances
      : totalBlades * fallbackWrapMul;

    const shadowVerts = style === 'raw' ? 33 : 9;
    const bladeOnlyVerts = vertsPerInstance - shadowVerts;

    // Budget GPU work by ACTUAL rendered instances (compact ~1.2x border-only tiling instead of 9x!)
    const vertWeight = vertsPerInstance / 33;
    const effectiveCost = totalGpuInstances * vertWeight;

    const costBudgetPerFrame =
      this.currentWorkRes >= 6144
        ? 28000
        : this.currentWorkRes >= 3072
          ? 60000
          : this.currentWorkRes >= 2048
            ? 105000
            : this.currentWorkRes <= 512
              ? 260000
              : 165000;

    const baseInstPerFrame = Math.max(
      2400,
      Math.floor(costBudgetPerFrame / vertWeight)
    );
    const chunkInstSize = Math.max(
      1200,
      Math.min(baseInstPerFrame, Math.floor(48000 / vertWeight))
    );

    const syncLimit = this.currentWorkRes <= 512 ? 260000 : 165000;
    const runSync = effectiveCost <= syncLimit && this.currentWorkRes <= 1024;

    if (runSync) {
      this.bindGrassUniforms(grassProg, p, seed, tile, style, fullUvRect, view.anim, usePacked);
      for (let s = 0; s < slices.length; s++) {
        const L = slices[s];
        const sliceInstCount = usePacked ? packedGrass.sliceCounts[s] : L.count;
        if (sliceInstCount <= 0) continue;

        gl.uniform1ui(locSliceIdx, s >>> 0);
        gl.uniform1f(locSliceZ, L.z);
        gl.uniform1f(locTBase, L.tBase);
        gl.uniform1f(locTMid, L.tMid);
        gl.uniform1f(locTTip, L.tTip);
        gl.uniform1f(locLenMul, L.lenMul);
        gl.uniform1f(locWMul, L.wMul);
        gl.uniform1f(locShadowA, L.shadow);
        gl.uniform1i(locUpper, L.z > 0.72 ? 1 : 0);

        const skipShadow = L.shadow <= 0.005;
        const firstVert = skipShadow ? shadowVerts : 0;
        const drawVerts = skipShadow ? bladeOnlyVerts : vertsPerInstance;

        if (usePacked) {
          const baseOff = packedGrass.sliceOffsets[s];
          for (let offset = 0; offset < sliceInstCount; offset += chunkInstSize) {
            const batch = Math.min(chunkInstSize, sliceInstCount - offset);
            gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 0, (baseOff + offset) * 4);
            gl.drawArraysInstanced(gl.TRIANGLES, firstVert, drawVerts, batch);
          }
        } else {
          const stepBlades = Math.max(400, Math.floor(chunkInstSize / fallbackWrapMul));
          for (let offset = 0; offset < L.count; offset += stepBlades) {
            const batch = Math.min(stepBlades, L.count - offset);
            gl.uniform1ui(locOffset, offset >>> 0);
            gl.drawArraysInstanced(gl.TRIANGLES, firstVert, drawVerts, batch * fallbackWrapMul);
          }
        }
      }
      if (usePacked) {
        gl.bindBuffer(gl.ARRAY_BUFFER, null);
        gl.bindVertexArray(this.emptyVao);
      }

      this.hasGrass = true;
      if (needClover) {
        this.renderCloverPass(p, seed, tile, style, fullUvRect, view.anim);
      }
      if (!suppressCanvasComposite) {
        this.compositeToCanvas(style, p, resolution, seed, tile, view);
      }
      onComplete?.(performance.now() - tStart, totalBlades);
      return { cancel: () => {} };
    }

    // Smooth vertex-budgeted RAF dispatch for heavy 2K/3K/4K renders so GPU never stalls
    let cancelled = false;
    let cancelFrame: (() => void) | null = null;
    let lastStepTs = 0;
    let sliceIdx = 0;
    let sliceLocalOffset = 0;
    let renderedInstances = 0;
    let frameTick = 0;

    const cancel = () => {
      if (cancelled) return;
      cancelled = true;
      cancelFrame?.();
      if (this.activeCancel === cancel) this.activeCancel = null;
      if (this.activeJob === job) this.activeJob = null;
      onCancel?.();
    };
    const job: GrassRenderJob = {
      style,
      seed,
      tile,
      resolution,
      workRes: this.currentWorkRes,
      interactive,
      suppressed: suppressCanvasComposite,
      params: p,
      view,
      needClover,
      onComplete: onComplete ? [onComplete] : [],
      cancel,
    };
    this.activeCancel = cancel;
    this.activeJob = job;

    const stepFrame = (now = performance.now()) => {
      if (cancelled) return;
      if (this.disposed || gl.isContextLost()) {
        cancel();
        return;
      }
      if (lastStepTs > 0) this.tuneFrameBudget(now - lastStepTs);
      lastStepTs = now;
      const instPerFrame = Math.floor(baseInstPerFrame * this.frameBudgetScale);
      frameTick++;

      this.bindGrassUniforms(grassProg, p, seed, tile, style, fullUvRect, view.anim, usePacked);
      let dispatchedInstThisFrame = 0;

      while (sliceIdx < slices.length && dispatchedInstThisFrame < instPerFrame) {
        const L = slices[sliceIdx];
        const sliceLimit = usePacked ? packedGrass.sliceCounts[sliceIdx] : L.count;
        if (sliceLimit <= 0) {
          sliceIdx++;
          sliceLocalOffset = 0;
          continue;
        }

        gl.uniform1ui(locSliceIdx, sliceIdx >>> 0);
        gl.uniform1f(locSliceZ, L.z);
        gl.uniform1f(locTBase, L.tBase);
        gl.uniform1f(locTMid, L.tMid);
        gl.uniform1f(locTTip, L.tTip);
        gl.uniform1f(locLenMul, L.lenMul);
        gl.uniform1f(locWMul, L.wMul);
        gl.uniform1f(locShadowA, L.shadow);
        gl.uniform1i(locUpper, L.z > 0.72 ? 1 : 0);

        const skipShadow = L.shadow <= 0.005;
        const firstVert = skipShadow ? shadowVerts : 0;
        const drawVerts = skipShadow ? bladeOnlyVerts : vertsPerInstance;

        const remainingInSlice = sliceLimit - sliceLocalOffset;
        const remainingBudgetInst = instPerFrame - dispatchedInstThisFrame;

        if (usePacked) {
          const allowed = Math.min(chunkInstSize, remainingBudgetInst);
          const batch = Math.min(remainingInSlice, Math.max(400, allowed));
          const bufIndex = packedGrass.sliceOffsets[sliceIdx] + sliceLocalOffset;
          gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 0, bufIndex * 4);
          gl.drawArraysInstanced(gl.TRIANGLES, firstVert, drawVerts, batch);

          sliceLocalOffset += batch;
          renderedInstances += batch;
          dispatchedInstThisFrame += batch;
        } else {
          const allowedBlades = Math.min(
            Math.max(400, Math.floor(chunkInstSize / fallbackWrapMul)),
            Math.max(400, Math.floor(remainingBudgetInst / fallbackWrapMul))
          );
          const batch = Math.min(remainingInSlice, allowedBlades);
          gl.uniform1ui(locOffset, sliceLocalOffset >>> 0);
          gl.drawArraysInstanced(gl.TRIANGLES, firstVert, drawVerts, batch * fallbackWrapMul);

          sliceLocalOffset += batch;
          renderedInstances += batch * fallbackWrapMul;
          dispatchedInstThisFrame += batch * fallbackWrapMul;
        }

        if (sliceLocalOffset >= sliceLimit) {
          sliceIdx++;
          sliceLocalOffset = 0;
        }
      }

      if (usePacked) {
        gl.bindBuffer(gl.ARRAY_BUFFER, null);
        gl.bindVertexArray(this.emptyVao);
      }

      if (sliceIdx < slices.length) {
        // Composite live progress cleanly (skipped during off-screen baking so partial frames never flash!)
        if (!suppressCanvasComposite && !interactive) {
          const shouldComposite =
            this.currentWorkRes >= 6144
              ? style === 'painterly' || style === 'stylized'
                ? frameTick % 6 === 1
                : frameTick % 3 === 1
              : (style === 'painterly' || style === 'stylized') && this.currentWorkRes >= 3072
                ? frameTick % 3 === 1
                : true;
          if (shouldComposite) {
            this.compositeToCanvas(style, job.params, resolution, seed, tile, job.view);
          }
        }
        gl.flush();
        const frac = renderedInstances / Math.max(1, totalGpuInstances);
        const pct = Math.min(99, Math.round(frac * 100));
        const renderedBlades = Math.min(totalBlades, Math.round(frac * totalBlades));
        onProgress?.({
          label: `${pct}%`,
          pct,
          renderedBlades,
          totalBlades,
        });
        cancelFrame = scheduleFrame(stepFrame);
      } else {
        this.hasGrass = true;
        if (job.needClover) {
          this.renderCloverPass(job.params, seed, tile, style, fullUvRect, view.anim);
        }
        this.activeCancel = null;
        this.activeJob = null;
        if (!suppressCanvasComposite) {
          this.compositeToCanvas(style, job.params, resolution, seed, tile, job.view);
        }
        gl.flush();
        onProgress?.({
          label: '100%',
          pct: 100,
          renderedBlades: totalBlades,
          totalBlades,
        });
        for (const notify of job.onComplete) notify(performance.now() - tStart, totalBlades);
      }
    };

    stepFrame();
    return { cancel };
  }

  /**
   * Fold a light edit (color grading, weather, soil, plants) into the grass render that is already
   * running. Cancelling it instead used to leave the half-drawn grass on screen as if it were done.
   */
  private mergeIntoActiveJob(options: IncrementalRenderOptions): RenderHandle | null {
    const job = this.activeJob;
    const { scope, params: p, view, workResolution, resolution } = options;
    if (!job || job.suppressed || options.suppressCanvasComposite) return null;
    if (scope !== 'composite' && scope !== 'ground' && scope !== 'clover') return null;
    if (
      workResolution === undefined ||
      Math.max(256, Math.min(workResolution, this.maxTextureSize)) !== job.workRes ||
      resolution !== job.resolution ||
      options.style !== job.style ||
      options.seed !== job.seed ||
      options.tile !== job.tile ||
      grassPoseKey(p, view.anim) !== this.grassPose ||
      plantPoseKey(p, view.anim) !== this.plantPose
    ) {
      return null;
    }
    const dirty = this.collectDirtyLayerScopes(p);
    dirty.add(scope);
    if (dirty.has('terrain') || dirty.has('grass') || dirty.has('all-lit')) return null;

    this.ensureTargets(job.workRes, job.tile, hasPlants(p));
    this.layerParams = { ...p };
    job.params = p;
    job.view = view;
    if (dirty.has('ground')) {
      this.renderGroundPass(p, job.seed, job.tile, job.style);
    }
    if (dirty.has('clover') || !this.hasClover) {
      this.hasClover = false;
      job.needClover = true;
    }
    if (options.onComplete) job.onComplete.push(options.onComplete);
    return { cancel: job.cancel };
  }

  // -----------------------------------------------------------------------
  // OFF-SCREEN EXACT-RESOLUTION ANIMATION BAKER & PLAYBACK (16px..8K)
  // -----------------------------------------------------------------------
  private clearBakedPrefetches(): void {
    if (this.bakedStreamPrefetch) {
      const pf = this.bakedStreamPrefetch;
      this.bakedStreamPrefetch = null;
      if (!pf.consumed) {
        pf.consumed = true;
        void pf.promise.then((res) => res?.cleanup());
      }
    }
    if (this.bakedTiled8kPrefetch) {
      const pf = this.bakedTiled8kPrefetch;
      this.bakedTiled8kPrefetch = null;
      if (!pf.consumed) {
        pf.consumed = true;
        void pf.promise.then((res) => {
          for (const d of res.quads) d?.cleanup();
          if (res.splitQuads) {
            for (const d of res.splitQuads) d?.cleanup();
          }
        });
      }
    }
  }

  public clearBakedAnimation(): void {
    this.bakedSessionId++;
    this.clearBakedPrefetches();
    const gl = this.gl;
    if (!gl.isContextLost()) {
      for (const tex of this.bakedFrames) {
        gl.deleteTexture(tex);
      }
      if (this.bakedStreamTex) {
        gl.deleteTexture(this.bakedStreamTex);
      }
      for (const tex of this.bakedStreamProxyTexs) {
        gl.deleteTexture(tex);
      }
      for (const tex of this.bakedTiled8kOverviewTexs) {
        gl.deleteTexture(tex);
      }
      for (const tex of this.bakedTiled8kSplitOverviewTexs) {
        gl.deleteTexture(tex);
      }
    }
    this.bakedFrames = [];
    this.bakedLastPresentedIdx = -1;
    this.bakedStreamTex = null;
    this.bakedStreamBlobs = [];
    this.bakedStreamProxyTexs = [];
    this.bakedStreamProxyRes = 0;
    this.bakedStreamCurrentIdx = -1;
    this.bakedStreamPendingIdx = -1;
    this.bakedStreamDecoding = false;
    this.bakedTiled8kFrames = [];
    this.bakedTiled8kOverviewTexs = [];
    this.bakedTiled8kSplitOverviewTexs = [];
    this.bakedTiled8kOverviewRes = 0;
    this.bakedTiled8kOverviewIdx = -1;
    this.bakedTiled8kQuadFrameIdx = [-1, -1, -1, -1];
    this.bakedTiled8kPendingQuadsIdx = -1;
    this.bakedTiled8kPendingQuadMask = 0;
    this.bakedTiled8kDecodingQuads = false;
    this.bakedMode = 'none';
    this.bakedResolution = 0;
    this.bakedOnScreen = false;
  }

  public hasBakedAnimation(): boolean {
    return this.getBakedFrameCount() > 0 && this.bakedResolution > 0;
  }

  public getBakedFrameCount(): number {
    if (this.bakedMode === 'gpu') return this.bakedFrames.length;
    if (this.bakedMode === 'stream') return this.bakedStreamBlobs.length;
    if (this.bakedMode === 'tiled8k') return this.bakedTiled8kFrames.length;
    return 0;
  }

  public getBakedResolution(): number {
    return this.bakedResolution;
  }

  private isStreamFullResNeeded(tileGrid: number): boolean {
    if (this.bakedStreamProxyTexs.length === 0 || this.bakedStreamProxyRes <= 0) return true;
    const cam = this.viewportCamera;
    if (!cam || cam.fitSide <= 8) return false;
    const effDpr = Math.min(Math.max(1, cam.dpr || 1), 2);
    const tileDisplayPx = (Math.max(1, cam.fitSide * cam.zoom) * effDpr) / Math.max(1, tileGrid);
    return tileDisplayPx > this.bakedStreamProxyRes * 1.15;
  }

  private isTiled8kQuadsNeeded(tileGrid: number): boolean {
    const cam = this.viewportCamera;
    if (!cam || cam.fitSide <= 8) return false;
    const effDpr = Math.min(Math.max(1, cam.dpr || 1), 2);
    const stagePx = Math.max(1, cam.fitSide * cam.zoom) * effDpr;
    const grid = Math.max(1, tileGrid);
    const texelsPerPx = ((this.bakedResolution || 8192) * grid) / stagePx;
    return texelsPerPx < 3.4;
  }

  private getVisibleAtlasQuadrantMask(tileGrid: number): number {
    const cam = this.viewportCamera;
    if (!cam || cam.vpWidth <= 8 || cam.vpHeight <= 8 || cam.fitSide <= 8) return 0b1111;

    const stagePx = Math.max(1, cam.fitSide * cam.zoom);
    const uMin = 0.5 - (cam.vpWidth * 0.5 + cam.panX) / stagePx;
    const uMax = uMin + cam.vpWidth / stagePx;
    const vMin = 0.5 - (cam.vpHeight * 0.5 - cam.panY) / stagePx;
    const vMax = vMin + cam.vpHeight / stagePx;

    const u0 = Math.max(0, uMin);
    const u1 = Math.min(1, uMax);
    const v0 = Math.max(0, vMin);
    const v1 = Math.min(1, vMax);
    if (u1 <= u0 || v1 <= v0) return 0b1111;

    const g = Math.max(1, tileGrid);
    const intervalHitsHalves = (aRaw: number, bRaw: number): [boolean, boolean] => {
      const a = aRaw - 0.01;
      const b = bRaw + 0.01;
      if (b - a >= 1.0) return [true, true];
      const fa = ((a % 1) + 1) % 1;
      const fb = ((b % 1) + 1) % 1;
      if (fa <= fb) {
        return [fa < 0.5, fb >= 0.5];
      }
      return [true, true];
    };

    const [hitLeft, hitRight] = intervalHitsHalves(u0 * g, u1 * g);
    const [hitBot, hitTop] = intervalHitsHalves(v0 * g, v1 * g);

    let mask = 0;
    if (hitBot && hitLeft) mask |= 1 << 0;
    if (hitBot && hitRight) mask |= 1 << 1;
    if (hitTop && hitLeft) mask |= 1 << 2;
    if (hitTop && hitRight) mask |= 1 << 3;
    return mask || 0b1111;
  }

  private areAtlasQuadsReadyForFrame(frameIdx: number, mask: number): boolean {
    for (let q = 0; q < 4; q++) {
      if ((mask & (1 << q)) !== 0 && this.bakedTiled8kQuadFrameIdx[q] !== frameIdx) {
        return false;
      }
    }
    return true;
  }

  /**
   * Compute optimal playback canvas backbuffer size:
   * - Compact resolutions (<= 1024px): exact native resolution for crisp pixel grid
   * - High resolutions (1.5K..4K): fitted to physical stage display pixels (rounded to 256px steps)
   *   so zoomed-out 4K playback avoids copying 64 MB/frame through the compositor, while scaling
   *   seamlessly up to exact 4096×4096 native pixels the instant you zoom in!
   */
  private computePlaybackCanvasSize(tileGrid: number, sourceTexRes: number): number {
    const grid = Math.max(1, tileGrid);
    const fullTarget =
      grid > 1
        ? Math.min(this.maxTextureSize, Math.max(256, sourceTexRes * grid))
        : Math.min(this.maxTextureSize, sourceTexRes);

    if (fullTarget <= 1024) return fullTarget;

    const cam = this.viewportCamera;
    if (!cam || cam.fitSide <= 8) return fullTarget;

    const effDpr = Math.min(Math.max(1, cam.dpr || 1), 2);
    const stageDisplayPx = Math.max(1, cam.fitSide * cam.zoom) * effDpr;
    const stepped = Math.ceil(stageDisplayPx / 256) * 256;
    return Math.max(1024, Math.min(fullTarget, stepped));
  }

  /**
   * Blit any source texture into a target texture on the GPU in <0.1ms (used for compact proxy/overview frames).
   */
  private gpuBlitTexture(
    srcTex: WebGLTexture,
    dstTex: WebGLTexture,
    dstSize: number,
    generateMipmap = false
  ): void {
    const gl = this.gl;
    if (this.disposed || gl.isContextLost() || !this.bakeFbo) return;

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.bakeFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, dstTex, 0);
    gl.viewport(0, 0, dstSize, dstSize);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);

    const prog = this.getPlaybackProgram();
    gl.useProgram(prog);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, srcTex);
    gl.uniform1i(this.getLoc(prog, 'uFrameTex'), 0);
    gl.uniform1i(this.getLoc(prog, 'uTileGrid'), 1);
    gl.uniform1i(this.getLoc(prog, 'uShowSeams'), 0);
    gl.uniform1f(this.getLoc(prog, 'uCanvasSize'), dstSize);

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    if (generateMipmap) {
      gl.bindTexture(gl.TEXTURE_2D, dstTex);
      gl.generateMipmap(gl.TEXTURE_2D);
    }
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  /**
   * Encode an internal WebGL texture to a compact Blob in NATIVE WebGL row order (ZERO Y-flip!).
   * Matching UNPACK_FLIP_Y_WEBGL = 0 on upload enables the zero-copy GPU ImageBitmap fast path.
   */
  private async encodeTextureToBlob(
    tex: WebGLTexture,
    width: number,
    height: number,
    scratchCanvas: HTMLCanvasElement,
    scratchCtx: CanvasRenderingContext2D
  ): Promise<Blob | null> {
    if (this.disposed || this.gl.isContextLost() || !this.bakeFbo) return null;
    const gl = this.gl;

    if (scratchCanvas.width !== width || scratchCanvas.height !== height) {
      scratchCanvas.width = width;
      scratchCanvas.height = height;
    }

    const rowBytes = width * 4;
    // Cap CPU readback strip at <= 8 MB so even 4096×4096 quads stay light on iPadOS RAM
    const stripRows = Math.min(height, Math.max(64, Math.floor((8 * 1024 * 1024) / rowBytes)));
    const imgData = scratchCtx.createImageData(width, stripRows);
    const rawView = new Uint8Array(imgData.data.buffer);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.bakeFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);

    for (let glY = 0; glY < height; glY += stripRows) {
      const rows = Math.min(stripRows, height - glY);
      if (rows === stripRows) {
        gl.readPixels(0, glY, width, rows, gl.RGBA, gl.UNSIGNED_BYTE, rawView);
        scratchCtx.putImageData(imgData, 0, glY);
      } else {
        const tailImg = scratchCtx.createImageData(width, rows);
        gl.readPixels(
          0,
          glY,
          width,
          rows,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          new Uint8Array(tailImg.data.buffer)
        );
        scratchCtx.putImageData(tailImg, 0, glY);
      }
    }

    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    // Lossless PNG up to 1024px; near-lossless 0.96 JPEG above 1024px for ~10× smaller RAM & fast HW decode
    const mime = width <= 1024 ? 'image/png' : 'image/jpeg';
    const quality = width <= 1024 ? undefined : 0.96;

    return await new Promise<Blob | null>((resolve) => {
      scratchCanvas.toBlob((blob) => resolve(blob), mime, quality);
    });
  }

  private async decodeBlobToSource(
    blob: Blob
  ): Promise<{ source: TexImageSource; cleanup: () => void } | null> {
    if (typeof createImageBitmap === 'function') {
      try {
        const bmp = await createImageBitmap(blob, {
          premultiplyAlpha: 'none',
          colorSpaceConversion: 'none',
        });
        return {
          source: bmp,
          cleanup: () => {
            try {
              bmp.close();
            } catch {
              // ignore
            }
          },
        };
      } catch {
        // Fall through to default createImageBitmap / HTMLImageElement
        try {
          const bmp = await createImageBitmap(blob);
          return {
            source: bmp,
            cleanup: () => {
              try {
                bmp.close();
              } catch {
                // ignore
              }
            },
          };
        } catch {
          // Fall through to HTMLImageElement
        }
      }
    }
    return await new Promise<{ source: TexImageSource; cleanup: () => void } | null>((resolve) => {
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => {
        resolve({
          source: img,
          cleanup: () => URL.revokeObjectURL(url),
        });
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        resolve(null);
      };
      img.src = url;
    });
  }

  private uploadSourceToTexture(
    tex: WebGLTexture,
    source: TexImageSource,
    generateMipmap = false
  ): void {
    const gl = this.gl;
    if (this.disposed || gl.isContextLost()) return;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    // Internal Blobs are stored in native WebGL row order -> UNPACK_FLIP_Y_WEBGL=0 hits zero-copy GPU fast path!
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, source);
    if (generateMipmap) {
      gl.generateMipmap(gl.TEXTURE_2D);
    }
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  private drawPlaybackTexture(
    tex: WebGLTexture,
    view: Pick<RenderViewOptions, 'tileGrid' | 'showSeams'>,
    sourceTexRes: number = this.bakedResolution
  ): boolean {
    if (this.disposed || this.gl.isContextLost()) return false;
    const gl = this.gl;
    const grid = Math.max(1, view.tileGrid);
    const targetSize = this.computePlaybackCanvasSize(grid, sourceTexRes);

    if (this.canvas.width !== targetSize || this.canvas.height !== targetSize) {
      this.canvas.width = targetSize;
      this.canvas.height = targetSize;
    }

    const vpW = Math.max(1, gl.drawingBufferWidth);
    const vpH = Math.max(1, gl.drawingBufferHeight);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, vpW, vpH);
    gl.disable(gl.BLEND);

    const playbackProg = this.getPlaybackProgram();
    gl.useProgram(playbackProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.uniform1i(this.getLoc(playbackProg, 'uFrameTex'), 0);
    gl.uniform1i(this.getLoc(playbackProg, 'uTileGrid'), grid);
    gl.uniform1i(this.getLoc(playbackProg, 'uShowSeams'), view.showSeams ? 1 : 0);
    gl.uniform1f(this.getLoc(playbackProg, 'uCanvasSize'), Math.min(vpW, vpH));

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    return true;
  }

  private scheduleStreamPrefetch(nextIdx: number, session: number): void {
    const count = this.bakedStreamBlobs.length;
    if (count < 2 || session !== this.bakedSessionId || this.bakedMode !== 'stream') return;
    if (this.bakedStreamPrefetch && this.bakedStreamPrefetch.idx === nextIdx && !this.bakedStreamPrefetch.consumed) {
      return;
    }
    if (this.bakedStreamPrefetch) {
      const old = this.bakedStreamPrefetch;
      this.bakedStreamPrefetch = null;
      if (!old.consumed) {
        old.consumed = true;
        void old.promise.then((res) => res?.cleanup());
      }
    }
    const blob = this.bakedStreamBlobs[nextIdx];
    if (!blob) return;
    this.bakedStreamPrefetch = {
      idx: nextIdx,
      session,
      promise: this.decodeBlobToSource(blob),
      consumed: false,
    };
  }

  private async pumpBakedStreamDecode(): Promise<void> {
    if (this.bakedStreamDecoding) return;
    this.bakedStreamDecoding = true;
    const session = this.bakedSessionId;

    try {
      while (
        !this.disposed &&
        !this.gl.isContextLost() &&
        session === this.bakedSessionId &&
        this.bakedMode === 'stream' &&
        this.bakedStreamTex !== null &&
        this.bakedStreamPendingIdx >= 0 &&
        this.bakedStreamPendingIdx !== this.bakedStreamCurrentIdx
      ) {
        const idx = this.bakedStreamPendingIdx;
        const blob = this.bakedStreamBlobs[idx];
        if (!blob) break;

        let decoded: { source: TexImageSource; cleanup: () => void } | null = null;
        if (
          this.bakedStreamPrefetch &&
          this.bakedStreamPrefetch.idx === idx &&
          this.bakedStreamPrefetch.session === session &&
          !this.bakedStreamPrefetch.consumed
        ) {
          const pf = this.bakedStreamPrefetch;
          pf.consumed = true;
          this.bakedStreamPrefetch = null;
          decoded = await pf.promise;
        } else {
          decoded = await this.decodeBlobToSource(blob);
        }

        if (!decoded) break;

        if (
          this.disposed ||
          this.gl.isContextLost() ||
          session !== this.bakedSessionId ||
          this.bakedMode !== 'stream' ||
          !this.bakedStreamTex
        ) {
          decoded.cleanup();
          break;
        }

        this.uploadSourceToTexture(this.bakedStreamTex, decoded.source, false);
        decoded.cleanup();
        this.bakedStreamCurrentIdx = idx;

        // Only present exact full-res texture if this is still the displayed frame
        if (this.bakedOnScreen && this.bakedLastPresentedIdx === idx && this.isStreamFullResNeeded(this.bakedLastView.tileGrid)) {
          this.drawPlaybackTexture(this.bakedStreamTex, this.bakedLastView, this.bakedResolution);
        }

        // Background prefetch next frame off-main-thread while zoomed in
        if (this.isStreamFullResNeeded(this.bakedLastView.tileGrid)) {
          const nextIdx = (idx + 1) % this.bakedStreamBlobs.length;
          this.scheduleStreamPrefetch(nextIdx, session);
        }
      }
    } finally {
      this.bakedStreamDecoding = false;
    }
  }

  private decodeTiled8kFrameQuads(
    frameIdx: number,
    mask: number
  ): Promise<{
    quads: ({ source: TexImageSource; cleanup: () => void } | null)[];
    splitQuads: ({ source: TexImageSource; cleanup: () => void } | null)[] | null;
  }> {
    const frame = this.bakedTiled8kFrames[frameIdx];
    if (!frame) {
      return Promise.resolve({ quads: [null, null, null, null], splitQuads: null });
    }
    const quadPromises = frame.quads.map((b, q) =>
      (mask & (1 << q)) !== 0 ? this.decodeBlobToSource(b) : Promise.resolve(null)
    );
    const splitPromises =
      frame.splitQuads && this.tiledSplitQuads
        ? frame.splitQuads.map((b, q) =>
            (mask & (1 << q)) !== 0 ? this.decodeBlobToSource(b) : Promise.resolve(null)
          )
        : null;

    return Promise.all([
      Promise.all(quadPromises),
      splitPromises ? Promise.all(splitPromises) : Promise.resolve(null),
    ]).then(([quads, splitQuads]) => ({ quads, splitQuads }));
  }

  private scheduleTiled8kPrefetch(nextIdx: number, mask: number, session: number): void {
    const count = this.bakedTiled8kFrames.length;
    if (count < 2 || session !== this.bakedSessionId || this.bakedMode !== 'tiled8k') return;
    if (
      this.bakedTiled8kPrefetch &&
      this.bakedTiled8kPrefetch.idx === nextIdx &&
      (this.bakedTiled8kPrefetch.mask & mask) === mask &&
      !this.bakedTiled8kPrefetch.consumed
    ) {
      return;
    }
    if (this.bakedTiled8kPrefetch) {
      const old = this.bakedTiled8kPrefetch;
      this.bakedTiled8kPrefetch = null;
      if (!old.consumed) {
        old.consumed = true;
        void old.promise.then((res) => {
          for (const d of res.quads) d?.cleanup();
          if (res.splitQuads) {
            for (const d of res.splitQuads) d?.cleanup();
          }
        });
      }
    }
    this.bakedTiled8kPrefetch = {
      idx: nextIdx,
      mask,
      session,
      promise: this.decodeTiled8kFrameQuads(nextIdx, mask),
      consumed: false,
    };
  }

  private async pumpBakedTiled8kQuadsDecode(): Promise<void> {
    if (this.bakedTiled8kDecodingQuads) return;
    this.bakedTiled8kDecodingQuads = true;
    const session = this.bakedSessionId;

    try {
      while (
        !this.disposed &&
        !this.gl.isContextLost() &&
        session === this.bakedSessionId &&
        this.bakedMode === 'tiled8k' &&
        this.tiledAtlasQuads !== null &&
        this.bakedTiled8kPendingQuadsIdx >= 0
      ) {
        const idx = this.bakedTiled8kPendingQuadsIdx;
        const requestedMask = this.bakedTiled8kPendingQuadMask || 0b1111;

        // Only decode visible quadrants that aren't already uploaded for frame `idx`!
        let missingMask = 0;
        for (let q = 0; q < 4; q++) {
          if ((requestedMask & (1 << q)) !== 0 && this.bakedTiled8kQuadFrameIdx[q] !== idx) {
            missingMask |= 1 << q;
          }
        }
        if (missingMask === 0) break;

        let decoded: {
          quads: ({ source: TexImageSource; cleanup: () => void } | null)[];
          splitQuads: ({ source: TexImageSource; cleanup: () => void } | null)[] | null;
        };

        if (
          this.bakedTiled8kPrefetch &&
          this.bakedTiled8kPrefetch.idx === idx &&
          this.bakedTiled8kPrefetch.session === session &&
          (this.bakedTiled8kPrefetch.mask & missingMask) === missingMask &&
          !this.bakedTiled8kPrefetch.consumed
        ) {
          const pf = this.bakedTiled8kPrefetch;
          pf.consumed = true;
          this.bakedTiled8kPrefetch = null;
          decoded = await pf.promise;
        } else {
          decoded = await this.decodeTiled8kFrameQuads(idx, missingMask);
        }

        if (
          this.disposed ||
          this.gl.isContextLost() ||
          session !== this.bakedSessionId ||
          this.bakedMode !== 'tiled8k' ||
          !this.tiledAtlasQuads
        ) {
          for (const d of decoded.quads) d?.cleanup();
          if (decoded.splitQuads) {
            for (const d of decoded.splitQuads) d?.cleanup();
          }
          break;
        }

        for (let q = 0; q < 4; q++) {
          const dec = decoded.quads[q];
          if (dec) {
            this.uploadSourceToTexture(this.tiledAtlasQuads[q], dec.source, false);
            dec.cleanup();
            this.bakedTiled8kQuadFrameIdx[q] = idx;
          }
        }
        if (decoded.splitQuads && this.tiledSplitQuads) {
          for (let q = 0; q < 4; q++) {
            const dec = decoded.splitQuads[q];
            if (dec) {
              this.uploadSourceToTexture(this.tiledSplitQuads[q], dec.source, false);
              dec.cleanup();
            }
          }
        }

        if (this.bakedOnScreen && this.bakedTiled8kOverviewIdx === idx) {
          this.presentTiledAtlas(this.lastTiledView);
        }

        // Prefetch ONLY the visible quadrant(s) of the next frame off-main-thread
        if (this.isTiled8kQuadsNeeded(this.lastTiledView.tileGrid)) {
          const nextIdx = (idx + 1) % this.bakedTiled8kFrames.length;
          const nextMask = this.getVisibleAtlasQuadrantMask(this.lastTiledView.tileGrid);
          this.scheduleTiled8kPrefetch(nextIdx, nextMask, session);
        }
      }
    } finally {
      this.bakedTiled8kDecodingQuads = false;
    }
  }

  /**
   * Bake every frame [0..frameCount-1] completely off-screen at the EXACT selected resolution
   * (16px up to true genuine 8K 8192×8192) — never downgrading to 1K!
   * Automatically picks the optimal memory-safe tier:
   * - Tier 1 (GPU RGBA8 cache): <= 4096px when total frames fit inside VRAM budget (<0.1ms/frame)
   * - Tier 2 (GPU Proxy + Exact-res zero-flip Blobs): <= 4096px beyond Tier 1 budget (60fps full view + exact full-res close-up)
   * - Tier 3 (GPU Mipmapped Overviews + Visible-Quad Genuine 8K Blobs): 8192×8192 (60fps full view + genuine 8K close-up)
   */
  public async bakeAnimationLoop(options: BakeAnimationOptions): Promise<boolean> {
    if (this.disposed || this.gl.isContextLost()) return false;
    const gl = this.gl;

    this.activeCancel?.();
    this.activeCancel = null;
    this.clearBakedAnimation();

    if (!this.bakeFbo) {
      this.bakeFbo = gl.createFramebuffer();
      if (!this.bakeFbo) return false;
    }

    const {
      style,
      params: p,
      resolution,
      frameCount,
      seed,
      tile,
      tickScope,
      view,
      onProgress,
      isCancelled,
    } = options;

    const totalFrames = Math.max(2, Math.round(frameCount));
    const exactRes = Math.max(16, Math.round(resolution));

    // =========================================================================
    // TIER 3: TRUE GENUINE 8K (> maxTextureSize) CHUNKED ATLAS ANIMATION BAKER
    // =========================================================================
    if (exactRes > this.maxTextureSize) {
      const scratchCanvas = document.createElement('canvas');
      const scratchCtx = scratchCanvas.getContext('2d', { alpha: false });
      if (!scratchCtx) return false;

      // Size GPU-resident mipmapped overview frames so all N frames play at <0.15ms 60fps in VRAM!
      const ovBudget = this.constrainedGpu ? 104 * 1024 * 1024 : 360 * 1024 * 1024;
      const splitFactor = view.splitChannel ? 2 : 1;
      const maxOvSide = Math.sqrt(ovBudget / (totalFrames * splitFactor * 4 * 1.34));
      const gpuOvRes = Math.max(
        512,
        Math.min(2048, Math.floor(maxOvSide / 128) * 128)
      );

      const encodedFrames: {
        quads: [Blob, Blob, Blob, Blob];
        splitQuads?: [Blob, Blob, Blob, Blob];
      }[] = [];
      const overviewTexs: WebGLTexture[] = [];
      const splitOverviewTexs: WebGLTexture[] = [];

      const cleanupPartial8k = () => {
        if (!gl.isContextLost()) {
          for (const t of overviewTexs) gl.deleteTexture(t);
          for (const t of splitOverviewTexs) gl.deleteTexture(t);
        }
      };

      try {
        for (let f = 0; f < totalFrames; f++) {
          if (this.disposed || gl.isContextLost() || isCancelled?.()) {
            cleanupPartial8k();
            return false;
          }

          const phase = f / totalFrames;
          const frameView: RenderViewOptions = {
            tileGrid: 1,
            showSeams: false,
            mapChannel: view.mapChannel ?? 'albedo',
            splitChannel: view.splitChannel ?? null,
            splitPos: view.splitPos ?? 0.5,
            anim: { active: true, phase },
          };

          const rendered = await new Promise<boolean>((resolve) => {
            let finished = false;
            const handle = this.renderDirty({
              scope: 'all',
              style,
              params: p,
              resolution: exactRes as TextureResolution,
              seed,
              tile,
              view: frameView,
              suppressCanvasComposite: true,
              onProgress: (prog) => {
                if (isCancelled?.()) {
                  handle.cancel();
                  if (!finished) {
                    finished = true;
                    resolve(false);
                  }
                  return;
                }
                const overallPct = Math.min(
                  99,
                  Math.round(((f + (prog.pct / 100) * 0.88) / totalFrames) * 100)
                );
                onProgress?.({ frame: f + 1, totalFrames, pct: overallPct });
              },
              onComplete: () => {
                if (!finished) {
                  finished = true;
                  resolve(!isCancelled?.());
                }
              },
              onCancel: () => {
                if (!finished) {
                  finished = true;
                  resolve(false);
                }
              },
            });
          });

          if (
            !rendered ||
            this.disposed ||
            gl.isContextLost() ||
            isCancelled?.() ||
            !this.tiledAtlasQuads ||
            !this.tiledOverviewTex
          ) {
            cleanupPartial8k();
            return false;
          }

          // Snapshot GPU-resident mipmapped overview texture for zero-decode 60fps zoomed-out playback
          const ovTex = this.createMipmappedOverviewTex(gpuOvRes);
          if (!ovTex) {
            cleanupPartial8k();
            return false;
          }
          this.gpuBlitTexture(this.tiledOverviewTex, ovTex, gpuOvRes, true);
          overviewTexs.push(ovTex);

          if (view.splitChannel && this.tiledSplitOverviewTex) {
            const sovTex = this.createMipmappedOverviewTex(gpuOvRes);
            if (sovTex) {
              this.gpuBlitTexture(this.tiledSplitOverviewTex, sovTex, gpuOvRes, true);
              splitOverviewTexs.push(sovTex);
            }
          }

          // Encode 4 × 4096×4096 quads in native WebGL row order (~4 MB total per true 8K frame)
          const quadBlobs: Blob[] = [];
          for (let q = 0; q < 4; q++) {
            if (this.disposed || gl.isContextLost() || isCancelled?.()) {
              cleanupPartial8k();
              return false;
            }
            const qb = await this.encodeTextureToBlob(
              this.tiledAtlasQuads[q],
              this.tiledAtlasQuadRes,
              this.tiledAtlasQuadRes,
              scratchCanvas,
              scratchCtx
            );
            if (!qb) {
              cleanupPartial8k();
              return false;
            }
            quadBlobs.push(qb);
            await nextFrame();
          }

          let splitQuadBlobs: [Blob, Blob, Blob, Blob] | undefined;
          if (view.splitChannel && this.tiledSplitQuads) {
            const sqArr: Blob[] = [];
            for (let q = 0; q < 4; q++) {
              if (this.disposed || gl.isContextLost() || isCancelled?.()) {
                cleanupPartial8k();
                return false;
              }
              const sqb = await this.encodeTextureToBlob(
                this.tiledSplitQuads[q],
                this.tiledSplitQuadRes,
                this.tiledSplitQuadRes,
                scratchCanvas,
                scratchCtx
              );
              if (!sqb) {
                cleanupPartial8k();
                return false;
              }
              sqArr.push(sqb);
            }
            splitQuadBlobs = sqArr as [Blob, Blob, Blob, Blob];
          }

          encodedFrames.push({
            quads: quadBlobs as [Blob, Blob, Blob, Blob],
            splitQuads: splitQuadBlobs,
          });

          onProgress?.({
            frame: f + 1,
            totalFrames,
            pct: Math.round(((f + 1) / totalFrames) * 100),
          });
          await nextFrame();
        }

        if (this.disposed || gl.isContextLost() || isCancelled?.()) {
          cleanupPartial8k();
          return false;
        }

        const lastIdx = totalFrames - 1;
        this.bakedSessionId++;
        this.bakedTiled8kFrames = encodedFrames;
        this.bakedTiled8kOverviewTexs = overviewTexs;
        this.bakedTiled8kSplitOverviewTexs = splitOverviewTexs;
        this.bakedTiled8kOverviewRes = gpuOvRes;
        this.bakedResolution = exactRes;
        this.bakedMode = 'tiled8k';
        this.bakedTiled8kOverviewIdx = lastIdx;
        this.bakedTiled8kQuadFrameIdx = [lastIdx, lastIdx, lastIdx, lastIdx];
        this.bakedTiled8kPendingQuadsIdx = -1;
        this.bakedTiled8kPendingQuadMask = 0;
        this.tiledAtlasActive = true;
        this.tiledAtlasReady = true;
        this.tiledAtlasComplete = true;
        this.tiledAtlasSize = exactRes;
        this.tiledAtlasParamsSig = '';
        this.lastTiledView = {
          tileGrid: view.tileGrid,
          showSeams: view.showSeams,
          mapChannel: view.mapChannel ?? 'albedo',
          splitChannel: view.splitChannel ?? null,
          splitPos: view.splitPos ?? 0.5,
        };
        return true;
      } catch {
        cleanupPartial8k();
        return false;
      } finally {
        scratchCanvas.width = 0;
        scratchCanvas.height = 0;
      }
    }

    // =========================================================================
    // TIER 1 & TIER 2: EXACT RESOLUTION <= 4096px (16px..4K, NEVER DOWNGRADED!)
    // =========================================================================
    if (this.tiledAtlasActive) {
      // Reclaim 256 MB 8K static atlas when baking <= 4K animations
      this.clearTiledAtlas();
    }

    const bakeSize = exactRes;
    const workResForBake = Math.max(512, Math.min(bakeSize, this.maxTextureSize));
    const wrapMode = tile ? gl.REPEAT : gl.CLAMP_TO_EDGE;

    const rawBytesNeeded = totalFrames * bakeSize * bakeSize * 4;
    // Desktop GPUs easily hold 3K×48 (1.7 GB) and 4K×32 (2.0 GB) directly in VRAM with OOM fallback!
    const rawGpuBudget = this.constrainedGpu ? 200 * 1024 * 1024 : 2200 * 1024 * 1024;
    let useStreamTier = rawBytesNeeded > rawGpuBudget;

    const createSizedTexture = (size: number): WebGLTexture | null => {
      while (gl.getError() !== gl.NO_ERROR) {
        // clear prior errors before verifying alloc
      }
      const tex = gl.createTexture();
      if (!tex) return null;
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.RGBA8,
        size,
        size,
        0,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        null
      );
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);
      if (gl.getError() === gl.OUT_OF_MEMORY) {
        gl.deleteTexture(tex);
        return null;
      }
      return tex;
    };

    const renderSingleFrameIntoTex = async (
      f: number,
      targetTex: WebGLTexture,
      frameWeight: number
    ): Promise<boolean> => {
      const phase = f / totalFrames;
      const frameView: RenderViewOptions = {
        tileGrid: 1,
        showSeams: false,
        mapChannel: view.mapChannel ?? 'albedo',
        splitChannel: view.splitChannel ?? null,
        splitPos: view.splitPos ?? 0.5,
        anim: { active: true, phase },
      };

      const rendered = await new Promise<boolean>((resolve) => {
        let finished = false;
        const handle = this.renderDirty({
          scope: f === 0 ? 'all' : tickScope,
          style,
          params: p,
          resolution: bakeSize as TextureResolution,
          workResolution: workResForBake,
          seed,
          tile,
          view: frameView,
          suppressCanvasComposite: true,
          onProgress: (prog) => {
            if (isCancelled?.()) {
              handle.cancel();
              if (!finished) {
                finished = true;
                resolve(false);
              }
              return;
            }
            const overallPct = Math.min(
              99,
              Math.round(((f + (prog.pct / 100) * frameWeight) / totalFrames) * 100)
            );
            onProgress?.({ frame: f + 1, totalFrames, pct: overallPct });
          },
          onComplete: () => {
            if (!finished) {
              finished = true;
              resolve(!isCancelled?.());
            }
          },
          onCancel: () => {
            if (!finished) {
              finished = true;
              resolve(false);
            }
          },
        });
      });

      if (!rendered || this.disposed || gl.isContextLost() || isCancelled?.()) {
        return false;
      }

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.bakeFbo);
      gl.framebufferTexture2D(
        gl.FRAMEBUFFER,
        gl.COLOR_ATTACHMENT0,
        gl.TEXTURE_2D,
        targetTex,
        0
      );

      this.compositeToFramebuffer(
        this.bakeFbo,
        bakeSize,
        style,
        p,
        bakeSize,
        seed,
        tile,
        frameView
      );

      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.flush();
      return true;
    };

    // Attempt Tier 1 (direct GPU textures) when within raw budget; fall back to Tier 2 on OOM
    if (!useStreamTier) {
      const newFrames: WebGLTexture[] = [];
      let hitOom = false;
      try {
        for (let f = 0; f < totalFrames; f++) {
          if (this.disposed || gl.isContextLost() || isCancelled?.()) {
            for (const t of newFrames) gl.deleteTexture(t);
            return false;
          }

          const tex = createSizedTexture(bakeSize);
          if (!tex) {
            hitOom = true;
            break;
          }

          newFrames.push(tex);

          const ok = await renderSingleFrameIntoTex(f, tex, 1.0);
          if (!ok) {
            for (const t of newFrames) gl.deleteTexture(t);
            return false;
          }

          onProgress?.({
            frame: f + 1,
            totalFrames,
            pct: Math.round(((f + 1) / totalFrames) * 100),
          });
          await nextFrame();
        }

        if (!hitOom) {
          if (this.disposed || gl.isContextLost() || isCancelled?.()) {
            for (const t of newFrames) gl.deleteTexture(t);
            return false;
          }
          this.bakedSessionId++;
          this.bakedFrames = newFrames;
          this.bakedLastPresentedIdx = totalFrames - 1;
          this.bakedLastView = { tileGrid: view.tileGrid, showSeams: view.showSeams };
          this.bakedResolution = bakeSize;
          this.bakedMode = 'gpu';
          return true;
        }

        // OOM during Tier 1: free GPU frames and seamlessly continue in Tier 2 at the EXACT same resolution!
        for (const t of newFrames) {
          if (!gl.isContextLost()) gl.deleteTexture(t);
        }
        useStreamTier = true;
      } catch {
        for (const t of newFrames) {
          if (!gl.isContextLost()) gl.deleteTexture(t);
        }
        return false;
      }
    }

    // Tier 2: GPU-resident instant proxy textures (60fps full view!) + exact full-resolution zero-flip Blobs
    const streamTex = createSizedTexture(bakeSize);
    if (!streamTex) return false;

    const scratchCanvas = document.createElement('canvas');
    const scratchCtx = scratchCanvas.getContext('2d', { alpha: false });
    if (!scratchCtx) {
      gl.deleteTexture(streamTex);
      return false;
    }

    const proxyBudget = this.constrainedGpu ? 112 * 1024 * 1024 : 320 * 1024 * 1024;
    const rawProxySide = Math.sqrt(proxyBudget / (totalFrames * 4));
    const proxyRes = Math.max(
      512,
      Math.min(bakeSize, 2048, Math.floor(rawProxySide / 64) * 64)
    );

    const blobs: Blob[] = [];
    const proxyTexs: WebGLTexture[] = [];
    let proxyAllocOk = true;

    const cleanupPartialTier2 = () => {
      if (!gl.isContextLost()) {
        gl.deleteTexture(streamTex);
        for (const t of proxyTexs) gl.deleteTexture(t);
      }
    };

    try {
      for (let f = 0; f < totalFrames; f++) {
        if (this.disposed || gl.isContextLost() || isCancelled?.()) {
          cleanupPartialTier2();
          return false;
        }

        const ok = await renderSingleFrameIntoTex(f, streamTex, 0.85);
        if (!ok) {
          cleanupPartialTier2();
          return false;
        }

        if (proxyAllocOk) {
          const pTex = createSizedTexture(proxyRes);
          if (pTex) {
            this.gpuBlitTexture(streamTex, pTex, proxyRes, false);
            proxyTexs.push(pTex);
          } else {
            // If even tiny proxy allocation OOMs, release partial proxies and stream pure full-res Blobs
            for (const t of proxyTexs) {
              if (!gl.isContextLost()) gl.deleteTexture(t);
            }
            proxyTexs.length = 0;
            proxyAllocOk = false;
          }
        }

        const blob = await this.encodeTextureToBlob(
          streamTex,
          bakeSize,
          bakeSize,
          scratchCanvas,
          scratchCtx
        );
        if (!blob) {
          cleanupPartialTier2();
          return false;
        }

        blobs.push(blob);
        onProgress?.({
          frame: f + 1,
          totalFrames,
          pct: Math.round(((f + 1) / totalFrames) * 100),
        });
        await nextFrame();
      }

      if (this.disposed || gl.isContextLost() || isCancelled?.()) {
        cleanupPartialTier2();
        return false;
      }

      this.bakedSessionId++;
      this.bakedStreamTex = streamTex;
      this.bakedStreamBlobs = blobs;
      this.bakedStreamProxyTexs = proxyTexs;
      this.bakedStreamProxyRes = proxyTexs.length === totalFrames ? proxyRes : 0;
      this.bakedStreamCurrentIdx = totalFrames - 1;
      this.bakedStreamPendingIdx = -1;
      this.bakedLastPresentedIdx = totalFrames - 1;
      this.bakedLastView = { tileGrid: view.tileGrid, showSeams: view.showSeams };
      this.bakedResolution = bakeSize;
      this.bakedMode = 'stream';
      return true;
    } catch {
      cleanupPartialTier2();
      return false;
    } finally {
      scratchCanvas.width = 0;
      scratchCanvas.height = 0;
    }
  }

  /**
   * Bake all 5 PBR texture maps (Albedo, Normal, Height, Roughness, AO) across every
   * looping frame [0..frameCount-1] for smooth real-time playback inside the 3D Material Preview.
   */
  public async bakePbrAnimationLoop(
    options: BakePbrAnimationOptions
  ): Promise<PbrSnapshotSet[] | null> {
    if (this.disposed || this.gl.isContextLost()) return null;
    const gl = this.gl;

    this.activeCancel?.();
    this.activeCancel = null;

    const {
      style,
      params: p,
      resolution,
      frameCount,
      seed,
      tile,
      tickScope,
      restoreView,
      onProgress,
      isCancelled,
    } = options;

    const totalFrames = Math.max(2, Math.round(frameCount));
    // 3D PBR animation caches 5×2D canvases + 5×mipmapped WebGL textures (~47 bytes/px/frame)
    const maxPbrBytes = this.constrainedGpu ? 160 * 1024 * 1024 : 512 * 1024 * 1024;
    const maxPbrSide = Math.floor(Math.sqrt(maxPbrBytes / (totalFrames * 47)));
    const safePbrPow2 =
      maxPbrSide >= 1024 ? 1024 : maxPbrSide >= 512 ? 512 : 256;
    const bakeSize = Math.max(16, Math.min(resolution, this.maxTextureSize, safePbrPow2));
    const workResForBake = Math.max(512, Math.min(bakeSize, this.maxTextureSize));
    const isLowResCrisp = bakeSize <= 256;

    const channels: PbrMapChannel[] = ['albedo', 'normal', 'height', 'roughness', 'ao'];
    const pbrFrames: PbrSnapshotSet[] = [];
    const hadTiledAtlas = this.tiledAtlasActive && this.tiledAtlasReady;

    try {
      for (let f = 0; f < totalFrames; f++) {
        if (this.disposed || gl.isContextLost() || isCancelled?.()) {
          return null;
        }

        const phase = f / totalFrames;
        const frameAnim: AnimationRenderState = { active: true, phase };
        const frameView: RenderViewOptions = {
          tileGrid: 1,
          showSeams: false,
          mapChannel: 'albedo',
          anim: frameAnim,
        };

        const rendered = await new Promise<boolean>((resolve) => {
          let finished = false;
          const handle = this.renderDirty({
            scope: f === 0 ? 'all' : tickScope,
            style,
            params: p,
            resolution: bakeSize as TextureResolution,
            workResolution: workResForBake,
            seed,
            tile,
            view: frameView,
            suppressCanvasComposite: true,
            onProgress: (prog) => {
              if (isCancelled?.()) {
                handle.cancel();
                if (!finished) {
                  finished = true;
                  resolve(false);
                }
                return;
              }
              const overallPct = Math.min(
                99,
                Math.round(((f + prog.pct / 100) / totalFrames) * 100)
              );
              onProgress?.({ frame: f + 1, totalFrames, pct: overallPct });
            },
            onComplete: () => {
              if (!finished) {
                finished = true;
                resolve(!isCancelled?.());
              }
            },
            onCancel: () => {
              if (!finished) {
                finished = true;
                resolve(false);
              }
            },
          });
        });

        if (!rendered || this.disposed || gl.isContextLost() || isCancelled?.()) {
          return null;
        }

        const snap = {} as PbrSnapshotSet;
        for (const ch of channels) {
          this.compositeToCanvas(
            style,
            p,
            bakeSize as TextureResolution,
            seed,
            tile,
            { tileGrid: 1, showSeams: false, mapChannel: ch, anim: frameAnim },
            bakeSize
          );
          gl.finish();

          const actualSize = Math.max(
            16,
            Math.min(bakeSize, gl.drawingBufferWidth || bakeSize, gl.drawingBufferHeight || bakeSize)
          );
          const out = document.createElement('canvas');
          out.width = actualSize;
          out.height = actualSize;
          const ctx = out.getContext('2d', { alpha: false });
          if (ctx) {
            ctx.imageSmoothingEnabled = !isLowResCrisp;
            ctx.drawImage(this.canvas, 0, 0, actualSize, actualSize);
          }
          snap[ch] = out;
        }
        pbrFrames.push(snap);

        onProgress?.({
          frame: f + 1,
          totalFrames,
          pct: Math.round(((f + 1) / totalFrames) * 100),
        });

        // Yield 1 RAF so UI progress & cancel stay silky responsive
        await nextFrame();
      }

      if (this.disposed || gl.isContextLost() || isCancelled?.()) {
        return null;
      }

      if (hadTiledAtlas) {
        this.releaseLayerTargets();
        this.presentTiledAtlas(restoreView);
      } else {
        this.compositeToCanvas(style, p, resolution, seed, tile, restoreView);
      }
      return pbrFrames;
    } catch {
      return null;
    }
  }

  /**
   * Present a pre-baked exact-resolution animation frame onto the visible canvas.
   * - Tier 1 (GPU RGBA8): <0.1ms/frame directly from VRAM with viewport-fitted backbuffer
   * - Tier 2 (GPU Proxy + Zero-Flip Full-Res Stream): <0.1ms 60fps zoomed out + exact full-res close-up
   * - Tier 3 (GPU Mipmapped Overviews + Visible-Quad Genuine 8K): <0.15ms 60fps zoomed out + genuine 8K close-up
   */
  public presentBakedFrame(
    frameIndex: number,
    view: Pick<RenderViewOptions, 'tileGrid' | 'showSeams'>,
    _resolution: TextureResolution
  ): boolean {
    if (this.disposed || this.gl.isContextLost() || !this.hasBakedAnimation()) return false;
    const count = this.getBakedFrameCount();
    const idx = ((Math.floor(frameIndex) % count) + count) % count;
    this.bakedOnScreen = true;

    if (this.bakedMode === 'gpu') {
      const tex = this.bakedFrames[idx];
      if (!tex) return false;
      this.bakedLastPresentedIdx = idx;
      this.bakedLastView = { tileGrid: view.tileGrid, showSeams: view.showSeams };
      return this.drawPlaybackTexture(tex, view, this.bakedResolution);
    }

    if (this.bakedMode === 'stream') {
      if (!this.bakedStreamTex) return false;
      this.bakedLastPresentedIdx = idx;
      this.bakedLastView = { tileGrid: view.tileGrid, showSeams: view.showSeams };

      const needFull = this.isStreamFullResNeeded(view.tileGrid);
      if (!needFull && this.bakedStreamProxyTexs[idx]) {
        // Zoomed-out / full view: instant <0.1ms GPU-resident playback with zero decoding or PCIe stalls!
        return this.drawPlaybackTexture(
          this.bakedStreamProxyTexs[idx],
          view,
          this.bakedStreamProxyRes
        );
      }

      if (idx === this.bakedStreamCurrentIdx) {
        return this.drawPlaybackTexture(this.bakedStreamTex, view, this.bakedResolution);
      }

      // Immediately draw the exact frame's GPU proxy so playback never freezes while full-res upgrades
      if (this.bakedStreamProxyTexs[idx]) {
        this.drawPlaybackTexture(this.bakedStreamProxyTexs[idx], view, this.bakedStreamProxyRes);
      } else if (this.bakedStreamCurrentIdx >= 0) {
        this.drawPlaybackTexture(this.bakedStreamTex, view, this.bakedResolution);
      }
      this.bakedStreamPendingIdx = idx;
      void this.pumpBakedStreamDecode();
      return true;
    }

    if (this.bakedMode === 'tiled8k') {
      this.lastTiledView = {
        ...this.lastTiledView,
        tileGrid: view.tileGrid,
        showSeams: view.showSeams,
      };
      this.bakedTiled8kOverviewIdx = idx;

      if (this.isTiled8kQuadsNeeded(view.tileGrid)) {
        const mask = this.getVisibleAtlasQuadrantMask(view.tileGrid);
        if (!this.areAtlasQuadsReadyForFrame(idx, mask)) {
          this.bakedTiled8kPendingQuadsIdx = idx;
          this.bakedTiled8kPendingQuadMask = mask;
          void this.pumpBakedTiled8kQuadsDecode();
        }
      }
      return this.presentTiledAtlas(this.lastTiledView);
    }

    return false;
  }

  /**
   * Render the currently cached 8K tiled atlas (or single scrub preview) into a small
   * square 2D canvas without allocating any full-size 8K buffer.
   */
  private renderTiledAtlasTo2DCanvas(outSize: number): HTMLCanvasElement | null {
    if (this.disposed || this.gl.isContextLost()) return null;
    const useSingle = this.tiledShowingSinglePreview && this.tiledSinglePreviewRT !== null;
    if (!useSingle && (!this.tiledAtlasQuads || !this.tiledAtlasReady)) return null;

    const gl = this.gl;
    const size = Math.max(32, Math.min(outSize, 1024));
    const snapRT = createRenderTarget(gl, size, gl.CLAMP_TO_EDGE, gl.LINEAR);
    const prog = this.getTiledPresentProgram();

    gl.bindFramebuffer(gl.FRAMEBUFFER, snapRT.fbo);
    gl.viewport(0, 0, size, size);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.useProgram(prog);

    const quads = useSingle
      ? ([
          this.tiledSinglePreviewRT!.tex,
          this.tiledSinglePreviewRT!.tex,
          this.tiledSinglePreviewRT!.tex,
          this.tiledSinglePreviewRT!.tex,
        ] as const)
      : this.tiledAtlasQuads!;

    for (let i = 0; i < 4; i++) {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(gl.TEXTURE_2D, quads[i]);
      gl.uniform1i(this.getLoc(prog, `uQuad${i}`), i);
      gl.activeTexture(gl.TEXTURE4 + i);
      gl.bindTexture(gl.TEXTURE_2D, quads[i]);
      gl.uniform1i(this.getLoc(prog, `uSplit${i}`), 4 + i);
    }

    const baked8kOvTex =
      this.bakedMode === 'tiled8k' &&
      this.bakedTiled8kOverviewIdx >= 0 &&
      this.bakedTiled8kOverviewIdx < this.bakedTiled8kOverviewTexs.length
        ? this.bakedTiled8kOverviewTexs[this.bakedTiled8kOverviewIdx]
        : null;
    const overviewTex = useSingle
      ? null
      : baked8kOvTex ?? (this.tiledOverviewReady ? this.tiledOverviewTex : null);
    const overviewRes =
      baked8kOvTex !== null ? this.bakedTiled8kOverviewRes || 1024 : this.tiledOverviewRes || 2048;

    gl.activeTexture(gl.TEXTURE8);
    gl.bindTexture(gl.TEXTURE_2D, overviewTex ?? quads[0]);
    gl.uniform1i(this.getLoc(prog, 'uOverviewTex'), 8);
    gl.activeTexture(gl.TEXTURE9);
    gl.bindTexture(gl.TEXTURE_2D, overviewTex ?? quads[0]);
    gl.uniform1i(this.getLoc(prog, 'uSplitOverviewTex'), 9);

    gl.uniform4f(this.getLoc(prog, 'uViewUvRect'), 0, 0, 1, 1);
    gl.uniform2f(this.getLoc(prog, 'uViewportPx'), size, size);
    gl.uniform1f(
      this.getLoc(prog, 'uAtlasRes'),
      useSingle ? this.tiledSinglePreviewRT!.size : this.tiledAtlasSize || 8192
    );
    gl.uniform1f(
      this.getLoc(prog, 'uQuadRes'),
      useSingle ? this.tiledSinglePreviewRT!.size : this.tiledAtlasQuadRes || 4096
    );
    gl.uniform1f(this.getLoc(prog, 'uSplitQuadRes'), this.tiledAtlasQuadRes || 4096);
    gl.uniform1f(this.getLoc(prog, 'uOverviewRes'), overviewRes);
    gl.uniform1i(this.getLoc(prog, 'uSingleMode'), useSingle ? 1 : 0);
    gl.uniform1i(this.getLoc(prog, 'uHasOverview'), overviewTex ? 1 : 0);
    gl.uniform1i(this.getLoc(prog, 'uHasSplitOverview'), 0);
    gl.uniform1i(this.getLoc(prog, 'uForceOverview'), 0);
    gl.uniform1i(this.getLoc(prog, 'uTileGrid'), 1);
    gl.uniform1i(this.getLoc(prog, 'uShowSeams'), 0);
    gl.uniform1i(this.getLoc(prog, 'uHasSplit'), 0);
    gl.uniform1f(this.getLoc(prog, 'uSplitPos'), 0.5);

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    const pixels = new Uint8Array(size * size * 4);
    gl.readPixels(0, 0, size, size, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    deleteRenderTarget(gl, snapRT);

    const outCanvas = document.createElement('canvas');
    outCanvas.width = size;
    outCanvas.height = size;
    const ctx = outCanvas.getContext('2d');
    if (!ctx) return null;
    const imgData = ctx.createImageData(size, size);
    const dst = imgData.data;
    const rowBytes = size * 4;
    for (let y = 0; y < size; y++) {
      const srcOff = (size - 1 - y) * rowBytes;
      dst.set(pixels.subarray(srcOff, srcOff + rowBytes), y * rowBytes);
    }
    ctx.putImageData(imgData, 0, 0);
    return outCanvas;
  }

  /**
   * Synchronous single-pass full-tile render into scratch FBOs (capped at <= 2048px)
   * used when scratch layer FBOs were freed after an 8K tiled atlas completed.
   */
  private renderSyncScratchTile(
    size: number,
    style: TextureStyle,
    p: GrassParams,
    seed: number,
    tile: boolean,
    anim?: AnimationRenderState
  ): boolean {
    if (this.disposed || this.gl.isContextLost()) return false;
    const gl = this.gl;
    const workSize = Math.max(256, Math.min(size, this.maxTextureSize));
    const hasAnyPlants = p.cloverFlecks > 0 || p.weeds > 0 || p.wildflowers > 0;

    this.ensureTargets(workSize, tile, hasAnyPlants);
    this.ensureWeatherNoise(seed, tile);
    this.renderTerrainPass(p, seed, tile);
    this.renderGroundPass(p, seed, tile, style);

    if (!this.grassRT || !this.terrainRT) return false;
    const { slices } = this.computeSlices(p, style);
    const { prog: grassProg, vertsPerInstance } = this.getGrassProgramForStyle(style);
    const fullUvRect: [number, number, number, number] = [0, 0, 1, 1];

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.grassRT.fbo);
    gl.viewport(0, 0, this.grassRT.size, this.grassRT.size);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    const packedGrass = tile
      ? this.ensurePackedGrassInstances(p, style, slices, seed, fullUvRect, Boolean(anim?.active), tile)
      : null;
    const usePacked = packedGrass !== null;
    const fallbackWrapMul = tile && !usePacked ? 9 : 1;
    const shadowVerts = style === 'raw' ? 33 : 9;
    const bladeOnlyVerts = vertsPerInstance - shadowVerts;
    const locOffset = this.getLoc(grassProg, 'uInstanceOffset');
    const locSliceIdx = this.getLoc(grassProg, 'uSliceIndex');
    const locSliceZ = this.getLoc(grassProg, 'uSliceZ');
    const locTBase = this.getLoc(grassProg, 'uTBase');
    const locTMid = this.getLoc(grassProg, 'uTMid');
    const locTTip = this.getLoc(grassProg, 'uTTip');
    const locLenMul = this.getLoc(grassProg, 'uLenMul');
    const locWMul = this.getLoc(grassProg, 'uWMul');
    const locShadowA = this.getLoc(grassProg, 'uShadowAlpha');
    const locUpper = this.getLoc(grassProg, 'uIsUpperLayer');

    this.bindGrassUniforms(grassProg, p, seed, tile, style, fullUvRect, anim, usePacked);
    for (let s = 0; s < slices.length; s++) {
      const L = slices[s];
      const sliceCount = usePacked ? packedGrass.sliceCounts[s] : L.count;
      if (sliceCount <= 0) continue;
      gl.uniform1ui(locSliceIdx, s >>> 0);
      gl.uniform1f(locSliceZ, L.z);
      gl.uniform1f(locTBase, L.tBase);
      gl.uniform1f(locTMid, L.tMid);
      gl.uniform1f(locTTip, L.tTip);
      gl.uniform1f(locLenMul, L.lenMul);
      gl.uniform1f(locWMul, L.wMul);
      gl.uniform1f(locShadowA, L.shadow);
      gl.uniform1i(locUpper, L.z > 0.72 ? 1 : 0);

      const skipShadow = L.shadow <= 0.005;
      const firstVert = skipShadow ? shadowVerts : 0;
      const drawVerts = skipShadow ? bladeOnlyVerts : vertsPerInstance;
      const step = usePacked ? 24000 : Math.max(400, Math.floor(24000 / fallbackWrapMul));
      for (let offset = 0; offset < sliceCount; offset += step) {
        const batch = Math.min(step, sliceCount - offset);
        if (usePacked) {
          gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 0, (packedGrass.sliceOffsets[s] + offset) * 4);
          gl.drawArraysInstanced(gl.TRIANGLES, firstVert, drawVerts, batch);
        } else {
          gl.uniform1ui(locOffset, offset >>> 0);
          gl.drawArraysInstanced(gl.TRIANGLES, firstVert, drawVerts, batch * fallbackWrapMul);
        }
      }
    }
    if (usePacked) {
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      gl.bindVertexArray(this.emptyVao);
    }
    this.hasGrass = true;
    if (hasAnyPlants) {
      this.renderCloverPass(p, seed, tile, style, fullUvRect, anim);
    }
    return true;
  }

  /**
   * Capture a safe <=1024px PNG data URL for A/B Snapshot Compare without ever
   * calling canvas.toDataURL() on a massive 8K canvas.
   */
  public captureSnapshotDataUrl(maxDim = 1024): string | null {
    if (this.disposed || this.gl.isContextLost()) return null;
    if (this.tiledAtlasActive && (this.tiledAtlasReady || this.tiledShowingSinglePreview)) {
      const snapCanvas = this.renderTiledAtlasTo2DCanvas(maxDim);
      if (!snapCanvas) return null;
      const url = snapCanvas.toDataURL('image/png');
      snapCanvas.width = 0;
      snapCanvas.height = 0;
      return url;
    }
    const srcW = this.canvas.width;
    const srcH = this.canvas.height;
    if (srcW <= 0 || srcH <= 0) return null;
    const scale = Math.min(1, maxDim / Math.max(srcW, srcH));
    const dstW = Math.max(16, Math.round(srcW * scale));
    const dstH = Math.max(16, Math.round(srcH * scale));
    const out = document.createElement('canvas');
    out.width = dstW;
    out.height = dstH;
    const ctx = out.getContext('2d', { alpha: false });
    if (!ctx) return null;
    ctx.drawImage(this.canvas, 0, 0, dstW, dstH);
    const url = out.toDataURL('image/png');
    out.width = 0;
    out.height = 0;
    return url;
  }

  /**
   * Capture a clean single-tile Color (Albedo) thumbnail synchronously, even while
   * multi-tile preview, another PBR map channel, or 8K tiled atlas mode is active.
   */
  public withSingleTileFrame<T>(
    style: TextureStyle,
    p: GrassParams,
    resolution: TextureResolution,
    seed: number,
    tile: boolean,
    currentView: RenderViewOptions,
    fn: (canvas: HTMLCanvasElement) => T
  ): T {
    if (this.tiledAtlasActive) {
      if (this.tiledAtlasChannel === 'albedo' && (this.tiledAtlasReady || this.tiledShowingSinglePreview)) {
        const snapCanvas = this.renderTiledAtlasTo2DCanvas(512);
        if (snapCanvas) {
          try {
            return fn(snapCanvas);
          } finally {
            snapCanvas.width = 0;
            snapCanvas.height = 0;
          }
        }
      }
      // Viewing a non-albedo PBR map at 8K: render a quick 512px scratch albedo without touching 8K quads
      const hadScratch = Boolean(this.groundRT && this.grassRT && this.cloverRT);
      if (!hadScratch) {
        this.renderSyncScratchTile(512, style, p, seed, tile, currentView.anim);
      }
      this.compositeToCanvas(
        style,
        p,
        512,
        seed,
        tile,
        { tileGrid: 1, showSeams: false, mapChannel: 'albedo', anim: currentView.anim },
        512
      );
      this.gl.finish();
      const result = fn(this.canvas);
      if (!hadScratch) {
        this.releaseLayerTargets();
      }
      this.presentTiledAtlas(currentView);
      return result;
    }

    const needsSwitch =
      currentView.tileGrid > 1 ||
      currentView.showSeams ||
      (currentView.mapChannel && currentView.mapChannel !== 'albedo') ||
      Boolean(currentView.splitChannel);
    if (needsSwitch) {
      this.compositeToCanvas(
        style,
        p,
        resolution,
        seed,
        tile,
        { tileGrid: 1, showSeams: false, mapChannel: 'albedo', anim: currentView.anim },
        Math.min(resolution, this.maxTextureSize)
      );
      this.gl.finish();
    }
    const result = fn(this.canvas);
    if (needsSwitch) {
      this.compositeToCanvas(style, p, resolution, seed, tile, currentView);
    }
    return result;
  }

  /**
   * Capture all 5 PBR texture maps (Albedo, Normal, Height, Roughness, AO) into offscreen
   * canvases for the real-time interactive 3D PBR material preview.
   * Caps map size safely on 8K / Apple mobile GPUs so 5×2D + 5×3D mipmapped maps never OOM!
   */
  public capturePbrMapsFor3D(
    style: TextureStyle,
    p: GrassParams,
    resolution: TextureResolution,
    seed: number,
    tile: boolean,
    currentView: RenderViewOptions,
    previewSize: number = resolution
  ): PbrSnapshotSet | null {
    if (this.disposed || this.gl.isContextLost()) return null;
    // Layers are mid-render; the caller refreshes again as soon as the render completes
    if (this.activeJob || this.tiledJobActive) return null;

    // Cap 3D preview map size to avoid 5×8K 2D canvas + 5×8K mipmapped WebGL texture (~3 GB crash!)
    const max3dDim =
      resolution > this.maxTextureSize
        ? this.constrainedGpu
          ? 1024
          : 2048
        : this.constrainedGpu
          ? 2048
          : 4096;

    const needsScratchForTiled =
      this.tiledAtlasActive && (!this.groundRT || !this.grassRT || !this.cloverRT);

    if (needsScratchForTiled) {
      const scratchSize = Math.max(512, Math.min(previewSize, max3dDim));
      if (!this.renderSyncScratchTile(scratchSize, style, p, seed, tile, currentView.anim)) {
        return null;
      }
    } else if (!this.groundRT || !this.grassRT || !this.cloverRT) {
      return null;
    }

    const effectiveRes =
      resolution <= 512
        ? resolution
        : Math.min(resolution, this.currentWorkRes || resolution);
    const size = Math.max(16, Math.min(previewSize, effectiveRes, this.maxTextureSize, max3dDim));
    const isLowResCrisp = resolution <= 256;

    const channels: PbrMapChannel[] = ['albedo', 'normal', 'height', 'roughness', 'ao'];
    const result = {} as PbrSnapshotSet;

    for (const ch of channels) {
      this.compositeToCanvas(
        style,
        p,
        Math.min(resolution, this.maxTextureSize) as TextureResolution,
        seed,
        tile,
        { tileGrid: 1, showSeams: false, mapChannel: ch, anim: currentView.anim },
        size
      );
      this.gl.finish();

      const actualSize = Math.max(
        16,
        Math.min(
          size,
          this.gl.drawingBufferWidth || size,
          this.gl.drawingBufferHeight || size
        )
      );
      const out = document.createElement('canvas');
      out.width = actualSize;
      out.height = actualSize;
      const ctx = out.getContext('2d', { alpha: false });
      if (ctx) {
        ctx.imageSmoothingEnabled = !isLowResCrisp;
        ctx.drawImage(this.canvas, 0, 0, actualSize, actualSize);
      }
      result[ch] = out;
    }

    if (needsScratchForTiled) {
      this.releaseLayerTargets();
      this.presentTiledAtlas(currentView);
    } else {
      // Restore the 2D preview canvas to the user's current view
      this.compositeToCanvas(style, p, resolution, seed, tile, currentView);
    }
    return result;
  }

  /**
   * Resolve the internal GPU render channel, pixel transform, grayscale/alpha flags,
   * and 16-bit RG-height flag for a given export map key & format options.
   */
  private resolveExportChannelSpec(
    exportKey: ExportMapKey,
    resolution: TextureResolution,
    fmtOpts: ExportFormatOptions
  ): {
    internalChannel: InternalRenderChannel;
    transformMode: 'none' | 'invert_g' | 'orm_to_unity_mask';
    hasAlpha: boolean;
    isGrayscale: boolean;
    rg16HeightSource: boolean;
  } {
    if (exportKey === 'packed') {
      const isUnityMask = fmtOpts.channelPack === 'unity_mask';
      return {
        internalChannel: 'orm',
        transformMode: isUnityMask ? 'orm_to_unity_mask' : 'none',
        hasAlpha: isUnityMask,
        isGrayscale: false,
        rg16HeightSource: false,
      };
    }
    if (exportKey === 'normal') {
      return {
        internalChannel: 'normal',
        transformMode: fmtOpts.normalConvention === 'directx' ? 'invert_g' : 'none',
        hasAlpha: false,
        isGrayscale: false,
        rg16HeightSource: false,
      };
    }
    if (exportKey === 'height') {
      const useRg16 =
        fmtOpts.format === 'png16' &&
        (resolution >= 512 || this.gl.getExtension('EXT_color_buffer_float') !== null);
      return {
        internalChannel: useRg16 ? 'height16' : 'height',
        transformMode: 'none',
        hasAlpha: false,
        isGrayscale: true,
        rg16HeightSource: useRg16,
      };
    }
    if (exportKey === 'roughness' || exportKey === 'ao') {
      return {
        internalChannel: exportKey,
        transformMode: 'none',
        hasAlpha: false,
        isGrayscale: true,
        rg16HeightSource: false,
      };
    }
    return {
      internalChannel: 'albedo',
      transformMode: 'none',
      hasAlpha: false,
      isGrayscale: false,
      rg16HeightSource: false,
    };
  }

  /**
   * Read the currently rendered single-tile WebGL canvas (size × size) and encode into the
   * requested format (PNG8, PNG16, WebP, JPEG, TGA), applying DirectX normal flip or
   * Unity MaskMap channel remapping if needed.
   */
  private async encodeCanvasToFormattedBlob(
    size: number,
    exportKey: ExportMapKey,
    resolution: TextureResolution,
    fmtOpts: ExportFormatOptions,
    onProgress?: (pct: number) => void,
    isCancelled?: () => boolean
  ): Promise<Blob | null> {
    if (this.disposed || this.gl.isContextLost() || isCancelled?.()) return null;
    const spec = this.resolveExportChannelSpec(exportKey, resolution, fmtOpts);
    const effFormat = resolveExportFormatForTarget(fmtOpts.format, spec.hasAlpha);

    // Hardware-accelerated fast path when no pixel remapping / 16-bit / TGA is required
    if (
      spec.transformMode === 'none' &&
      !spec.rg16HeightSource &&
      !spec.hasAlpha &&
      (effFormat === 'png8' || effFormat === 'webp' || effFormat === 'jpeg')
    ) {
      const mime =
        effFormat === 'webp'
          ? 'image/webp'
          : effFormat === 'jpeg'
            ? 'image/jpeg'
            : 'image/png';
      const q = effFormat === 'png8' ? undefined : Math.max(0.5, Math.min(1, fmtOpts.quality));
      return new Promise<Blob | null>((resolve) => {
        if (this.canvas.toBlob) {
          this.canvas.toBlob((b) => resolve(b), mime, q);
        } else {
          resolve(null);
        }
      });
    }

    const gl = this.gl;
    const stripHeight = Math.min(128, size);
    const rawStrip = new Uint8Array(size * stripHeight * 4);
    const topDownStrip = new Uint8Array(size * stripHeight * 4);
    const rowStride = size * 4;

    return encodeStreamingRgbaToFormat({
      width: size,
      height: size,
      format: effFormat,
      quality: fmtOpts.quality,
      hasAlpha: spec.hasAlpha,
      isGrayscale: spec.isGrayscale,
      rg16HeightSource: spec.rg16HeightSource,
      stripHeight,
      isCancelled: () => this.disposed || gl.isContextLost() || Boolean(isCancelled?.()),
      onProgress: (frac) => onProgress?.(Math.round(frac * 100)),
      produceTopDownRgbaStrip: (topY, rows) => {
        const glY = size - (topY + rows);
        const sliceLen = size * rows * 4;
        const rawSlice = rows === stripHeight ? rawStrip : rawStrip.subarray(0, sliceLen);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.readPixels(0, glY, size, rows, gl.RGBA, gl.UNSIGNED_BYTE, rawSlice);

        const outSlice = rows === stripHeight ? topDownStrip : topDownStrip.subarray(0, sliceLen);
        for (let y = 0; y < rows; y++) {
          const srcOff = (rows - 1 - y) * rowStride;
          const dstOff = y * rowStride;
          outSlice.set(rawSlice.subarray(srcOff, srcOff + rowStride), dstOff);
        }
        transformRgbaBufferInPlace(outSlice, spec.transformMode);
        return outSlice;
      },
    });
  }

  /**
   * Stream a 2×2 quadrant GPU atlas (e.g. 4 × 4096×4096 = 8192×8192) directly into the
   * requested export format (PNG8, PNG16, TGA, WebP, JPEG) using 128-row readPixels strips.
   */
  private async encodeTiledAtlasToFormattedBlob(
    quads: [WebGLTexture, WebGLTexture, WebGLTexture, WebGLTexture],
    quadSize: number,
    exportKey: ExportMapKey,
    resolution: TextureResolution,
    fmtOpts: ExportFormatOptions,
    onProgress?: (pct: number) => void,
    isCancelled?: () => boolean
  ): Promise<Blob | null> {
    if (this.disposed || this.gl.isContextLost() || isCancelled?.()) return null;
    const fbo = this.ensureTiledAtlasFbo();
    if (!fbo) return null;

    const gl = this.gl;
    const fullSize = quadSize * 2;
    const spec = this.resolveExportChannelSpec(exportKey, resolution, fmtOpts);
    const effFormat = resolveExportFormatForTarget(fmtOpts.format, spec.hasAlpha);
    const stripHeight = Math.min(128, quadSize);
    const leftBuf = new Uint8Array(quadSize * stripHeight * 4);
    const rightBuf = new Uint8Array(quadSize * stripHeight * 4);
    const combinedStrip = new Uint8Array(fullSize * stripHeight * 4);
    const halfRowBytes = quadSize * 4;
    const fullRowBytes = fullSize * 4;

    try {
      const blob = await encodeStreamingRgbaToFormat({
        width: fullSize,
        height: fullSize,
        format: effFormat,
        quality: fmtOpts.quality,
        hasAlpha: spec.hasAlpha,
        isGrayscale: spec.isGrayscale,
        rg16HeightSource: spec.rg16HeightSource,
        stripHeight,
        isCancelled: () => this.disposed || gl.isContextLost() || Boolean(isCancelled?.()),
        onProgress: (frac) => onProgress?.(Math.round(frac * 100)),
        produceTopDownRgbaStrip: (yTop, rows) => {
          const isTopHalf = yTop < quadSize;
          const localTop = isTopHalf ? yTop : yTop - quadSize;
          const glY = quadSize - (localTop + rows);
          const leftTex = isTopHalf ? quads[2] : quads[0];
          const rightTex = isTopHalf ? quads[3] : quads[1];
          const halfSliceLen = quadSize * rows * 4;

          gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
          gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, leftTex, 0);
          gl.readPixels(
            0,
            glY,
            quadSize,
            rows,
            gl.RGBA,
            gl.UNSIGNED_BYTE,
            rows === stripHeight ? leftBuf : leftBuf.subarray(0, halfSliceLen)
          );

          gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, rightTex, 0);
          gl.readPixels(
            0,
            glY,
            quadSize,
            rows,
            gl.RGBA,
            gl.UNSIGNED_BYTE,
            rows === stripHeight ? rightBuf : rightBuf.subarray(0, halfSliceLen)
          );

          gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
          gl.bindFramebuffer(gl.FRAMEBUFFER, null);

          const outLen = fullSize * rows * 4;
          const outSlice =
            rows === stripHeight ? combinedStrip : combinedStrip.subarray(0, outLen);
          for (let y = 0; y < rows; y++) {
            const srcRow = (rows - 1 - y) * halfRowBytes;
            const dstRow = y * fullRowBytes;
            outSlice.set(leftBuf.subarray(srcRow, srcRow + halfRowBytes), dstRow);
            outSlice.set(rightBuf.subarray(srcRow, srcRow + halfRowBytes), dstRow + halfRowBytes);
          }
          transformRgbaBufferInPlace(outSlice, spec.transformMode);
          return outSlice;
        },
      });
      return blob;
    } catch {
      return null;
    }
  }

  /**
   * Export a clean single-tile Blob asynchronously for the active PBR map channel (or packed ORM/MaskMap)
   * in the chosen format (PNG8, PNG16, WebP, JPEG, TGA) and normal convention (OpenGL/DirectX).
   * For 8K (8192×8192), streams directly from the 4×4096 GPU atlas with minimal scratch memory!
   */
  public async exportPNGBlob(
    style: TextureStyle,
    p: GrassParams,
    resolution: TextureResolution,
    seed: number,
    tile: boolean,
    currentView: RenderViewOptions,
    onExportProgress?: (pct: number) => void,
    isCancelled?: () => boolean,
    formatOptions: ExportFormatOptions = DEFAULT_EXPORT_FORMAT_OPTIONS,
    exportKeyOverride?: ExportMapKey
  ): Promise<Blob | null> {
    if (this.disposed || this.gl.isContextLost() || isCancelled?.()) return null;
    const exportKey: ExportMapKey = exportKeyOverride ?? currentView.mapChannel ?? 'albedo';
    const spec = this.resolveExportChannelSpec(exportKey, resolution, formatOptions);

    if (resolution > this.maxTextureSize) {
      const expectedSig = this.buildTiledAtlasSig(
        style,
        p,
        resolution,
        seed,
        tile,
        currentView.anim
      );
      // Instant zero-rerender streaming export when our genuine 8K GPU atlas already holds this exact internal channel!
      if (
        this.bakedMode !== 'tiled8k' &&
        this.tiledAtlasComplete &&
        this.tiledAtlasQuads &&
        this.tiledAtlasSize === resolution &&
        this.tiledAtlasChannel === spec.internalChannel &&
        this.tiledAtlasSeed === seed &&
        this.tiledAtlasTile === tile &&
        this.tiledAtlasStyle === style &&
        this.tiledAtlasParamsSig === expectedSig &&
        !currentView.anim?.active
      ) {
        onExportProgress?.(5);
        const blob = await this.encodeTiledAtlasToFormattedBlob(
          this.tiledAtlasQuads,
          this.tiledAtlasQuadRes,
          exportKey,
          resolution,
          formatOptions,
          (pct) => onExportProgress?.(Math.min(99, Math.max(5, pct))),
          isCancelled
        );
        if (!isCancelled?.()) {
          onExportProgress?.(100);
        }
        return blob;
      }

      const maps = await this.exportTiledHighResPbrMaps(
        style,
        p,
        resolution,
        seed,
        tile,
        [exportKey],
        currentView,
        onExportProgress,
        true,
        isCancelled,
        formatOptions
      );
      return maps[exportKey] ?? null;
    }

    const singleSize = Math.max(16, Math.min(resolution, this.maxTextureSize));
    onExportProgress?.(40);
    this.compositeToCanvas(
      style,
      p,
      resolution,
      seed,
      tile,
      {
        tileGrid: 1,
        showSeams: false,
        mapChannel: exportKey === 'packed' ? 'ao' : exportKey,
        internalChannelOverride: spec.internalChannel,
        anim: currentView.anim,
      },
      singleSize
    );
    this.gl.finish();

    if (isCancelled?.()) return null;

    const actualBufDim = Math.min(this.gl.drawingBufferWidth, this.gl.drawingBufferHeight);
    if (actualBufDim < resolution) {
      const maps = await this.exportTiledHighResPbrMaps(
        style,
        p,
        resolution,
        seed,
        tile,
        [exportKey],
        currentView,
        onExportProgress,
        true,
        isCancelled,
        formatOptions
      );
      return maps[exportKey] ?? null;
    }

    onExportProgress?.(75);
    const blob = await this.encodeCanvasToFormattedBlob(
      singleSize,
      exportKey,
      resolution,
      formatOptions,
      (encPct) => onExportProgress?.(Math.min(99, 75 + Math.round(encPct * 0.24))),
      isCancelled
    );

    if (!this.disposed && !this.gl.isContextLost()) {
      this.compositeToCanvas(style, p, resolution, seed, tile, currentView);
    }
    if (!isCancelled?.()) {
      onExportProgress?.(100);
    }
    return isCancelled?.() ? null : blob;
  }

  /**
   * Render a fresh (style, resolution) variant ONCE and extract all requested PBR map
   * channels (Albedo, Normal, Height, Roughness, AO, and optional Packed ORM/MaskMap)
   * as single-tile Blobs in the chosen format & normal convention.
   */
  public async renderAndExportPbrMaps(
    style: TextureStyle,
    p: GrassParams,
    resolution: TextureResolution,
    seed: number,
    tile: boolean,
    channels: ExportMapKey[],
    onExportProgress?: (pct: number) => void,
    isCancelled?: () => boolean,
    anim?: AnimationRenderState,
    reuseTerrainGround = false,
    reuseScope: LayerDirtyScope = 'grass',
    formatOptions: ExportFormatOptions = DEFAULT_EXPORT_FORMAT_OPTIONS
  ): Promise<Partial<Record<ExportMapKey, Blob>>> {
    if (this.disposed || this.gl.isContextLost() || isCancelled?.()) return {};
    const uniqueChannels: ExportMapKey[] =
      channels.length > 0 ? Array.from(new Set(channels)) : ['albedo'];

    if (resolution > this.maxTextureSize) {
      return this.exportTiledHighResPbrMaps(
        style,
        p,
        resolution,
        seed,
        tile,
        uniqueChannels,
        {
          tileGrid: 1,
          showSeams: false,
          mapChannel: uniqueChannels[0] === 'packed' ? 'albedo' : uniqueChannels[0],
          anim,
        },
        onExportProgress,
        false,
        isCancelled,
        formatOptions
      );
    }

    const workResForExport = Math.max(512, Math.min(resolution, this.maxTextureSize));

    onExportProgress?.(4);
    const rendered = await new Promise<boolean>((resolve) => {
      let settled = false;
      const done = (ok: boolean) => {
        if (!settled) {
          settled = true;
          resolve(ok);
        }
      };
      const handle = this.renderDirty({
        scope: reuseTerrainGround ? reuseScope : 'all',
        style,
        params: p,
        resolution,
        workResolution: workResForExport,
        seed,
        tile,
        view: {
          tileGrid: 1,
          showSeams: false,
          mapChannel: uniqueChannels[0] === 'packed' ? 'albedo' : uniqueChannels[0],
          anim,
        },
        suppressCanvasComposite: true,
        onProgress: (prog) => {
          if (isCancelled?.()) {
            handle.cancel();
            done(false);
            return;
          }
          onExportProgress?.(Math.min(75, Math.max(4, Math.round(prog.pct * 0.74))));
        },
        onComplete: () => done(true),
        onCancel: () => done(false),
      });
    });

    if (!rendered || this.disposed || this.gl.isContextLost() || isCancelled?.()) return {};

    const singleSize = Math.max(16, Math.min(resolution, this.maxTextureSize));
    const out: Partial<Record<ExportMapKey, Blob>> = {};

    for (let i = 0; i < uniqueChannels.length; i++) {
      if (this.disposed || this.gl.isContextLost() || isCancelled?.()) break;
      const key = uniqueChannels[i];
      const spec = this.resolveExportChannelSpec(key, resolution, formatOptions);

      this.compositeToCanvas(
        style,
        p,
        resolution,
        seed,
        tile,
        {
          tileGrid: 1,
          showSeams: false,
          mapChannel: key === 'packed' ? 'ao' : key,
          internalChannelOverride: spec.internalChannel,
          anim,
        },
        singleSize
      );
      this.gl.finish();

      if (i === 0) {
        const actualBufDim = Math.min(this.gl.drawingBufferWidth, this.gl.drawingBufferHeight);
        if (actualBufDim < resolution) {
          return this.exportTiledHighResPbrMaps(
            style,
            p,
            resolution,
            seed,
            tile,
            uniqueChannels,
            {
              tileGrid: 1,
              showSeams: false,
              mapChannel: uniqueChannels[0] === 'packed' ? 'albedo' : uniqueChannels[0],
              anim,
            },
            onExportProgress,
            false,
            isCancelled,
            formatOptions
          );
        }
      }

      const blob = await this.encodeCanvasToFormattedBlob(
        singleSize,
        key,
        resolution,
        formatOptions,
        undefined,
        isCancelled
      );
      if (blob) out[key] = blob;
      onExportProgress?.(Math.min(99, 75 + Math.round(((i + 1) / uniqueChannels.length) * 24)));
    }

    onExportProgress?.(100);
    return out;
  }

  /**
   * Zero-2D-canvas 8K PBR exporter: renders one channel at a time via our seamless 4×4
   * chunked GPU atlas (peak ~330 MB VRAM) and streams each 8192×8192 map directly to the
   * requested format (PNG8, PNG16, TGA, WebP, JPEG) using 128-row readPixels strips!
   */
  private async exportTiledHighResPbrMaps(
    style: TextureStyle,
    p: GrassParams,
    resolution: TextureResolution,
    seed: number,
    tile: boolean,
    channels: ExportMapKey[],
    currentView: RenderViewOptions,
    onExportProgress?: (pct: number) => void,
    restoreAfter = true,
    isCancelled?: () => boolean,
    formatOptions: ExportFormatOptions = DEFAULT_EXPORT_FORMAT_OPTIONS
  ): Promise<Partial<Record<ExportMapKey, Blob>>> {
    if (this.disposed || this.gl.isContextLost() || isCancelled?.()) return {};
    const out: Partial<Record<ExportMapKey, Blob>> = {};
    const activeChannel: PbrMapChannel = currentView.mapChannel ?? 'albedo';

    const expectedSig = this.buildTiledAtlasSig(
      style,
      p,
      resolution,
      seed,
      tile,
      currentView.anim
    );
    const canReuseCached =
      this.bakedMode !== 'tiled8k' &&
      this.tiledAtlasComplete &&
      this.tiledAtlasQuads !== null &&
      this.tiledAtlasSize === resolution &&
      this.tiledAtlasSeed === seed &&
      this.tiledAtlasTile === tile &&
      this.tiledAtlasStyle === style &&
      this.tiledAtlasParamsSig === expectedSig &&
      !currentView.anim?.active;

    const cachedInternalCh = canReuseCached ? this.tiledAtlasChannel : null;

    // Order channels: cached channel FIRST (0 re-render!), activeChannel LAST (0 restore render!)
    const orderedChannels: ExportMapKey[] = [];
    const matchesCached = (k: ExportMapKey) =>
      cachedInternalCh !== null &&
      this.resolveExportChannelSpec(k, resolution, formatOptions).internalChannel ===
        cachedInternalCh;

    for (const k of channels) {
      if (matchesCached(k)) orderedChannels.push(k);
    }
    for (const k of channels) {
      if (!orderedChannels.includes(k) && k !== activeChannel) {
        orderedChannels.push(k);
      }
    }
    if (channels.includes(activeChannel) && !orderedChannels.includes(activeChannel)) {
      orderedChannels.push(activeChannel);
    }

    const totalChannels = Math.max(1, orderedChannels.length);

    // Free secondary split quads during export for maximum memory headroom
    if (this.tiledSplitQuads) {
      this.clearTiledSplitQuads();
    }

    for (let idx = 0; idx < orderedChannels.length; idx++) {
      if (this.disposed || this.gl.isContextLost() || isCancelled?.()) return out;
      const key = orderedChannels[idx];
      const spec = this.resolveExportChannelSpec(key, resolution, formatOptions);
      const basePct = (idx / totalChannels) * 100;
      const spanPct = 100 / totalChannels;

      const isAlreadyInAtlas =
        idx === 0 && spec.internalChannel === cachedInternalCh && this.tiledAtlasQuads !== null;

      if (!isAlreadyInAtlas) {
        const rendered = await new Promise<boolean>((resolve) => {
          let settled = false;
          const finish = (ok: boolean) => {
            if (!settled) {
              settled = true;
              resolve(ok);
            }
          };
          const handle = this.renderTiled8kAtlas({
            scope: 'all',
            style,
            params: p,
            resolution,
            seed,
            tile,
            view: {
              tileGrid: 1,
              showSeams: false,
              mapChannel: key === 'packed' ? 'ao' : key,
              internalChannelOverride: spec.internalChannel,
              anim: currentView.anim,
            },
            suppressCanvasComposite: true,
            onProgress: (prog) => {
              if (isCancelled?.()) {
                handle.cancel();
                finish(false);
                return;
              }
              onExportProgress?.(
                Math.min(99, Math.max(1, Math.round(basePct + (prog.pct / 100) * spanPct * 0.72)))
              );
            },
            onComplete: () => finish(!isCancelled?.()),
            onCancel: () => finish(false),
          });
        });

        if (
          !rendered ||
          !this.tiledAtlasQuads ||
          this.disposed ||
          this.gl.isContextLost() ||
          isCancelled?.()
        ) {
          return out;
        }
      }

      const encStartPct = isAlreadyInAtlas ? basePct : basePct + spanPct * 0.72;
      const encSpanPct = isAlreadyInAtlas ? spanPct : spanPct * 0.28;

      const blob = await this.encodeTiledAtlasToFormattedBlob(
        this.tiledAtlasQuads!,
        this.tiledAtlasQuadRes,
        key,
        resolution,
        formatOptions,
        (encPct) => {
          onExportProgress?.(
            Math.min(99, Math.max(1, Math.round(encStartPct + (encPct / 100) * encSpanPct)))
          );
        },
        isCancelled
      );
      if (blob) out[key] = blob;
    }

    if (restoreAfter && !this.disposed && !this.gl.isContextLost() && !isCancelled?.()) {
      const wantSplit = currentView.splitChannel ?? null;
      if (
        this.tiledAtlasComplete &&
        this.tiledAtlasChannel === activeChannel &&
        this.tiledAtlasSize === resolution &&
        (!wantSplit || this.tiledAtlasSplitChannel === wantSplit)
      ) {
        this.presentTiledAtlas(currentView);
      } else {
        await new Promise<void>((resolve) => {
          this.renderDirty({
            scope: 'all',
            style,
            params: p,
            resolution,
            seed,
            tile,
            view: currentView,
            onComplete: () => resolve(),
            onCancel: () => resolve(),
          });
        });
      }
    }

    if (!isCancelled?.()) {
      onExportProgress?.(100);
    }
    return out;
  }

  /**
   * @param releaseContext Pass true when the canvas itself is being discarded. Browsers cap live
   * WebGL contexts (~16) and otherwise keep the old one, with its VRAM, until garbage collection.
   */
  public dispose(releaseContext = false): void {
    if (this.disposed) return;
    this.activeCancel?.();
    this.activeCancel = null;
    this.disposed = true;
    this.releaseGpuResources();
    if (releaseContext) {
      this.gl.getExtension('WEBGL_lose_context')?.loseContext();
    }
  }

  private releaseGpuResources(): void {
    const gl = this.gl;
    if (gl.isContextLost()) {
      this.bakedSessionId++;
      this.clearBakedPrefetches();
      this.bakedFrames = [];
      this.bakedLastPresentedIdx = -1;
      this.bakedStreamTex = null;
      this.bakedStreamBlobs = [];
      this.bakedStreamProxyTexs = [];
      this.bakedStreamProxyRes = 0;
      this.bakedTiled8kFrames = [];
      this.bakedTiled8kOverviewTexs = [];
      this.bakedTiled8kSplitOverviewTexs = [];
      this.bakedTiled8kOverviewRes = 0;
      this.bakedTiled8kQuadFrameIdx = [-1, -1, -1, -1];
      this.bakedMode = 'none';
      this.bakedResolution = 0;
      this.bakeFbo = null;
      this.tiledAtlasFbo = null;
      this.tiledAtlasQuads = null;
      this.tiledSplitQuads = null;
      this.tiledOverviewTex = null;
      this.tiledOverviewReady = false;
      this.tiledSplitOverviewTex = null;
      this.tiledSplitOverviewReady = false;
      this.tiledSinglePreviewRT = null;
      this.tiledSingleSplitRT = null;
      this.tiledAtlasActive = false;
      this.tiledAtlasReady = false;
      this.tiledAtlasComplete = false;
      this.tiledAtlasParamsSig = '';
      this.terrainRT = null;
      this.weatherNoiseRT = null;
      this.hasWeatherNoise = false;
      this.flowMapRT = null;
      this.hasFlowMap = false;
      this.groundRT = null;
      this.grassRT = null;
      this.cloverRT = null;
      this.compositeTempRT = null;
      this.packedGrassVao = null;
      this.packedGrassBuf = null;
      this.packedGrassBufCapacity = 0;
      this.packedGrassCpu = null;
      this.packedGrassData = null;
      this.packedCloverVao = null;
      this.packedCloverBuf = null;
      this.packedCloverBufCapacity = 0;
      this.packedCloverCpu = null;
      this.packedCloverData = null;
      this.uniformCache.clear();
      return;
    }

    this.clearBakedAnimation();
    this.clearTiledAtlas();
    if (this.bakeFbo) {
      gl.deleteFramebuffer(this.bakeFbo);
      this.bakeFbo = null;
    }
    if (this.tiledAtlasFbo) {
      gl.deleteFramebuffer(this.tiledAtlasFbo);
      this.tiledAtlasFbo = null;
    }

    deleteRenderTarget(gl, this.terrainRT);
    deleteRenderTarget(gl, this.weatherNoiseRT);
    deleteRenderTarget(gl, this.flowMapRT);
    deleteRenderTarget(gl, this.groundRT);
    deleteRenderTarget(gl, this.grassRT);
    deleteRenderTarget(gl, this.cloverRT);
    deleteRenderTarget(gl, this.compositeTempRT);
    this.terrainRT = null;
    this.weatherNoiseRT = null;
    this.hasWeatherNoise = false;
    this.flowMapRT = null;
    this.hasFlowMap = false;
    this.groundRT = null;
    this.grassRT = null;
    this.cloverRT = null;
    this.compositeTempRT = null;

    if (this.packedGrassVao) gl.deleteVertexArray(this.packedGrassVao);
    if (this.packedGrassBuf) gl.deleteBuffer(this.packedGrassBuf);
    if (this.packedCloverVao) gl.deleteVertexArray(this.packedCloverVao);
    if (this.packedCloverBuf) gl.deleteBuffer(this.packedCloverBuf);
    this.packedGrassVao = null;
    this.packedGrassBuf = null;
    this.packedGrassBufCapacity = 0;
    this.packedGrassCpu = null;
    this.packedGrassData = null;
    this.packedCloverVao = null;
    this.packedCloverBuf = null;
    this.packedCloverBufCapacity = 0;
    this.packedCloverCpu = null;
    this.packedCloverData = null;

    gl.deleteProgram(this.terrainProg);
    if (this.weatherNoiseProg) gl.deleteProgram(this.weatherNoiseProg);
    if (this.flowNoiseProg) gl.deleteProgram(this.flowNoiseProg);
    gl.deleteProgram(this.groundProg);
    if (this.grassProgRaw) gl.deleteProgram(this.grassProgRaw);
    if (this.grassProgArt) gl.deleteProgram(this.grassProgArt);
    gl.deleteProgram(this.cloverProg);
    gl.deleteProgram(this.compositeColorStdProg);
    if (this.compositeColorStylizedProg) gl.deleteProgram(this.compositeColorStylizedProg);
    if (this.compositeColorOilProg) gl.deleteProgram(this.compositeColorOilProg);
    if (this.compositePbrProg) gl.deleteProgram(this.compositePbrProg);
    if (this.downsampleBlitProg) gl.deleteProgram(this.downsampleBlitProg);
    if (this.playbackProg) gl.deleteProgram(this.playbackProg);
    if (this.tiledPresentProg) gl.deleteProgram(this.tiledPresentProg);
    if (this.atlasOverviewBlitProg) gl.deleteProgram(this.atlasOverviewBlitProg);
    if (this.emptyVao) gl.deleteVertexArray(this.emptyVao);
    this.uniformCache.clear();
  }
}
