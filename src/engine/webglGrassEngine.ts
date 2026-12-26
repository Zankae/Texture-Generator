import type {
  DetailLevel,
  GrassParams,
  LayerDirtyScope,
  PbrMapChannel,
  TextureResolution,
  TileGridSize,
} from './schema';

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
  detailLevel: DetailLevel;
  params: GrassParams;
  resolution: TextureResolution;
  /** Optional internal render resolution override (e.g. 1280 while scrubbing 4K/8K grass) */
  workResolution?: number;
  seed: number;
  tile: boolean;
  view: RenderViewOptions;
  /** When true, renders into off-screen FBOs only without compositing partial chunks to the visible canvas. */
  suppressCanvasComposite?: boolean;
  onProgress?: (progress: RenderProgress) => void;
  onComplete?: (elapsedMs: number, totalBlades: number) => void;
  onCancel?: () => void;
}

export interface BakeAnimationOptions {
  detailLevel: DetailLevel;
  params: GrassParams;
  resolution: TextureResolution;
  /** Preview resolution for each baked VRAM frame (export always uses full workspace/LOD resolution). */
  bakeResolution: number;
  frameCount: number;
  seed: number;
  tile: boolean;
  tickScope: LayerDirtyScope;
  view: Omit<RenderViewOptions, 'anim'>;
  onProgress?: (info: { frame: number; totalFrames: number; pct: number }) => void;
  isCancelled?: () => boolean;
}

export interface BakePbrAnimationOptions {
  detailLevel: DetailLevel;
  params: GrassParams;
  resolution: TextureResolution;
  /** Target preview resolution per baked 5-map PBR frame (safely capped for 3D VRAM budget). */
  bakeResolution: number;
  frameCount: number;
  seed: number;
  tile: boolean;
  tickScope: LayerDirtyScope;
  restoreView: RenderViewOptions;
  onProgress?: (info: { frame: number; totalFrames: number; pct: number }) => void;
  isCancelled?: () => boolean;
}

function lodToInt(lod: DetailLevel): number {
  if (lod === 'low') return 0;
  if (lod === 'medium') return 1;
  if (lod === 'high') return 2;
  return 3;
}

function mapChannelToInt(ch?: PbrMapChannel): number {
  if (ch === 'normal') return 1;
  if (ch === 'height') return 2;
  if (ch === 'roughness') return 3;
  if (ch === 'ao') return 4;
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

vec2 grad2D(ivec2 cell, int period, uint seed) {
  int cx = cell.x;
  int cy = cell.y;
  if (period > 0) {
    cx = ((cx % period) + period) % period;
    cy = ((cy % period) + period) % period;
  }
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

  float n00 = dot(grad2D(i + ivec2(0, 0), period, seed), f - vec2(0.0, 0.0));
  float n10 = dot(grad2D(i + ivec2(1, 0), period, seed), f - vec2(1.0, 0.0));
  float n01 = dot(grad2D(i + ivec2(0, 1), period, seed), f - vec2(0.0, 1.0));
  float n11 = dot(grad2D(i + ivec2(1, 1), period, seed), f - vec2(1.0, 1.0));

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

// Shared grass blade palette & toroidal wrap helper for 100% cross-LOD continuity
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
// Shared identically across all 4 LOD tiers for strict spatial continuity!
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
      + c.x * uLargeRelief * 0.34
      + c.y * uSmallRelief * 0.20
      + c.z * uMicro * 0.08,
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

  float wLarge = (uLargeRelief * 0.28) / (0.65 + largeFreq * 0.35);
  float wSmall = (uSmallRelief * 0.24) / (0.55 + smallFreq * 0.38);
  float wMicro = (uMicro * 0.14) / (0.55 + 22.0 * 0.38);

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
// PASS 2: GROUND / SOIL / PEBBLES / THATCH / HILL-SHADING (All 4 LODs)
// =========================================================================
const GROUND_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 outColor;

uniform sampler2D uTerrain;
uniform vec4 uUvRect;
uniform int uLod;
uniform float uPixelGridRes;
uniform uint uSeed;
uniform bool uTile;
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

void main() {
  vec2 uv = uUvRect.xy + vUv * uUvRect.zw;
  if (uLod == 0) {
    uv = (floor(uv * uPixelGridRes) + 0.5) / uPixelGridRes;
  }

  float gritGrid = uLod == 0 ? max(16.0, uPixelGridRes) : (uLod == 1 ? 160.0 : (uLod == 3 ? 2048.0 : 1024.0));
  vec2 gCoord = floor(uv * gritGrid);
  if (uTile) gCoord = mod(gCoord, gritGrid);
  float grain = randFrom(uint(gCoord.x), uint(gCoord.y), uSeed + 101u);

  float pebbleGrid = uLod == 0 ? max(8.0, floor(uPixelGridRes * 0.5)) : (uLod == 1 ? 72.0 : (uLod == 3 ? 640.0 : 384.0));
  vec2 pCoord = floor(uv * pebbleGrid);
  if (uTile) pCoord = mod(pCoord, pebbleGrid);
  float pebble = randFrom(uint(pCoord.x), uint(pCoord.y), uSeed + 233u);

  // Medium painterly smooths harsh sand speckles into lush oil wash patches
  if (uLod == 1) {
    float wash = fbm2(uv + vec2(0.11, 0.27), 10.0, 3, uTile, uSeed + 149u);
    grain = mix(grain, wash, 0.72);
    pebble = mix(pebble, fbm2(uv + vec2(0.41, 0.19), 18.0, 2, uTile, uSeed + 263u), 0.75);
  }

  float g2 = grain * grain;
  float gritPulse = 1.0;
  if (uSoilGrit > 0.01) {
    if (uLod == 1) {
      gritPulse = 0.86 + grain * 0.30;
    } else {
      if (grain > 0.962 || pebble > 0.985) gritPulse = 1.52;
      else if (grain < 0.06) gritPulse = 0.54;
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

  vec4 tData = texture(uTerrain, uv);
  float h = tData.r;
  float nx = tData.g * 2.0 - 1.0;
  float ny = tData.b * 2.0 - 1.0;
  float bareNoise = tData.a;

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

  // Max LOD: Multi-scale pebble relief, damp moss/humus pockets, and micro fallen thatch fibers
  if (uLod == 3) {
    // Organic humus clumps & subtle damp moss micro-patches
    float humus = fbm2(uv + vec2(0.17, 0.83), 24.0, 3, uTile, uSeed + 1777u);
    col *= 0.84 + humus * 0.34;
    if (uSoilMoisture > 0.05) {
      float mossMask = smoothstep(0.56, 0.82, fbm2(uv + vec2(0.62, 0.21), 16.0, 3, uTile, uSeed + 1889u))
        * (1.0 - smoothstep(0.2, 0.8, h)) * uSoilMoisture;
      col = mix(col, vec3(24.0, 44.0, 14.0) * soilBri, mossMask * 0.55);
    }

    // Fine directional fallen straw / dead grass thatch in understory (100% tile-seamless integer lattice)
    if (uMaxThatch > 0.01) {
      vec2 tCellA = floor(uv * vec2(180.0, 540.0));
      vec2 tCellB = floor(vec2((uv.x + uv.y) * 180.0, (uv.x - uv.y) * 480.0));
      if (uTile) {
        tCellA = mod(tCellA, vec2(180.0, 540.0));
        tCellB = mod(tCellB, vec2(180.0, 480.0));
      } else {
        tCellB = abs(tCellB);
      }
      float fiberA = randFrom(uint(tCellA.x), uint(tCellA.y), uSeed + 2111u);
      float fiberB = randFrom(uint(tCellB.x), uint(tCellB.y), uSeed + 2237u);
      float strawMask = max(
        smoothstep(0.90, 0.99, fiberA),
        smoothstep(0.91, 0.99, fiberB)
      ) * uMaxThatch;
      vec3 thatchCol = vec3(92.0 + grain * 26.0, 76.0 + grain * 20.0, 38.0 + grain * 10.0) * soilBri;
      col = mix(col, thatchCol, strawMask * 0.72);
    }

    // Subtle directional sun catch on coarser pebbles (tile-seamless)
    if (uSoilGrit > 0.05) {
      vec2 stonePos = fract(uv * 320.0) - 0.5;
      float stoneDist = length(stonePos);
      vec2 sCell = floor(uv * 320.0);
      if (uTile) sCell = mod(sCell, 320.0);
      float stonePick = randFrom(uint(sCell.x), uint(sCell.y), uSeed + 2459u);
      if (stonePick > 0.88 && stoneDist < 0.36) {
        float rim = clamp(dot(normalize(stonePos + vec2(0.001)), uSunDir.xy), -1.0, 1.0);
        float stoneShade = 1.0 + rim * 0.42 * uSoilGrit;
        vec3 pebbleCol = vec3(74.0, 68.0, 56.0) * soilBri * stoneShade;
        col = mix(col, pebbleCol, (1.0 - smoothstep(0.22, 0.36, stoneDist)) * uSoilGrit * 0.65);
      }
    }
  }

  // Terrain hill-shading & crevice dampness
  float nz = sqrt(max(0.01, 1.0 - nx * nx - ny * ny));
  float ndotl = nx * uSunDir.x + ny * uSunDir.y + nz * uSunDir.z;
  float slopeShade = 1.0 + (ndotl - uSunDir.z) * (1.45 * uTerrainShadow + 0.35 * uReliefAmt);
  float creviceAO = 1.0 - (1.0 - h) * (0.48 * uTerrainShadow * uReliefAmt + 0.38 * uSoilMoisture);
  float terrainMul = clamp(slopeShade * creviceAO, 0.24, 1.65);

  col *= terrainMul;

  // Painterly ground temperature shift (cool mossy shadow crevices, warm sunlit earth)
  if (uLod == 1) {
    float coolShadow = clamp(1.0 - terrainMul, 0.0, 0.6);
    col.r -= coolShadow * 6.0;
    col.b += coolShadow * 10.0;
  }

  outColor = vec4(clamp(col / 255.0, vec3(2.0 / 255.0), vec3(1.0)), 1.0);
}
`;

// =========================================================================
// PASS 3A: HIGH LOD DETAILED 3D GRASS BLADES (3-Segment Ribbons — 33 Verts/Inst)
// Crisp three-segment curved blades with cast shadows and central midrib highlight.
// =========================================================================
const GRASS_HIGH_VS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uTerrain;
uniform sampler2D uWeatherNoise;
uniform vec4 uUvRect;
uniform uint uSeed;
uniform uint uInstanceOffset;
uniform uint uSliceIndex;
uniform bool uTile;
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
out float vIsShadow;

${GLSL_NOISE_LIB}
${GLSL_GRASS_SHARED}

void main() {
  vColor = vec4(0.0);
  vAcross = 0.0;
  vIsShadow = 0.0;

  int vid = gl_VertexID;
  bool isShadow = vid < 15;

  if (isShadow && uShadowAlpha <= 0.005) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vIsShadow = 1.0;
    return;
  }

  uint wrapCount = uTile ? 9u : 1u;
  uint rawInst = uint(gl_InstanceID);
  uint bladeId = (rawInst / wrapCount) + uInstanceOffset;
  uint wrapIdx = uTile ? (rawInst % 9u) : 0u;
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

  // Early edge-wrap and quadrant cull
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
    float fAng = fbm2(pos, uFlowFreq, 2, uTile, uSeed + 503u) * PI2 * 2.0;
    float fDiff = atan(sin(fAng - azimuth), cos(fAng - azimuth));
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

  float len3D = uLenBase * (1.0 + (hashToFloat(h9) - 0.5) * 1.3 * uLenVar) * uLenMul * localScale * terrainHeightScale;
  float projLen = max(0.00045, len3D * sin(inclRad));
  float tipHeightZ = len3D * cos(inclRad);
  float halfW = uWidthBase * (0.68 + hashToFloat(h10) * 0.64) * uWMul;

  float curveAmt = (hashToFloat(h11) - 0.5) * 2.0 * uCurvBase * (isSteep ? 0.45 : 1.0) * (1.0 - uHigh * 0.55);
  float sBendAmt = (hashToFloat(h12) - 0.5) * 2.0 * uSBendBase * (1.0 - uHigh * 0.45);
  if (uAnimActive > 0.5 && windMobility > 0.001) {
    curveAmt += (windAnim.x * uAnimGust * 0.30 + windAnim.w * uAnimFlutter * 0.22) * windMobility;
    sBendAmt += (windAnim.w * uAnimFlutter * 0.24 + windAnim.y * uAnimSwirl * 0.14) * windMobility;
  }

  vec2 dir = vec2(cos(azimuth), sin(azimuth));
  vec2 perp = vec2(-dir.y, dir.x);

  float bend = projLen * curveAmt;
  float wave = projLen * sBendAmt;

  vec2 p0 = root;
  vec2 p1 = root + dir * (projLen * 0.35) + perp * (bend * 0.24 + wave * 0.55);
  vec2 p2 = root + dir * (projLen * 0.70) + perp * (bend * 0.62 - wave * 0.45);
  vec2 p3 = root + dir * projLen + perp * (bend + wave * 0.15);

  vec2 finalPos;

  if (isShadow) {
    float shLen = tipHeightZ * uShadowScale * terrainShMul;
    vec2 s0 = p0 + uSunShadowDir * (shLen * 0.08);
    vec2 s1 = p1 + uSunShadowDir * (shLen * 0.38);
    vec2 s2 = p2 + uSunShadowDir * (shLen * 0.72);
    vec2 s3 = p3 + uSunShadowDir * shLen;

    float sw = halfW * 1.12;
    vec2 sl0 = s0 + perp * sw;
    vec2 sr0 = s0 - perp * sw;
    vec2 sl1 = s1 + perp * (sw * 0.75);
    vec2 sr1 = s1 - perp * (sw * 0.75);
    vec2 sl2 = s2 + perp * (sw * 0.42);
    vec2 sr2 = s2 - perp * (sw * 0.42);

    if      (vid == 0)  { finalPos = sl0; vAcross =  1.0; }
    else if (vid == 1)  { finalPos = sl1; vAcross =  1.0; }
    else if (vid == 2)  { finalPos = sr1; vAcross = -1.0; }
    else if (vid == 3)  { finalPos = sl0; vAcross =  1.0; }
    else if (vid == 4)  { finalPos = sr1; vAcross = -1.0; }
    else if (vid == 5)  { finalPos = sr0; vAcross = -1.0; }
    else if (vid == 6)  { finalPos = sl1; vAcross =  1.0; }
    else if (vid == 7)  { finalPos = sl2; vAcross =  1.0; }
    else if (vid == 8)  { finalPos = sr2; vAcross = -1.0; }
    else if (vid == 9)  { finalPos = sl1; vAcross =  1.0; }
    else if (vid == 10) { finalPos = sr2; vAcross = -1.0; }
    else if (vid == 11) { finalPos = sr1; vAcross = -1.0; }
    else if (vid == 12) { finalPos = sl2; vAcross =  1.0; }
    else if (vid == 13) { finalPos = s3;  vAcross =  0.0; }
    else                { finalPos = sr2; vAcross = -1.0; }

    vColor = vec4(5.0 / 255.0, 11.0 / 255.0, 3.0 / 255.0, uShadowAlpha);
    vIsShadow = 1.0;
  } else {
    float vr = hashToFloat(h13);
    int variant = vr < uDryProb ? 2 : (vr < uEmProb ? 1 : 0);
    float warmth = localTint + (hashToFloat(h14) - 0.5) * 0.8;
    float jit = (hashToFloat(h15) - 0.5) * 0.08;
    bool tipSpec = uIsUpperLayer && (hashToFloat(pcgHash(baseHash + 16u)) < 0.35);

    vec3 colBase = evalNeutralBladeColor(uTBase + jit * 0.5, warmth, variant, terrainShadeMul, false, uColorVar, uTipSpecular);
    vec3 colMid  = evalNeutralBladeColor(uTMid  + jit, warmth, variant, terrainShadeMul, false, uColorVar, uTipSpecular);
    vec3 colTip  = evalNeutralBladeColor(uTTip  + jit + (isSteep ? 0.03 : 0.0), warmth + 0.08, variant, terrainShadeMul, tipSpec, uColorVar, uTipSpecular);

    float w0 = halfW;
    float w1 = halfW * (0.78 - uTipTaper * 0.10);
    float w2 = halfW * (0.56 - uTipTaper * 0.24);
    float w3 = halfW * (1.0 - uTipTaper) * 0.42;

    vec2 bl0 = p0 + perp * w0;
    vec2 br0 = p0 - perp * w0;
    vec2 bl1 = p1 + perp * w1;
    vec2 br1 = p1 - perp * w1;
    vec2 bl2 = p2 + perp * w2;
    vec2 br2 = p2 - perp * w2;
    vec2 bl3 = p3 + perp * w3;
    vec2 br3 = p3 - perp * w3;

    int bvid = vid - 15;
    vec3 segCol;

    if      (bvid == 0)  { finalPos = bl0; vAcross =  1.0; segCol = colBase; }
    else if (bvid == 1)  { finalPos = bl1; vAcross =  1.0; segCol = colBase; }
    else if (bvid == 2)  { finalPos = br1; vAcross = -1.0; segCol = colBase; }
    else if (bvid == 3)  { finalPos = bl0; vAcross =  1.0; segCol = colBase; }
    else if (bvid == 4)  { finalPos = br1; vAcross = -1.0; segCol = colBase; }
    else if (bvid == 5)  { finalPos = br0; vAcross = -1.0; segCol = colBase; }
    else if (bvid == 6)  { finalPos = bl1; vAcross =  1.0; segCol = colMid; }
    else if (bvid == 7)  { finalPos = bl2; vAcross =  1.0; segCol = colMid; }
    else if (bvid == 8)  { finalPos = br2; vAcross = -1.0; segCol = colMid; }
    else if (bvid == 9)  { finalPos = bl1; vAcross =  1.0; segCol = colMid; }
    else if (bvid == 10) { finalPos = br2; vAcross = -1.0; segCol = colMid; }
    else if (bvid == 11) { finalPos = br1; vAcross = -1.0; segCol = colMid; }
    else if (bvid == 12) { finalPos = bl2; vAcross =  1.0; segCol = colTip; }
    else if (bvid == 13) { finalPos = bl3; vAcross =  0.3; segCol = colTip; }
    else if (bvid == 14) { finalPos = br3; vAcross = -0.3; segCol = colTip; }
    else if (bvid == 15) { finalPos = bl2; vAcross =  1.0; segCol = colTip; }
    else if (bvid == 16) { finalPos = br3; vAcross = -0.3; segCol = colTip; }
    else                 { finalPos = br2; vAcross = -1.0; segCol = colTip; }

    vColor = vec4(segCol, 1.0);
    vIsShadow = 0.0;
  }

  vec2 subPos = (finalPos - uUvRect.xy) / uUvRect.zw;
  gl_Position = vec4(subPos * 2.0 - 1.0, 0.0, 1.0);
}
`;

const GRASS_HIGH_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
in vec4 vColor;
in float vAcross;
in float vIsShadow;
out vec4 outColor;

void main() {
  float a = vColor.a;
  float fw = min(0.45, fwidth(vAcross));
  if (vIsShadow > 0.5) {
    float edge = 1.0 - smoothstep(0.55, 1.05, abs(vAcross));
    a *= mix(0.65, 1.0, edge);
    outColor = vec4(vColor.rgb * a, a);
  } else {
    float aa = 1.0 - smoothstep(1.0 - fw * 0.75, 1.0 + fw * 0.25, abs(vAcross));
    float midrib = 1.0 + (1.0 - abs(vAcross)) * 0.045;
    float finalA = a * aa;
    if (finalA < 0.01) discard;
    outColor = vec4(clamp(vColor.rgb * midrib, 0.0, 1.0) * finalA, finalA);
  }
}
`;

// =========================================================================
// PASS 3B: MAX LOD ULTRA-BOTANICAL 6-SEGMENT GRASS (69 Verts/Instance)
// • 6 smooth cubic-arch segments + organic ribbon twist & V-fold cross-section
// • 6-segment tapered penumbra shadow
// • Continuous root-to-tip botanical color gradient + sheath darkening + dry micro-tips
// • Longitudinal leaf veins, raised central midrib, backlit SSS & cuticle/dew sheen
// =========================================================================
const GRASS_MAX_VS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uTerrain;
uniform sampler2D uWeatherNoise;
uniform vec4 uUvRect;
uniform uint uSeed;
uniform uint uInstanceOffset;
uniform uint uSliceIndex;
uniform bool uTile;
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

  uint wrapCount = uTile ? 9u : 1u;
  uint rawInst = uint(gl_InstanceID);
  uint bladeId = (rawInst / wrapCount) + uInstanceOffset;
  uint wrapIdx = uTile ? (rawInst % 9u) : 0u;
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
    float fAng = fbm2(pos, uFlowFreq, 2, uTile, uSeed + 503u) * PI2 * 2.0;
    float fDiff = atan(sin(fAng - azimuth), cos(fAng - azimuth));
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

const GRASS_MAX_FS = /* glsl */ `#version 300 es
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
// PASS 3C: LOW (PIXEL ART) & MEDIUM (PAINTERLY OIL) 2-SEGMENT GRASS (21 Verts)
// Fast, expressive, stylistically distinct while anchored to the exact same
// tuft grid, terrain heightmap, wind flow, and base colors!
// =========================================================================
const GRASS_STYLIZED_VS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uTerrain;
uniform sampler2D uWeatherNoise;
uniform vec4 uUvRect;
uniform int uLod; // 0 = Low Pixel Art, 1 = Medium Painterly Oil
uniform float uPixelGridRes;
uniform float uPixelCluster;
uniform float uOilBrushScale;
uniform int uOilBrushType;
uniform float uOilColorJitter;

uniform uint uSeed;
uniform uint uInstanceOffset;
uniform uint uSliceIndex;
uniform bool uTile;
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

${GLSL_NOISE_LIB}
${GLSL_GRASS_SHARED}

void main() {
  vColor = vec4(0.0);
  vAcross = 0.0;
  vAlong = 0.0;
  vIsShadow = 0.0;
  vBladeRand = 0.0;

  // 9 shadow verts (1 quad + 1 tip tri) + 12 blade verts (2 quads) = 21 verts
  int vid = gl_VertexID;
  bool isShadow = vid < 9;

  if (isShadow && uShadowAlpha <= 0.005) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vIsShadow = 1.0;
    return;
  }

  uint wrapCount = uTile ? 9u : 1u;
  uint rawInst = uint(gl_InstanceID);
  uint bladeId = (rawInst / wrapCount) + uInstanceOffset;
  uint wrapIdx = uTile ? (rawInst % 9u) : 0u;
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

  // In Low Pixel Art, stronger cluster cohesion creates readable iconic pixel-art tufts
  float effectiveTuftProb = uLod == 0 ? mix(uTuftProb, min(1.0, uTuftProb + 0.25), uPixelCluster) : uTuftProb;
  float effectiveRadMax = uLod == 0 ? uTuftRadMax * (1.0 - uPixelCluster * 0.42) : uTuftRadMax;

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

  // Snap roots to pixel centers in Low mode for clean non-shimmering pixel placement
  if (uLod == 0) {
    pos = (floor(pos * uPixelGridRes) + 0.5) / uPixelGridRes;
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
    float fAng = fbm2(pos, uFlowFreq, 2, uTile, uSeed + 503u) * PI2 * 2.0;
    float fDiff = atan(sin(fAng - azimuth), cos(fAng - azimuth));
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

  float pxUnit = 1.0 / max(16.0, uPixelGridRes);
  float len3D = uLenBase * (1.0 + (hashToFloat(h9) - 0.5) * 1.2 * uLenVar) * uLenMul * localScale * terrainHeightScale;
  float projLen = max(0.0006, len3D * sin(inclRad));
  float tipHeightZ = len3D * cos(inclRad);
  float halfW = uWidthBase * (0.72 + hashToFloat(h10) * 0.58) * uWMul;

  if (uLod == 1) {
    // Medium Painterly Oil: expressive oil brushwork scaling smoothly up to bold 4.5x impasto strokes
    projLen *= 1.08 * (0.76 + 0.24 * uOilBrushScale);
    halfW *= 2.08 * uOilBrushScale;

    if (uOilBrushType == 1) {
      // Round Dab: plump, shorter impressionist dabs
      projLen *= 0.84;
      halfW *= 1.32;
    } else if (uOilBrushType == 2) {
      // Palette Knife: broad chiseled angular slabs
      projLen *= 1.06;
      halfW *= 1.44;
    } else if (uOilBrushType == 3) {
      // Fan Brush: longer sweeping splayed tufts
      projLen *= 1.18;
      halfW *= 1.26;
    } else if (uOilBrushType == 4) {
      // Gouache: crisp graphic strokes
      projLen *= 1.02;
      halfW *= 1.05;
    }
  } else {
    // Low Pixel Art: guarantee blades stay visibly chunky & crisp relative to pixel grid!
    float chunkScale = 1.0 + uPixelCluster * 0.85;
    projLen = max(pxUnit * (1.6 + uPixelCluster * 1.3), projLen * (1.05 + uPixelCluster * 0.35));
    halfW = max(pxUnit * (0.58 + uPixelCluster * 0.34), halfW * 1.55 * chunkScale);
  }

  float brushCurveMul = (uLod == 1 && uOilBrushType == 2) ? 0.35 : 1.0;
  float curveAmt = (hashToFloat(h11) - 0.5) * 2.0 * uCurvBase * (isSteep ? 0.45 : 0.95) * (1.0 - uHigh * 0.55) * brushCurveMul;
  if (uAnimActive > 0.5 && windMobility > 0.001) {
    curveAmt += (windAnim.x * uAnimGust * 0.28 + windAnim.w * uAnimFlutter * 0.20) * brushCurveMul * windMobility;
  }
  vec2 dir = vec2(cos(azimuth), sin(azimuth));
  vec2 perp = vec2(-dir.y, dir.x);
  float bend = projLen * curveAmt;

  vec2 p0 = root;
  vec2 p1 = root + dir * (projLen * 0.52) + perp * (bend * 0.42);
  vec2 p2 = root + dir * projLen + perp * bend;

  vec2 finalPos;
  vBladeRand = hashToFloat(h15);

  if (isShadow) {
    float shLen = tipHeightZ * uShadowScale * terrainShMul;
    if (uLod == 0) shLen = max(pxUnit * 1.1, shLen);
    vec2 s0 = p0 + uSunShadowDir * (shLen * 0.12);
    vec2 s1 = p1 + uSunShadowDir * (shLen * 0.55);
    vec2 s2 = p2 + uSunShadowDir * shLen;

    float sw = halfW * (uLod == 1 ? 1.14 : 1.02);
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

    // Painterly oil shadows carry a rich cool teal-forest shadow temperature
    vec3 shCol = uLod == 1
      ? vec3(7.0 / 255.0, 18.0 / 255.0, 15.0 / 255.0)
      : vec3(5.0 / 255.0, 12.0 / 255.0, 6.0 / 255.0);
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

    // Painterly oil: cool-shadow / warm-sunlit chroma split + hand-mixed pigment variation per stroke
    if (uLod == 1) {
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
    }

    float w0 = halfW;
    float w1 = halfW * (uLod == 0 ? 0.72 : (0.76 - uTipTaper * 0.14));
    float w2 = halfW * (uLod == 0 ? 0.22 : (1.0 - uTipTaper) * 0.45);

    if (uLod == 1) {
      if (uOilBrushType == 0) {
        // Flat Hog: broad loaded brush, moderate square painterly tip
        w0 = halfW * 1.10;
        w1 = halfW * (0.98 - uTipTaper * 0.10);
        w2 = halfW * mix(0.84, 0.42, uTipTaper);
      } else if (uOilBrushType == 1) {
        // Round Dab: full rounded oval belly
        w0 = halfW * 0.72;
        w1 = halfW * 1.25;
        w2 = halfW * 0.70;
      } else if (uOilBrushType == 2) {
        // Palette Knife: bold chiseled slab width
        w0 = halfW * 1.25;
        w1 = halfW * 1.15;
        w2 = halfW * mix(0.95, 0.58, uTipTaper);
      } else if (uOilBrushType == 3) {
        // Fan Brush: flares outward into splayed feathery bristles
        w0 = halfW * 0.58;
        w1 = halfW * 1.08;
        w2 = halfW * 1.48;
      } else {
        // Gouache: crisp clean graphic blade
        w0 = halfW * 1.04;
        w1 = halfW * (0.90 - uTipTaper * 0.12);
        w2 = halfW * mix(0.65, 0.24, uTipTaper);
      }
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
    else if (bvid == 7)  { finalPos = bl2; vAcross =  0.3; vAlong = 1.0; segCol = colTip; }
    else if (bvid == 8)  { finalPos = br2; vAcross = -0.3; vAlong = 1.0; segCol = colTip; }
    else if (bvid == 9)  { finalPos = bl1; vAcross =  1.0; vAlong = 0.5; segCol = colMid; }
    else if (bvid == 10) { finalPos = br2; vAcross = -0.3; vAlong = 1.0; segCol = colTip; }
    else                 { finalPos = br1; vAcross = -1.0; vAlong = 0.5; segCol = colMid; }

    vColor = vec4(clamp(segCol, 0.0, 1.0), 1.0);
    vIsShadow = 0.0;
  }

  vec2 subPos = (finalPos - uUvRect.xy) / uUvRect.zw;
  gl_Position = vec4(subPos * 2.0 - 1.0, 0.0, 1.0);
}
`;

const GRASS_STYLIZED_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform int uLod; // 0 = Low Pixel Art, 1 = Medium Painterly Oil
uniform int uOilBrushType;
uniform float uOilWetness;

in vec4 vColor;
in float vAcross;
in float vAlong;
in float vIsShadow;
in float vBladeRand;

out vec4 outColor;

void main() {
  if (uLod == 0) {
    // Low Pixel Art: razor-crisp hard pixel alpha with zero muddy AA feathering!
    if (vIsShadow > 0.5) {
      if (abs(vAcross) > 0.92) discard;
      float a = vColor.a;
      outColor = vec4(vColor.rgb * a, a);
    } else {
      if (abs(vAcross) > 0.96) discard;
      float centerPop = abs(vAcross) < 0.35 ? 1.05 : 0.97;
      vec3 col = clamp(vColor.rgb * centerPop, 0.0, 1.0);
      outColor = vec4(col, 1.0);
    }
    return;
  }

  // Medium Painterly Oil: 5 distinct studio brush profiles!
  float a = vColor.a;
  float fw = min(0.45, fwidth(vAcross));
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
    // 0: Flat Hog — bold loaded bristle tracks + dry-brush feathered tip
    float edgeW = 0.84 - max(0.0, vAlong - 0.74) * 0.32;
    float brushEdge = 1.0 - smoothstep(edgeW - fw - uOilWetness * 0.16, 1.02 + bristle * 0.08, abs(vAcross));
    float dryTip = 1.0 - smoothstep(0.84, 1.02, vAlong - bristle * 0.08);
    finalA = a * brushEdge * mix(0.78, 1.0, dryTip);
    paintBody = 1.0 + bristle * 0.085 + (1.0 - abs(vAcross)) * 0.055;
  } else if (uOilBrushType == 1) {
    // 1: Round Dab — plump creamy elliptical impressionist dab
    vec2 ell = vec2(vAcross * 0.96, (vAlong - 0.5) * 1.96);
    float d = length(ell);
    float softEdge = 0.72 - uOilWetness * 0.24;
    finalA = a * (1.0 - smoothstep(softEdge, 1.02 + bristle * 0.05, d));
    float dome = max(0.0, 1.0 - d * d);
    paintBody = 0.95 + dome * 0.13 + bristle * 0.035;
  } else if (uOilBrushType == 2) {
    // 2: Palette Knife — sculpted hard-edged angular slab with raised outer paint bead
    float chiselEnd = 1.0 - smoothstep(0.90, 1.01, vAlong + abs(vAcross) * 0.08);
    float knifeEdge = 1.0 - smoothstep(0.90 - fw, 1.0, abs(vAcross));
    finalA = a * knifeEdge * chiselEnd;
    float ridgeBead = smoothstep(0.62, 0.90, abs(vAcross)) * (vAcross > 0.0 ? 0.14 : -0.10);
    float scrape = sin(vAlong * 26.0 + vBladeRand * 19.0) * 0.03;
    paintBody = 1.0 + ridgeBead + scrape;
  } else if (uOilBrushType == 3) {
    // 3: Fan Brush — splayed multi-strand feathery bristle separation toward tip
    float fanFreq = 16.0 + vBladeRand * 6.0;
    float strands = sin(vAcross * fanFreq + vBladeRand * 11.0) * 0.5 + 0.5;
    float splayMask = smoothstep(0.22, 0.88, vAlong);
    float strandAlpha = mix(1.0, smoothstep(0.24, 0.74, strands), splayMask * 0.82);
    float outerEdge = 1.0 - smoothstep(0.84 - fw, 1.02, abs(vAcross));
    float tipFade = 1.0 - smoothstep(0.80, 1.02, vAlong - strands * 0.14);
    finalA = a * outerEdge * strandAlpha * tipFade;
    paintBody = 0.96 + strands * 0.11 + (1.0 - abs(vAcross)) * 0.04;
  } else {
    // 4: Gouache — crisp velvety opaque graphic brushwork
    float tooth = sin(vAcross * 18.0 + vAlong * 14.0 + vBladeRand * 9.0) * 0.04;
    float crispEdge = 1.0 - smoothstep(0.88 - fw, 0.98 + tooth, abs(vAcross));
    float tipCut = 1.0 - smoothstep(0.90, 1.01, vAlong);
    finalA = a * crispEdge * tipCut;
    paintBody = 1.01 + (1.0 - abs(vAcross)) * 0.03 + tooth * 0.4;
  }

  if (finalA < 0.03) discard;

  // Wet paint softens opacity gently so strokes blend luminously wet-on-wet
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

uniform sampler2D uTerrain;
uniform sampler2D uWeatherNoise;
uniform vec4 uUvRect;
uniform int uLod;
uniform float uPixelGridRes;
uniform uint uSeed;
uniform bool uTile;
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

  uint wrapCount = uTile ? 9u : 1u;
  uint rawInst = uint(gl_InstanceID);
  uint cid = rawInst / wrapCount;
  uint wrapIdx = uTile ? (rawInst % 9u) : 0u;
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

  if (uLod == 0) {
    float pxUnit = 1.0 / max(16.0, uPixelGridRes);
    pos = (floor(pos * uPixelGridRes) + 0.5) / uPixelGridRes;
    r = max(pxUnit * (uPlantKind == 1 ? 1.85 : 1.25), r * 1.32);
  } else if (uLod == 1) {
    r *= 1.25;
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
  if (uLod == 0) shLen = max((1.0 / max(16.0, uPixelGridRes)) * 0.9, shLen);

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
    vec3 shCol = uLod == 1
      ? vec3(7.0 / 255.0, 18.0 / 255.0, 15.0 / 255.0)
      : vec3(5.0 / 255.0, 11.0 / 255.0, 3.0 / 255.0);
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

uniform int uLod;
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

      // Heart-notch at outer leaflet edge (High & Max)
      if (uLod >= 2) {
        vec2 notchPos = center + dir * (leafR * 0.96);
        float notch = length(p - notchPos) - leafR * 0.27;
        d = max(d, -notch);
      }
      if (d < dMin) {
        // Subtle self-shadowing where another leaflet already covers nearby
        if (dMin < 0.14) overlapAO = 0.84;
        dMin = d;
        sunDot = dot(dir, sunXY);
        if (uLod >= 2) {
          float chevRing = abs(length(p - center * 0.62) - leafR * 0.50);
          detail = (1.0 - smoothstep(0.02, 0.12, chevRing)) * (uLod == 3 ? 1.0 : 0.55);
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
        float tooth = uLod >= 1 ? (0.075 * sin(t * 21.0) * smoothstep(0.14, 0.35, t) * (1.0 - smoothstep(0.82, 1.0, t))) : 0.0;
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
      float scallop = uLod >= 2 ? (0.032 * cos(ang * 6.0)) : 0.0;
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

  // Low Pixel Art: crisp hard-edged pixel silhouettes for clovers, weeds, flowers & their cast shadows
  if (uLod == 0) {
    vec4 s = evalPlantShape(vLocal, kind, species);
    if (vIsShadow > 0.5) {
      if (s.x > 0.06) discard;
      float a = vColor.a;
      outColor = vec4(vColor.rgb * a, a);
      return;
    }
    if (s.x > 0.02) discard;
    vec3 col = vColor.rgb;
    if (kind == 2 && s.y > 0.42) {
      col = vAccent;
    } else if (kind == 1 && s.y > 0.55) {
      col = mix(col, vAccent, 0.42);
    }
    col *= clamp(0.92 + s.z * 0.14, 0.82, 1.12);
    outColor = vec4(clamp(col, 0.0, 1.0), 1.0);
    return;
  }

  vec4 shape = evalPlantShape(vLocal, kind, species);
  float dMin = shape.x;
  float detail = shape.y;
  float sunDot = shape.z;
  float overlapAO = shape.w;

  if (vIsShadow > 0.5) {
    // Soft penumbra shadow matching grass shadow softness & color
    float penumbra = uLod == 1 ? 0.26 : 0.18;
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
  float dirLight = clamp(0.90 + sunDot * 0.18, 0.76, 1.16);
  float edgeCup = clamp(1.0 + dMin * 0.42, 0.76, 1.08);
  col *= dirLight * overlapAO * edgeCup;

  if (kind == 0) {
    // Clover botanical pale V-chevron marking
    col = mix(col, vAccent, detail * 0.44);
  } else if (kind == 1) {
    // Weed midribs / longitudinal veins / sorrel margin tint
    float veinStrength = species == 2 ? 0.52 : (uLod == 3 ? 0.48 : 0.34);
    col = mix(col, vAccent, detail * veinStrength);
  } else {
    // Small flower pollen center / glossy petal sheen
    col = mix(col, vAccent, detail);
    if (uLod >= 2) {
      float petalLift = clamp(0.92 + length(vLocal) * 0.14, 0.88, 1.14);
      col *= petalLift;
    }
  }

  // Painterly oil medium softness & warm-cool accent
  if (uLod == 1) {
    col *= 1.0 + (sunDot * 0.06);
  }

  float a = vColor.a * mask;
  outColor = vec4(clamp(col, 0.0, 1.0) * a, a);
}
`;

// =========================================================================
// PASS 5: MULTI-LOD COMPOSITOR + FULL PBR MAP SUITE (Color/Normal/Height/Roughness/AO)
// =========================================================================
// =========================================================================
// PASS 5: MODULAR COMPOSITOR SHADERS (Std Color / Pixel Art / Oil / PBR)
// Split into 4 compact specialized shaders so ANGLE/D3D11/Metal/SwiftShader
// never inline 20 copies of weather loops into a single monolithic uber-shader!
// =========================================================================

const GLSL_COMPOSITE_COMMON_UNIFORMS = /* glsl */ `
uniform sampler2D uGround;
uniform sampler2D uGrass;
uniform sampler2D uClover;
uniform sampler2D uTerrain;
uniform sampler2D uWeatherNoise;

uniform int uLod; // 0 = Low Pixel Art, 1 = Medium Painterly Oil, 2 = High, 3 = Max
uniform vec4 uUvRect;
uniform float uWorkRes;
uniform float uReliefAmt;
uniform bool uTile;
uniform uint uSeed;
uniform float uPixelGridRes;
uniform vec2 uSunDirXY;

// Weather & Surface uniforms (shared identically across all 4 LODs + all 5 PBR channels)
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
  ds.gndMicro = gndLum * 0.10;
  float terrWeight = clamp(0.25 + uReliefAmt * 0.75, 0.25, 1.0);
  ds.dryGroundH = mix(0.22, terr.r * 0.52 + 0.08, terrWeight);

  float grassLum = grass.a > 0.01 ? dot(grass.rgb / grass.a, vec3(0.299, 0.587, 0.114)) : 0.0;
  float plantLum = plant.a > 0.01 ? dot(plant.rgb / plant.a, vec3(0.299, 0.587, 0.114)) : 0.0;
  ds.canopyLum = max(grassLum * grass.a, plantLum * plant.a);
  ds.canopyAlpha = max(grass.a, plant.a);

  float cH = 0.0;
  if (grass.a > 0.01) {
    float isBlade = smoothstep(0.04, 0.14, grassLum);
    float bladeH = (0.14 + smoothstep(0.06, 0.62, grassLum) * 0.42) * isBlade;
    cH = mix(cH, bladeH, clamp(grass.a * isBlade, 0.0, 1.0));
  }

  if (plant.a > 0.01) {
    float isPlant = smoothstep(0.05, 0.16, plantLum);
    float plantH = max(cH, 0.30 + smoothstep(0.10, 0.78, plantLum) * 0.32);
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

    float waterPlaneH = clamp(0.10 + waterLevel * 0.52, 0.14, 0.62);
    float basinGroundH = 0.10 + basinH * 0.52;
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
  float grid = uLod == 0 ? max(16.0, uPixelGridRes) : (uLod == 1 ? 26.0 : 48.0);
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
  float gridA = uLod == 0 ? max(16.0, uPixelGridRes) : 148.0;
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

  // Layer 2: Ultra-fine pinpoint diamond dust facets (Medium/High/Max LODs)
  if (uLod != 0) {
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
    float ripAmp = uLod == 0 ? 0.0 : 0.0065;
    wf.rippleHeight = clamp(rip.w + (w1 + w2) * 0.25 * uPuddleRipples, -1.0, 1.0) * ripAmp * wf.puddleMask * liquidFrac;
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

// Shared Color Grading + Weather Shading (used by Std Color, Pixel Art, and Painterly Oil shaders)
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
      vec2 refractedUv = wrapWeatherUv(sUv + wf.rippleGrad * (0.0022 + wf.waterDepth * 0.0045));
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
// PASS 5A: HIGH / MAX COLOR COMPOSITOR (Startup default — tiny & <5ms compile!)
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
  vec2 uv = uTileGrid > 1 ? fract(vUv * g) : vUv;
  bool hasHue = abs(uHueShift) >= 0.01;
  mat3 hueMat = hasHue ? buildHueMat(uHueShift) : mat3(1.0);

  vec3 col = applyMacroShade(composeBasePixel(uv, hueMat, hasHue), uv);
  col = applyWeatherToColor(col, uv, false);
  col = applyTileSeamOverlay(col, vUv);
  outColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

// -------------------------------------------------------------------------
// PASS 5B: LOW LOD PIXEL ART COMPOSITOR (Lazily compiled on first Low LOD use)
// -------------------------------------------------------------------------
const COMPOSITE_COLOR_PIXEL_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 outColor;

${GLSL_COMPOSITE_COMMON_UNIFORMS}
uniform int uPixelPaletteStyle;
uniform float uPixelColors;
uniform float uPixelHueRamp;
uniform int uPixelDitherPattern;
uniform float uPixelDitherAmt;
uniform float uPixelOutline;
uniform float uPixelContrast;

${GLSL_NOISE_LIB}
${GLSL_COMPOSITE_WEATHER_LIB}
${GLSL_COMPOSITE_COLOR_BASE}
${GLSL_COMPOSITE_SEAM_HELPER}

float bayer4x4(ivec2 p) {
  int x = p.x & 3;
  int y = p.y & 3;
  int idx = y * 4 + x;
  if (idx == 0)  return  0.0 / 16.0;
  if (idx == 1)  return  8.0 / 16.0;
  if (idx == 2)  return  2.0 / 16.0;
  if (idx == 3)  return 10.0 / 16.0;
  if (idx == 4)  return 12.0 / 16.0;
  if (idx == 5)  return  4.0 / 16.0;
  if (idx == 6)  return 14.0 / 16.0;
  if (idx == 7)  return  6.0 / 16.0;
  if (idx == 8)  return  3.0 / 16.0;
  if (idx == 9)  return 11.0 / 16.0;
  if (idx == 10) return  1.0 / 16.0;
  if (idx == 11) return  9.0 / 16.0;
  if (idx == 12) return 15.0 / 16.0;
  if (idx == 13) return  7.0 / 16.0;
  if (idx == 14) return 13.0 / 16.0;
  return 5.0 / 16.0;
}

float evalDither(ivec2 px, int pattern) {
  if (pattern == 1) return bayer4x4(px) - 0.5;
  if (pattern == 2) {
    int i = ((px.y & 1) << 1) | (px.x & 1);
    float b = (i == 0) ? 0.0 : (i == 1 ? 0.5 : (i == 2 ? 0.75 : 0.25));
    return b - 0.375;
  }
  if (pattern == 3) {
    return (((px.x + px.y) & 1) == 0) ? 0.35 : -0.35;
  }
  return 0.0;
}

vec3 applyPixelPaletteStyle(vec3 c, float lum, int style) {
  if (style == 0) return c;
  if (style == 1) {
    vec3 rpgDark  = vec3(0.07, 0.16, 0.14);
    vec3 rpgMid   = vec3(0.18, 0.44, 0.18);
    vec3 rpgLight = vec3(0.56, 0.78, 0.24);
    vec3 ramp = lum < 0.5
      ? mix(rpgDark, rpgMid, lum * 2.0)
      : mix(rpgMid, rpgLight, (lum - 0.5) * 2.0);
    float greenness = clamp((c.g - max(c.r, c.b)) * 4.5 + 0.55, 0.25, 1.0);
    return mix(c, ramp, greenness * 0.62);
  }
  if (style == 2) {
    vec3 gb0 = vec3(0.06, 0.22, 0.06);
    vec3 gb1 = vec3(0.19, 0.38, 0.19);
    vec3 gb2 = vec3(0.55, 0.67, 0.06);
    vec3 gb3 = vec3(0.61, 0.74, 0.06);
    vec3 outGb = lum < 0.33
      ? mix(gb0, gb1, lum / 0.33)
      : (lum < 0.68 ? mix(gb1, gb2, (lum - 0.33) / 0.35) : mix(gb2, gb3, (lum - 0.68) / 0.32));
    return clamp(rotateHueRGB(outGb, uHueShift * 0.65), 0.0, 1.0);
  }
  if (style == 3) {
    vec3 p0 = vec3(0.11, 0.17, 0.32);
    vec3 p1 = vec3(0.00, 0.53, 0.32);
    vec3 p2 = vec3(0.00, 0.89, 0.21);
    vec3 p3 = vec3(1.00, 0.93, 0.15);
    vec3 ramp = lum < 0.34
      ? mix(p0, p1, lum / 0.34)
      : (lum < 0.75 ? mix(p1, p2, (lum - 0.34) / 0.41) : mix(p2, p3, (lum - 0.75) / 0.25));
    float greenness = clamp((c.g - c.r * 0.8) * 3.2 + 0.45, 0.2, 1.0);
    return mix(c, ramp, greenness * 0.72);
  }
  vec3 a0 = vec3(0.16, 0.12, 0.08);
  vec3 a1 = vec3(0.42, 0.38, 0.12);
  vec3 a2 = vec3(0.76, 0.58, 0.18);
  vec3 a3 = vec3(0.92, 0.82, 0.36);
  vec3 ramp = lum < 0.35
    ? mix(a0, a1, lum / 0.35)
    : (lum < 0.72 ? mix(a1, a2, (lum - 0.35) / 0.37) : mix(a2, a3, (lum - 0.72) / 0.28));
  return mix(c, ramp, 0.68);
}

void main() {
  float g = float(max(1, uTileGrid));
  vec2 uv = uTileGrid > 1 ? fract(vUv * g) : vUv;
  bool hasHue = abs(uHueShift) >= 0.01;
  mat3 hueMat = hasHue ? buildHueMat(uHueShift) : mat3(1.0);

  float grid = max(16.0, uPixelGridRes);
  vec2 cellF = floor(uv * grid);
  ivec2 cellI = ivec2(cellF);
  vec2 snapUv = (cellF + 0.5) / grid;
  float stepUv = 1.0 / grid;

  vec3 col = composeBasePixel(snapUv, hueMat, hasHue);

  if (uPixelOutline > 0.01) {
    float cLum = dot(col, vec3(0.299, 0.587, 0.114));
    vec2 uvU = uTile ? fract(snapUv + vec2(0.0, stepUv)) : clamp(snapUv + vec2(0.0, stepUv), 0.0, 1.0);
    vec2 uvD = uTile ? fract(snapUv - vec2(0.0, stepUv)) : clamp(snapUv - vec2(0.0, stepUv), 0.0, 1.0);
    vec2 uvL = uTile ? fract(snapUv - vec2(stepUv, 0.0)) : clamp(snapUv - vec2(stepUv, 0.0), 0.0, 1.0);
    vec2 uvR = uTile ? fract(snapUv + vec2(stepUv, 0.0)) : clamp(snapUv + vec2(stepUv, 0.0), 0.0, 1.0);

    float maxNeighborLum = max(
      max(dot(composeBasePixel(uvU, hueMat, hasHue), vec3(0.299, 0.587, 0.114)), dot(composeBasePixel(uvD, hueMat, hasHue), vec3(0.299, 0.587, 0.114))),
      max(dot(composeBasePixel(uvL, hueMat, hasHue), vec3(0.299, 0.587, 0.114)), dot(composeBasePixel(uvR, hueMat, hasHue), vec3(0.299, 0.587, 0.114)))
    );
    float edgeJump = maxNeighborLum - cLum;
    if (edgeJump > 0.075) {
      float outlineAmt = clamp((edgeJump - 0.075) * 4.2, 0.0, 1.0) * uPixelOutline;
      col *= 1.0 - outlineAmt * 0.52;
    }
  }

  col = applyMacroShade(col, snapUv);
  col = applyWeatherToColor(col, snapUv, true);

  if (uPixelContrast > 0.01) {
    float ctr = 1.0 + uPixelContrast * 0.72;
    col = clamp((col - 0.34) * ctr + 0.34, 0.0, 1.0);
  }

  float steps = max(2.0, uPixelColors - 1.0);
  float dither = 0.0;
  if (uPixelDitherPattern > 0 && uPixelDitherAmt > 0.01) {
    dither = evalDither(cellI, uPixelDitherPattern) * (uPixelDitherAmt * 0.85 / steps);
  }

  float lum = clamp(dot(col, vec3(0.299, 0.587, 0.114)) + dither, 0.0, 1.0);
  float qLum = floor(lum * steps + 0.5) / steps;

  vec3 shifted = col;
  if (uPixelHueRamp > 0.01) {
    float shiftDeg = (0.45 - qLum) * 38.0 * uPixelHueRamp;
    shifted = rotateHueRGB(shifted, shiftDeg);
    float sLum = dot(shifted, vec3(0.299, 0.587, 0.114));
    shifted = mix(vec3(sLum), shifted, 1.0 + uPixelHueRamp * 0.22);
  }

  float baseLum = max(0.015, dot(shifted, vec3(0.299, 0.587, 0.114)));
  vec3 quantized = shifted * (qLum / baseLum);
  quantized = floor(clamp(quantized, 0.0, 1.0) * (steps + 1.0) + 0.5) / (steps + 1.0);

  vec3 styled = applyPixelPaletteStyle(quantized, qLum, uPixelPaletteStyle);
  float finalSteps = max(3.0, uPixelColors);
  styled = floor(clamp(styled, 0.0, 1.0) * finalSteps + 0.5) / finalSteps;

  styled = applyTileSeamOverlay(clamp(styled, 0.0, 1.0), vUv);
  outColor = vec4(clamp(styled, 0.0, 1.0), 1.0);
}
`;

// -------------------------------------------------------------------------
// PASS 5C: MEDIUM LOD PAINTERLY OIL COMPOSITOR (Lazily compiled on first Medium LOD use)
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
  p = uTile ? fract(p) : clamp(p, 0.0, 1.0);
  return composeBasePixel(p, hueMat, hasHue);
}

void main() {
  float g = float(max(1, uTileGrid));
  vec2 uv = uTileGrid > 1 ? fract(vUv * g) : vUv;
  bool hasHue = abs(uHueShift) >= 0.01;
  mat3 hueMat = hasHue ? buildHueMat(uHueShift) : mat3(1.0);

  vec3 raw = composeBasePixel(uv, hueMat, hasHue);
  float texel = 1.0 / max(256.0, uWorkRes);
  float sizeScale = clamp(0.72 + uOilBrushScale * 0.42, 0.75, 2.45);
  float baseUnit = texel * max(1.0, uWorkRes / 380.0) * sizeScale;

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
  vec2 sUv = uv;
  if (uLod == 0) {
    float grid = max(16.0, uPixelGridRes);
    sUv = (floor(uv * grid) + 0.5) / grid;
  }
  vec2 wrappedWorld = wrapWeatherUv(uUvRect.xy + sUv * uUvRect.zw);
  DrySurface ds = evalDrySurface(sUv, wrappedWorld);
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

  float microStrength = uLod == 0 ? 1.55 : (uLod == 1 ? (1.45 + uOilImpasto * 1.1) : 2.35);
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

  if (uLod == 1 && uOilWetness > 0.02) {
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
  vec2 uv = uTileGrid > 1 ? fract(vUv * g) : vUv;
  vec2 sUv = uLod == 0
    ? (floor(uv * max(16.0, uPixelGridRes)) + 0.5) / max(16.0, uPixelGridRes)
    : uv;
  vec2 wrappedWorld = wrapWeatherUv(uUvRect.xy + sUv * uUvRect.zw);
  DrySurface ds = evalDrySurface(sUv, wrappedWorld);
  WeatherField wf = evalWeatherFull(wrappedWorld, ds);

  // Sample 4 cardinal neighbor heights in a compact loop ONLY when Normal or AO channel is active
  vec4 cardH = vec4(0.0);
  if (uMapChannel == 1 || uMapChannel == 4) {
    float stepUv = uMapChannel == 1
      ? (uLod == 0 ? (1.0 / max(16.0, uPixelGridRes)) : (1.0 / max(256.0, uWorkRes)) * (uLod == 1 ? 1.85 : 1.15))
      : (uLod == 0 ? (1.0 / max(16.0, uPixelGridRes)) : (2.2 / max(256.0, uWorkRes)));
    vec2 centerUv = uMapChannel == 1 ? uv : sUv;
    vec2 offsets[4];
    offsets[0] = vec2(-stepUv, 0.0);
    offsets[1] = vec2( stepUv, 0.0);
    offsets[2] = vec2( 0.0,  stepUv);
    offsets[3] = vec2( 0.0, -stepUv);
    float hs[4];
    for (int i = 0; i < 4; i++) {
      hs[i] = evalSurfaceHeightBase(wrapWeatherUv(centerUv + offsets[i]));
    }
    cardH = vec4(hs[0], hs[1], hs[2], hs[3]);
  }

  vec3 col;
  if (uMapChannel == 1) {
    col = evalNormalMap(uv, wf, cardH);
  } else if (uMapChannel == 2) {
    col = vec3(evalHeightFromWeather(ds, wf, uLod != 0));
  } else if (uMapChannel == 3) {
    col = evalRoughnessMap(sUv, wrappedWorld, wf);
  } else {
    col = evalAoMap(sUv, wrappedWorld, ds, wf, cardH);
  }

  col = applyTileSeamOverlay(clamp(col, 0.0, 1.0), vUv);
  outColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

// =========================================================================
// PASS 6: <0.1ms GPU BAKED ANIMATION PLAYBACK BLIT (1×1..4×4 + Seams)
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
  filterMode: number
): RenderTarget {
  const tex = gl.createTexture();
  const fbo = gl.createFramebuffer();
  if (!tex || !fbo) throw new Error('Failed to allocate GPU framebuffer');

  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filterMode);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filterMode);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);

  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.bindTexture(gl.TEXTURE_2D, null);

  return { fbo, tex, size };
}

function deleteRenderTarget(gl: WebGL2RenderingContext, rt: RenderTarget | null): void {
  if (!rt) return;
  gl.deleteFramebuffer(rt.fbo);
  gl.deleteTexture(rt.tex);
}

// =========================================================================
// MAIN WEBGL2 MULTI-LOD GRASS ENGINE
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

export class WebGLGrassEngine {
  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext;
  private maxTextureSize: number;
  private emptyVao: WebGLVertexArrayObject | null;

  private terrainProg: WebGLProgram;
  private weatherNoiseProg: WebGLProgram | null = null;
  private groundProg: WebGLProgram;
  private grassProgHigh: WebGLProgram | null = null;
  private grassProgMax: WebGLProgram | null = null;
  private grassProgStylized: WebGLProgram | null = null;
  private cloverProg: WebGLProgram;
  private compositeColorStdProg: WebGLProgram;
  private compositeColorPixelProg: WebGLProgram | null = null;
  private compositeColorOilProg: WebGLProgram | null = null;
  private compositePbrProg: WebGLProgram | null = null;
  private playbackProg: WebGLProgram | null = null;

  private terrainRT: RenderTarget | null = null;
  private weatherNoiseRT: RenderTarget | null = null;
  private groundRT: RenderTarget | null = null;
  private grassRT: RenderTarget | null = null;
  private cloverRT: RenderTarget | null = null;

  // Off-screen GPU frame cache for zero-stutter baked animation playback
  private bakeFbo: WebGLFramebuffer | null = null;
  private bakedFrames: WebGLTexture[] = [];
  private bakedResolution = 0;

  private uniformCache = new Map<WebGLProgram, Map<string, WebGLUniformLocation | null>>();

  // Cached state to know exactly which GPU layers are already valid
  private currentWorkRes = 0;
  private currentSeed = 0;
  private currentTile = false;
  private currentLod: DetailLevel = 'high';
  private currentFilterNearest = false;
  private hasTerrain = false;
  private hasWeatherNoise = false;
  private weatherNoiseSeed = -1;
  private weatherNoiseTile = false;
  private hasGround = false;
  private hasGrass = false;
  private hasClover = false;

  private activeCancel: (() => void) | null = null;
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
    // Cap live preview FBOs safely at 4096px; 8K exports use seamless quadrant stitching!
    this.maxTextureSize = Math.min(4096, gl.getParameter(gl.MAX_TEXTURE_SIZE) as number);
    this.emptyVao = gl.createVertexArray();

    // Compile only the lightweight core startup shaders eagerly; LOD-specific,
    // PBR, and playback programs compile lazily on first use to prevent GPU watchdog timeouts!
    this.terrainProg = createProgram(gl, FULLSCREEN_VS, TERRAIN_FS);
    this.groundProg = createProgram(gl, FULLSCREEN_VS, GROUND_FS);
    this.cloverProg = createProgram(gl, CLOVER_VS, CLOVER_FS);
    this.compositeColorStdProg = createProgram(gl, FULLSCREEN_VS, COMPOSITE_COLOR_STD_FS);

    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.DITHER);
  }

  public getMaxResolution(): number {
    return this.maxTextureSize;
  }

  public getCurrentWorkResolution(): number {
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

  public computeEffectivePixelGrid(resolution: TextureResolution, p: GrassParams): number {
    const scale = Math.max(1, Math.round(p.pixelSize));
    return Math.max(16, Math.round(resolution / scale));
  }

  private ensureTargets(workRes: number, tile: boolean, nearest: boolean): boolean {
    const gl = this.gl;
    const clampedRes = Math.max(16, Math.min(workRes, this.maxTextureSize));
    const wrapMode = tile ? gl.REPEAT : gl.CLAMP_TO_EDGE;
    const filterMode = nearest ? gl.NEAREST : gl.LINEAR;
    let reallocated = false;

    if (!this.terrainRT) {
      this.terrainRT = createRenderTarget(gl, 512, wrapMode, gl.LINEAR);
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

    if (
      this.currentWorkRes !== clampedRes ||
      !this.groundRT ||
      !this.grassRT ||
      !this.cloverRT
    ) {
      deleteRenderTarget(gl, this.groundRT);
      deleteRenderTarget(gl, this.grassRT);
      deleteRenderTarget(gl, this.cloverRT);

      this.groundRT = createRenderTarget(gl, clampedRes, wrapMode, filterMode);
      this.grassRT = createRenderTarget(gl, clampedRes, wrapMode, filterMode);
      this.cloverRT = createRenderTarget(gl, clampedRes, wrapMode, filterMode);

      this.currentWorkRes = clampedRes;
      this.currentFilterNearest = nearest;
      this.hasGround = false;
      this.hasGrass = false;
      this.hasClover = false;
      reallocated = true;
    } else {
      for (const rt of [this.groundRT, this.grassRT, this.cloverRT]) {
        gl.bindTexture(gl.TEXTURE_2D, rt.tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);
        if (this.currentFilterNearest !== nearest) {
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filterMode);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filterMode);
        }
      }
      this.currentFilterNearest = nearest;
    }

    gl.bindTexture(gl.TEXTURE_2D, null);
    return reallocated;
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
    return Math.min(1, Math.max(lg, sm) + Math.min(lg, sm) * 0.35);
  }

  private computeSlices(
    p: GrassParams,
    detailLevel: DetailLevel,
    pixelGridRes: number
  ): { slices: SliceSpec[]; totalBlades: number } {
    let numSlices = Math.round(p.depthSlices);
    let densityMul = 1.0;

    if (detailLevel === 'low') {
      // Scale blade count smartly to pixel grid so 32px-256px stays clean & legible (never noisy mud)
      numSlices = Math.max(3, Math.min(6, Math.round(numSlices * 0.5)));
      const gridFactor = Math.min(1.0, Math.pow(pixelGridRes / 256, 1.15));
      const simplifyMul = 1.0 - (p.pixelClusterSimplify / 100) * 0.58;
      densityMul = Math.max(0.018, 0.36 * gridFactor * simplifyMul);
    } else if (detailLevel === 'medium') {
      // Painterly oil: fewer, bolder brushstrokes scaling cleanly with thick brush sizes up to 4.5x
      numSlices = Math.max(4, Math.min(8, Math.round(numSlices * 0.65)));
      const brushComp = 1.0 / Math.pow(Math.max(0.75, p.oilBrushScale), 1.08);
      densityMul = 0.46 * brushComp;
    } else if (detailLevel === 'max') {
      // Max botanical: denser depth stratification & fuller lush foliage
      numSlices = Math.min(22, Math.max(8, Math.round(numSlices * 1.45)));
      densityMul = 1.16;
    }

    const baseBladeTarget = Math.max(
      detailLevel === 'low' ? 140 : 1200,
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
      (detailLevel === 'low' ? 0.46 : detailLevel === 'medium' ? 0.36 : 0.42);

    let totalBlades = 0;
    for (let s = 0; s < numSlices; s++) {
      const z = (s + 0.5) / numSlices;
      const w = 1.15 - z * 0.45;
      const count = Math.max(
        detailLevel === 'low' ? 24 : 80,
        Math.round(baseBladeTarget * (w / totalWeight))
      );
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
    tile: boolean,
    detailLevel: DetailLevel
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
    gl.uniform1f(
      this.getLoc(this.terrainProg, 'uMicro'),
      detailLevel === 'low' ? 0 : p.terrainMicroBump / 100
    );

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
  // PASS 2: Ground / Soil / Pebbles / Thatch / Hill-Shading
  // -----------------------------------------------------------------------
  private renderGroundPass(
    p: GrassParams,
    seed: number,
    tile: boolean,
    detailLevel: DetailLevel,
    pixelGridRes: number,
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

    gl.uniform4f(this.getLoc(this.groundProg, 'uUvRect'), uvRect[0], uvRect[1], uvRect[2], uvRect[3]);
    gl.uniform1i(this.getLoc(this.groundProg, 'uLod'), lodToInt(detailLevel));
    gl.uniform1f(this.getLoc(this.groundProg, 'uPixelGridRes'), pixelGridRes);
    gl.uniform1ui(this.getLoc(this.groundProg, 'uSeed'), seed >>> 0);
    gl.uniform1i(this.getLoc(this.groundProg, 'uTile'), tile ? 1 : 0);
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
    detailLevel: DetailLevel,
    pixelGridRes: number,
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
    let lodMul = 1.0;
    if (detailLevel === 'low') {
      lodMul = Math.max(0.06, Math.min(0.62, pixelGridRes / 320));
    } else if (detailLevel === 'medium') {
      lodMul = 0.68;
    } else if (detailLevel === 'max') {
      lodMul = 1.15;
    }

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
        (detailLevel === 'low' ? 0.62 : detailLevel === 'medium' ? 0.58 : 0.68)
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
    gl.uniform1i(this.getLoc(this.cloverProg, 'uLod'), lodToInt(detailLevel));
    gl.uniform1f(this.getLoc(this.cloverProg, 'uPixelGridRes'), pixelGridRes);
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

    gl.bindVertexArray(this.emptyVao);
    const wrapMultiplier = tile ? 9 : 1;
    const locKind = this.getLoc(this.cloverProg, 'uPlantKind');

    // Layer 0: Clover Flecks (creeping low layer, shadowed)
    if (p.cloverFlecks > 0) {
      const cloverCount = Math.max(
        4,
        Math.round(baseBladeTarget * 0.24 * (p.cloverFlecks / 100) * 0.014 * lodMul)
      );
      gl.uniform1i(locKind, 0);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 12, cloverCount * wrapMultiplier);
    }

    // Layer 1: Meadow Weeds (mid rosette/broadleaf/fern/ivy layer, shadows onto grass & clover)
    if (p.weeds > 0) {
      const weedCount = Math.max(
        3,
        Math.round(baseBladeTarget * 0.24 * (p.weeds / 100) * 0.0052 * lodMul)
      );
      gl.uniform1i(locKind, 1);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 12, weedCount * wrapMultiplier);
    }

    // Layer 2: Small Flowers (upper blossom layer, casts crisp shadows onto grass, clover & weeds)
    if (p.wildflowers > 0) {
      const flowerCount = Math.max(
        3,
        Math.round(baseBladeTarget * 0.24 * (p.wildflowers / 100) * 0.0095 * lodMul)
      );
      gl.uniform1i(locKind, 2);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 12, flowerCount * wrapMultiplier);
    }

    this.hasClover = true;
  }

  private getGrassProgramForLod(detailLevel: DetailLevel): { prog: WebGLProgram; vertsPerInstance: number } {
    if (detailLevel === 'max') {
      if (!this.grassProgMax) {
        this.grassProgMax = createProgram(this.gl, GRASS_MAX_VS, GRASS_MAX_FS);
      }
      return { prog: this.grassProgMax, vertsPerInstance: 69 };
    }
    if (detailLevel === 'high') {
      if (!this.grassProgHigh) {
        this.grassProgHigh = createProgram(this.gl, GRASS_HIGH_VS, GRASS_HIGH_FS);
      }
      return { prog: this.grassProgHigh, vertsPerInstance: 33 };
    }
    if (!this.grassProgStylized) {
      this.grassProgStylized = createProgram(this.gl, GRASS_STYLIZED_VS, GRASS_STYLIZED_FS);
    }
    return { prog: this.grassProgStylized, vertsPerInstance: 21 };
  }

  private getCompositeProgram(channel: PbrMapChannel | undefined, detailLevel: DetailLevel): WebGLProgram {
    if (mapChannelToInt(channel) !== 0) {
      if (!this.compositePbrProg) {
        this.compositePbrProg = createProgram(this.gl, FULLSCREEN_VS, COMPOSITE_PBR_FS);
      }
      return this.compositePbrProg;
    }
    if (detailLevel === 'low') {
      if (!this.compositeColorPixelProg) {
        this.compositeColorPixelProg = createProgram(this.gl, FULLSCREEN_VS, COMPOSITE_COLOR_PIXEL_FS);
      }
      return this.compositeColorPixelProg;
    }
    if (detailLevel === 'medium') {
      if (!this.compositeColorOilProg) {
        this.compositeColorOilProg = createProgram(this.gl, FULLSCREEN_VS, COMPOSITE_COLOR_OIL_FS);
      }
      return this.compositeColorOilProg;
    }
    return this.compositeColorStdProg;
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
    detailLevel: DetailLevel,
    pixelGridRes: number,
    uvRect: [number, number, number, number],
    anim?: AnimationRenderState
  ): void {
    const gl = this.gl;
    if (!this.grassRT || !this.terrainRT) return;

    const { sunLx, sunLy, sunLz, sunShX, sunShY, shadowScale } = this.computeSunVectors(p);
    const tuftCells = Math.max(8, Math.round(64 / p.grassScale));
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

    let maxLenUV = lenBaseUV * (1 + 0.65 * lenVar) * 1.15 * 1.15 * 1.18;
    if (detailLevel === 'low') {
      maxLenUV = Math.max(maxLenUV * 1.4, (4.0 / Math.max(16, pixelGridRes)));
    } else if (detailLevel === 'medium') {
      maxLenUV *= 1.35 * Math.max(1, 0.76 + 0.24 * p.oilBrushScale);
    }
    const maxCurveMul = 1.0 + (p.bladeCurvature / 100) * 0.9 + (p.bladeSBend / 100) * 0.6;
    const maxShadowMul = p.shadowOpacity > 0 ? shadowScale * 1.55 : 0;
    const extraOilWidth = detailLevel === 'medium' ? widthBaseUV * 10 * Math.max(1, p.oilBrushScale) : 0;
    const wrapMargin = Math.min(1.0, maxLenUV * (maxCurveMul + maxShadowMul) + widthBaseUV * 6 + extraOilWidth);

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

    gl.uniform4f(this.getLoc(prog, 'uUvRect'), uvRect[0], uvRect[1], uvRect[2], uvRect[3]);
    gl.uniform1ui(this.getLoc(prog, 'uSeed'), seed >>> 0);
    gl.uniform1i(this.getLoc(prog, 'uTile'), tile ? 1 : 0);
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

    if (detailLevel === 'max') {
      gl.uniform1f(this.getLoc(prog, 'uMaxSubsurface'), p.maxSubsurface / 100);
      gl.uniform1f(this.getLoc(prog, 'uMaxLeafVeins'), p.maxLeafVeins / 100);
    } else if (detailLevel === 'low' || detailLevel === 'medium') {
      gl.uniform1i(this.getLoc(prog, 'uLod'), lodToInt(detailLevel));
      gl.uniform1f(this.getLoc(prog, 'uPixelGridRes'), pixelGridRes);
      gl.uniform1f(this.getLoc(prog, 'uPixelCluster'), p.pixelClusterSimplify / 100);
      gl.uniform1f(this.getLoc(prog, 'uOilBrushScale'), p.oilBrushScale);
      gl.uniform1i(this.getLoc(prog, 'uOilBrushType'), Math.round(p.oilBrushType));
      gl.uniform1f(this.getLoc(prog, 'uOilColorJitter'), p.oilColorJitter / 100);
      gl.uniform1f(this.getLoc(prog, 'uOilWetness'), p.oilWetness / 100);
    }

    gl.bindVertexArray(this.emptyVao);
  }

  // -----------------------------------------------------------------------
  // PASS 5: <0.5ms Compositor + Grading + Pixel Art + Oil Paint + Grid
  // -----------------------------------------------------------------------
  public compositeToCanvas(
    detailLevel: DetailLevel,
    p: GrassParams,
    resolution: TextureResolution,
    seed: number,
    tile: boolean,
    view: RenderViewOptions,
    outputSize?: number,
    uvRect: [number, number, number, number] = [0, 0, 1, 1]
  ): void {
    if (this.disposed || this.gl.isContextLost() || !this.groundRT || !this.grassRT || !this.cloverRT) return;
    const gl = this.gl;

    let targetSize: number;
    if (outputSize !== undefined) {
      targetSize = Math.max(16, Math.min(outputSize, this.maxTextureSize));
    } else if (detailLevel === 'low') {
      // In Low mode, keep exact native resolution at 1×1, and scale up cleanly during 2×2..4×4 preview so tiles stay razor-sharp!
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

    this.compositeToFramebuffer(
      null,
      targetSize,
      detailLevel,
      p,
      resolution,
      seed,
      tile,
      view,
      uvRect
    );
  }

  private drawCompositeChannel(
    channel: PbrMapChannel | undefined,
    targetSize: number,
    detailLevel: DetailLevel,
    p: GrassParams,
    pixelGridRes: number,
    seed: number,
    tile: boolean,
    view: RenderViewOptions,
    uvRect: [number, number, number, number],
    sunLx: number,
    sunLy: number
  ): void {
    if (!this.groundRT || !this.grassRT || !this.cloverRT) return;
    const gl = this.gl;
    const channelId = mapChannelToInt(channel);
    const prog = this.getCompositeProgram(channel, detailLevel);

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
    gl.uniform1i(this.getLoc(prog, 'uLod'), lodToInt(detailLevel));
    gl.uniform4f(this.getLoc(prog, 'uUvRect'), uvRect[0], uvRect[1], uvRect[2], uvRect[3]);
    gl.uniform1f(this.getLoc(prog, 'uWorkRes'), this.currentWorkRes);
    gl.uniform1f(this.getLoc(prog, 'uReliefAmt'), this.getCombinedRelief(p));
    gl.uniform1i(this.getLoc(prog, 'uTile'), tile ? 1 : 0);
    gl.uniform1ui(this.getLoc(prog, 'uSeed'), seed >>> 0);
    gl.uniform1f(this.getLoc(prog, 'uPixelGridRes'), pixelGridRes);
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

      if (detailLevel === 'low') {
        gl.uniform1i(this.getLoc(prog, 'uPixelPaletteStyle'), Math.round(p.pixelPaletteStyle));
        gl.uniform1f(this.getLoc(prog, 'uPixelColors'), p.pixelPaletteColors);
        gl.uniform1f(this.getLoc(prog, 'uPixelHueRamp'), p.pixelHueRamp / 100);
        gl.uniform1i(this.getLoc(prog, 'uPixelDitherPattern'), Math.round(p.pixelDitherPattern));
        gl.uniform1f(this.getLoc(prog, 'uPixelDitherAmt'), p.pixelDitherAmount / 100);
        gl.uniform1f(this.getLoc(prog, 'uPixelOutline'), p.pixelOutline / 100);
        gl.uniform1f(this.getLoc(prog, 'uPixelContrast'), p.pixelContrast / 100);
      } else if (detailLevel === 'medium') {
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

  private compositeToFramebuffer(
    targetFbo: WebGLFramebuffer | null,
    targetSize: number,
    detailLevel: DetailLevel,
    p: GrassParams,
    resolution: TextureResolution,
    seed: number,
    tile: boolean,
    view: RenderViewOptions,
    uvRect: [number, number, number, number] = [0, 0, 1, 1]
  ): void {
    if (this.disposed || this.gl.isContextLost() || !this.groundRT || !this.grassRT || !this.cloverRT) return;
    const gl = this.gl;

    this.ensureWeatherNoise(seed, tile);

    const { sunLx, sunLy } = this.computeSunVectors(p);
    const pixelGridRes = this.computeEffectivePixelGrid(resolution, p);

    gl.bindFramebuffer(gl.FRAMEBUFFER, targetFbo);
    gl.viewport(0, 0, targetSize, targetSize);
    gl.disable(gl.BLEND);

    if (view.splitChannel) {
      const splitPx = Math.max(0, Math.min(targetSize, Math.round((view.splitPos ?? 0.5) * targetSize)));
      gl.enable(gl.SCISSOR_TEST);
      if (splitPx > 0) {
        gl.scissor(0, 0, splitPx, targetSize);
        this.drawCompositeChannel(
          view.mapChannel,
          targetSize,
          detailLevel,
          p,
          pixelGridRes,
          seed,
          tile,
          view,
          uvRect,
          sunLx,
          sunLy
        );
      }
      if (splitPx < targetSize) {
        gl.scissor(splitPx, 0, targetSize - splitPx, targetSize);
        this.drawCompositeChannel(
          view.splitChannel,
          targetSize,
          detailLevel,
          p,
          pixelGridRes,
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
        view.mapChannel,
        targetSize,
        detailLevel,
        p,
        pixelGridRes,
        seed,
        tile,
        view,
        uvRect,
        sunLx,
        sunLy
      );
    }
  }

  // -----------------------------------------------------------------------
  // INCREMENTAL MULTI-LAYER ORCHESTRATOR
  // -----------------------------------------------------------------------
  public renderDirty(options: IncrementalRenderOptions): RenderHandle {
    if (this.disposed || this.gl.isContextLost()) return { cancel: () => {} };

    this.activeCancel?.();
    this.activeCancel = null;

    const {
      scope,
      detailLevel,
      params: p,
      resolution,
      workResolution,
      seed,
      tile,
      view,
      suppressCanvasComposite = false,
      onProgress,
      onComplete,
      onCancel,
    } = options;

    const tStart = performance.now();
    const isLow = detailLevel === 'low';
    const pixelGridRes = this.computeEffectivePixelGrid(resolution, p);

    // Low mode renders FBOs at exact effective pixel grid; 8K previews smoothly up to maxTextureSize (4K)
    const desiredWorkRes = isLow
      ? Math.min(pixelGridRes, this.maxTextureSize)
      : Math.min(workResolution ?? resolution, this.maxTextureSize);

    const reallocated = this.ensureTargets(desiredWorkRes, tile, isLow);
    const lodChanged = detailLevel !== this.currentLod;
    const globalChanged =
      reallocated || seed !== this.currentSeed || tile !== this.currentTile || lodChanged;

    this.currentSeed = seed;
    this.currentTile = tile;
    this.currentLod = detailLevel;

    const needTerrain =
      !this.hasTerrain || globalChanged || scope === 'all' || scope === 'terrain';
    const needGround =
      !this.hasGround ||
      needTerrain ||
      scope === 'ground' ||
      scope === 'all-lit';
    const needGrass =
      !this.hasGrass ||
      needTerrain ||
      scope === 'grass' ||
      scope === 'all-lit';
    const needClover =
      !this.hasClover ||
      needTerrain ||
      scope === 'clover' ||
      scope === 'all-lit' ||
      scope === 'grass';

    this.ensureWeatherNoise(seed, tile);

    if (needTerrain) {
      this.renderTerrainPass(p, seed, tile, detailLevel);
    }
    if (needGround) {
      this.renderGroundPass(p, seed, tile, detailLevel, pixelGridRes);
    }
    if (needClover && !needGrass) {
      this.renderCloverPass(p, seed, tile, detailLevel, pixelGridRes, [0, 0, 1, 1], view.anim);
    }

    if (!needGrass) {
      if (!suppressCanvasComposite) {
        this.compositeToCanvas(detailLevel, p, resolution, seed, tile, view);
      }
      onComplete?.(performance.now() - tStart, 0);
      return { cancel: () => {} };
    }

    const gl = this.gl;
    if (!this.grassRT || !this.terrainRT) return { cancel: () => {} };

    const { slices, totalBlades } = this.computeSlices(p, detailLevel, pixelGridRes);
    const { prog: grassProg, vertsPerInstance } = this.getGrassProgramForLod(detailLevel);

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

    const wrapMultiplier = tile ? 9 : 1;
    // Budget GPU work by total vertex equivalents (accounting for 9x tile wrap AND 69-vert Max blades!)
    // so heavy Max/4K/Tiled renders stay silky smooth and NEVER trigger a GPU TDR timeout crash.
    const instWeight = wrapMultiplier * (vertsPerInstance / 33);
    const effectiveCost = totalBlades * instWeight;

    const costBudgetPerFrame =
      this.currentWorkRes >= 3072
        ? 52000
        : this.currentWorkRes >= 2048
          ? 92000
          : 145000;

    const bladesPerFrame = Math.max(
      1200,
      Math.floor(costBudgetPerFrame / instWeight)
    );
    const chunkSize = Math.max(
      600,
      Math.min(bladesPerFrame, Math.floor(42000 / instWeight))
    );

    const runSync =
      effectiveCost <= 150000 &&
      (this.currentWorkRes <= 1024 || detailLevel === 'low');

    if (runSync) {
      this.bindGrassUniforms(grassProg, p, seed, tile, detailLevel, pixelGridRes, fullUvRect, view.anim);
      for (let s = 0; s < slices.length; s++) {
        const L = slices[s];
        gl.uniform1ui(locSliceIdx, s >>> 0);
        gl.uniform1f(locSliceZ, L.z);
        gl.uniform1f(locTBase, L.tBase);
        gl.uniform1f(locTMid, L.tMid);
        gl.uniform1f(locTTip, L.tTip);
        gl.uniform1f(locLenMul, L.lenMul);
        gl.uniform1f(locWMul, L.wMul);
        gl.uniform1f(locShadowA, L.shadow);
        gl.uniform1i(locUpper, L.z > 0.72 ? 1 : 0);

        for (let offset = 0; offset < L.count; offset += chunkSize) {
          const batch = Math.min(chunkSize, L.count - offset);
          gl.uniform1ui(locOffset, offset >>> 0);
          gl.drawArraysInstanced(gl.TRIANGLES, 0, vertsPerInstance, batch * wrapMultiplier);
        }
      }

      this.hasGrass = true;
      if (needClover) {
        this.renderCloverPass(p, seed, tile, detailLevel, pixelGridRes, fullUvRect, view.anim);
      }
      if (!suppressCanvasComposite) {
        this.compositeToCanvas(detailLevel, p, resolution, seed, tile, view);
      }
      onComplete?.(performance.now() - tStart, totalBlades);
      return { cancel: () => {} };
    }

    // Smooth vertex-budgeted RAF dispatch for heavy 2K/3K/4K/Max/Tiled renders so GPU never stalls
    let cancelled = false;
    let rafId = 0;
    let sliceIdx = 0;
    let instanceOffset = 0;
    let renderedBlades = 0;
    let frameTick = 0;

    const cancel = () => {
      if (cancelled) return;
      cancelled = true;
      if (rafId) cancelAnimationFrame(rafId);
      if (this.activeCancel === cancel) this.activeCancel = null;
      onCancel?.();
    };
    this.activeCancel = cancel;

    const stepFrame = () => {
      if (cancelled || this.disposed || gl.isContextLost()) return;
      frameTick++;

      this.bindGrassUniforms(grassProg, p, seed, tile, detailLevel, pixelGridRes, fullUvRect, view.anim);
      let dispatchedThisFrame = 0;

      while (sliceIdx < slices.length && dispatchedThisFrame < bladesPerFrame) {
        const L = slices[sliceIdx];
        gl.uniform1ui(locSliceIdx, sliceIdx >>> 0);
        gl.uniform1f(locSliceZ, L.z);
        gl.uniform1f(locTBase, L.tBase);
        gl.uniform1f(locTMid, L.tMid);
        gl.uniform1f(locTTip, L.tTip);
        gl.uniform1f(locLenMul, L.lenMul);
        gl.uniform1f(locWMul, L.wMul);
        gl.uniform1f(locShadowA, L.shadow);
        gl.uniform1i(locUpper, L.z > 0.72 ? 1 : 0);

        const remainingInSlice = L.count - instanceOffset;
        const allowed = Math.min(chunkSize, bladesPerFrame - dispatchedThisFrame);
        const batch = Math.min(remainingInSlice, Math.max(400, allowed));

        gl.uniform1ui(locOffset, instanceOffset >>> 0);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, vertsPerInstance, batch * wrapMultiplier);

        instanceOffset += batch;
        renderedBlades += batch;
        dispatchedThisFrame += batch;

        if (instanceOffset >= L.count) {
          sliceIdx++;
          instanceOffset = 0;
        }
      }

      if (sliceIdx < slices.length) {
        // Composite live progress cleanly (skipped during off-screen baking so partial frames never flash!)
        if (!suppressCanvasComposite) {
          const shouldComposite =
            detailLevel === 'medium' && this.currentWorkRes >= 3072
              ? frameTick % 3 === 1
              : true;
          if (shouldComposite) {
            this.compositeToCanvas(detailLevel, p, resolution, seed, tile, view);
          }
        }
        gl.flush();
        const pct = Math.min(99, Math.round((renderedBlades / totalBlades) * 100));
        onProgress?.({
          label: `${pct}%`,
          pct,
          renderedBlades,
          totalBlades,
        });
        rafId = requestAnimationFrame(stepFrame);
      } else {
        this.hasGrass = true;
        if (needClover) {
          this.renderCloverPass(p, seed, tile, detailLevel, pixelGridRes, fullUvRect, view.anim);
        }
        if (!suppressCanvasComposite) {
          this.compositeToCanvas(detailLevel, p, resolution, seed, tile, view);
        }
        gl.flush();
        if (this.activeCancel === cancel) this.activeCancel = null;
        onProgress?.({
          label: '100%',
          pct: 100,
          renderedBlades: totalBlades,
          totalBlades,
        });
        onComplete?.(performance.now() - tStart, totalBlades);
      }
    };

    stepFrame();
    return { cancel };
  }

  // -----------------------------------------------------------------------
  // OFF-SCREEN GPU ANIMATION BAKER & INSTANT FRAME-CACHE PLAYBACK
  // -----------------------------------------------------------------------
  public clearBakedAnimation(): void {
    const gl = this.gl;
    if (!gl.isContextLost()) {
      for (const tex of this.bakedFrames) {
        gl.deleteTexture(tex);
      }
    }
    this.bakedFrames = [];
    this.bakedResolution = 0;
  }

  public hasBakedAnimation(): boolean {
    return this.bakedFrames.length > 0 && this.bakedResolution > 0;
  }

  public getBakedFrameCount(): number {
    return this.bakedFrames.length;
  }

  public getBakedResolution(): number {
    return this.bakedResolution;
  }

  /**
   * Bake every frame [0..frameCount-1] completely off-screen into GPU RGBA8 textures
   * without touching the visible canvas mid-frame. Once complete, presentBakedFrame()
   * plays any frame in <0.1ms at locked FPS with zero stutter on desktop & iPad Pro.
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
      detailLevel,
      params: p,
      resolution,
      bakeResolution,
      frameCount,
      seed,
      tile,
      tickScope,
      view,
      onProgress,
      isCancelled,
    } = options;

    const totalFrames = Math.max(2, Math.round(frameCount));
    const isLow = detailLevel === 'low';
    const pixelGridRes = this.computeEffectivePixelGrid(resolution, p);
    const bakeSize = Math.max(
      16,
      Math.min(isLow ? Math.min(pixelGridRes, bakeResolution) : bakeResolution, this.maxTextureSize)
    );
    const filterMode = isLow ? gl.NEAREST : gl.LINEAR;
    const wrapMode = tile ? gl.REPEAT : gl.CLAMP_TO_EDGE;

    const newFrames: WebGLTexture[] = [];

    try {
      for (let f = 0; f < totalFrames; f++) {
        if (this.disposed || gl.isContextLost() || isCancelled?.()) {
          for (const t of newFrames) gl.deleteTexture(t);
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
            scope: f === 0 ? 'all' : tickScope,
            detailLevel,
            params: p,
            resolution,
            workResolution: bakeSize,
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
          for (const t of newFrames) gl.deleteTexture(t);
          return false;
        }

        const tex = gl.createTexture();
        if (!tex) {
          for (const t of newFrames) gl.deleteTexture(t);
          return false;
        }
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texImage2D(
          gl.TEXTURE_2D,
          0,
          gl.RGBA8,
          bakeSize,
          bakeSize,
          0,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          null
        );
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filterMode);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filterMode);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapMode);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapMode);

        gl.bindFramebuffer(gl.FRAMEBUFFER, this.bakeFbo);
        gl.framebufferTexture2D(
          gl.FRAMEBUFFER,
          gl.COLOR_ATTACHMENT0,
          gl.TEXTURE_2D,
          tex,
          0
        );

        this.compositeToFramebuffer(
          this.bakeFbo,
          bakeSize,
          detailLevel,
          p,
          resolution,
          seed,
          tile,
          frameView
        );

        gl.framebufferTexture2D(
          gl.FRAMEBUFFER,
          gl.COLOR_ATTACHMENT0,
          gl.TEXTURE_2D,
          null,
          0
        );
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.bindTexture(gl.TEXTURE_2D, null);
        gl.flush();

        newFrames.push(tex);
        onProgress?.({
          frame: f + 1,
          totalFrames,
          pct: Math.round(((f + 1) / totalFrames) * 100),
        });

        // Yield 1 animation frame between baked frames so UI & iPad GPU stay silky responsive
        await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
      }

      if (this.disposed || gl.isContextLost() || isCancelled?.()) {
        for (const t of newFrames) gl.deleteTexture(t);
        return false;
      }

      this.bakedFrames = newFrames;
      this.bakedResolution = bakeSize;
      return true;
    } catch {
      for (const t of newFrames) {
        if (!gl.isContextLost()) gl.deleteTexture(t);
      }
      return false;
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
      detailLevel,
      params: p,
      resolution,
      bakeResolution,
      frameCount,
      seed,
      tile,
      tickScope,
      restoreView,
      onProgress,
      isCancelled,
    } = options;

    const totalFrames = Math.max(2, Math.round(frameCount));
    const isLow = detailLevel === 'low';
    const pixelGridRes = this.computeEffectivePixelGrid(resolution, p);
    // Cap per-frame 5-map 3D resolution cleanly for desktop & iPad VRAM budgets
    const max3DSize = totalFrames > 20 ? 384 : 512;
    const bakeSize = Math.max(
      16,
      Math.min(
        isLow ? Math.min(pixelGridRes, bakeResolution) : Math.min(bakeResolution, max3DSize),
        this.maxTextureSize
      )
    );

    const channels: PbrMapChannel[] = ['albedo', 'normal', 'height', 'roughness', 'ao'];
    const pbrFrames: PbrSnapshotSet[] = [];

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
            detailLevel,
            params: p,
            resolution,
            workResolution: bakeSize,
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
            detailLevel,
            p,
            resolution,
            seed,
            tile,
            { tileGrid: 1, showSeams: false, mapChannel: ch, anim: frameAnim },
            bakeSize
          );
          gl.finish();

          const out = document.createElement('canvas');
          out.width = bakeSize;
          out.height = bakeSize;
          const ctx = out.getContext('2d', { alpha: false });
          if (ctx) {
            ctx.imageSmoothingEnabled = !isLow;
            ctx.drawImage(this.canvas, 0, 0, bakeSize, bakeSize);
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
        await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
      }

      if (this.disposed || gl.isContextLost() || isCancelled?.()) {
        return null;
      }

      this.compositeToCanvas(detailLevel, p, resolution, seed, tile, restoreView);
      return pbrFrames;
    } catch {
      return null;
    }
  }

  /**
   * Present a pre-baked GPU frame texture onto the visible canvas in <0.1ms.
   * Supports live 1×1..4×4 tile grid & seam guides with zero re-baking.
   */
  public presentBakedFrame(
    frameIndex: number,
    view: Pick<RenderViewOptions, 'tileGrid' | 'showSeams'>,
    detailLevel: DetailLevel
  ): boolean {
    if (this.disposed || this.gl.isContextLost() || this.bakedFrames.length === 0) return false;
    const gl = this.gl;
    const count = this.bakedFrames.length;
    const idx = ((Math.floor(frameIndex) % count) + count) % count;
    const tex = this.bakedFrames[idx];

    const grid = Math.max(1, view.tileGrid);
    const targetSize =
      detailLevel === 'low'
        ? grid > 1
          ? Math.min(this.maxTextureSize, Math.max(256, this.bakedResolution * grid))
          : this.bakedResolution
        : grid > 1
          ? Math.min(this.maxTextureSize, Math.max(512, this.bakedResolution * Math.min(grid, 2)))
          : Math.max(256, this.bakedResolution);

    if (this.canvas.width !== targetSize || this.canvas.height !== targetSize) {
      this.canvas.width = targetSize;
      this.canvas.height = targetSize;
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, targetSize, targetSize);
    gl.disable(gl.BLEND);

    const playbackProg = this.getPlaybackProgram();
    gl.useProgram(playbackProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.uniform1i(this.getLoc(playbackProg, 'uFrameTex'), 0);
    gl.uniform1i(this.getLoc(playbackProg, 'uTileGrid'), grid);
    gl.uniform1i(this.getLoc(playbackProg, 'uShowSeams'), view.showSeams ? 1 : 0);
    gl.uniform1f(this.getLoc(playbackProg, 'uCanvasSize'), targetSize);

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    return true;
  }

  /**
   * Capture a clean single-tile Color (Albedo) thumbnail synchronously, even while
   * multi-tile preview or another PBR map channel is active.
   */
  public withSingleTileFrame<T>(
    detailLevel: DetailLevel,
    p: GrassParams,
    resolution: TextureResolution,
    seed: number,
    tile: boolean,
    currentView: RenderViewOptions,
    fn: (canvas: HTMLCanvasElement) => T
  ): T {
    const needsSwitch =
      currentView.tileGrid > 1 ||
      (currentView.mapChannel && currentView.mapChannel !== 'albedo') ||
      Boolean(currentView.splitChannel);
    if (needsSwitch) {
      this.compositeToCanvas(
        detailLevel,
        p,
        resolution,
        seed,
        tile,
        { tileGrid: 1, showSeams: false, mapChannel: 'albedo', anim: currentView.anim },
        detailLevel === 'low' ? resolution : this.currentWorkRes
      );
      this.gl.finish();
    }
    const result = fn(this.canvas);
    if (needsSwitch) {
      this.compositeToCanvas(detailLevel, p, resolution, seed, tile, currentView);
    }
    return result;
  }

  /**
   * Capture all 5 PBR texture maps (Albedo, Normal, Height, Roughness, AO) into offscreen
   * canvases for the real-time interactive 3D PBR material preview.
   */
  public capturePbrMapsFor3D(
    detailLevel: DetailLevel,
    p: GrassParams,
    resolution: TextureResolution,
    seed: number,
    tile: boolean,
    currentView: RenderViewOptions,
    previewSize = 1024
  ): PbrSnapshotSet | null {
    if (
      this.disposed ||
      this.gl.isContextLost() ||
      !this.groundRT ||
      !this.grassRT ||
      !this.cloverRT
    ) {
      return null;
    }

    const size =
      detailLevel === 'low'
        ? Math.max(32, Math.min(previewSize, resolution))
        : Math.max(256, Math.min(previewSize, this.currentWorkRes || previewSize));

    const channels: PbrMapChannel[] = ['albedo', 'normal', 'height', 'roughness', 'ao'];
    const result = {} as PbrSnapshotSet;

    for (const ch of channels) {
      this.compositeToCanvas(
        detailLevel,
        p,
        resolution,
        seed,
        tile,
        { tileGrid: 1, showSeams: false, mapChannel: ch, anim: currentView.anim },
        size
      );
      this.gl.finish();

      const out = document.createElement('canvas');
      out.width = size;
      out.height = size;
      const ctx = out.getContext('2d', { alpha: false });
      if (ctx) {
        ctx.imageSmoothingEnabled = detailLevel !== 'low';
        ctx.drawImage(this.canvas, 0, 0, size, size);
      }
      result[ch] = out;
    }

    // Restore the 2D preview canvas to the user's current view
    this.compositeToCanvas(detailLevel, p, resolution, seed, tile, currentView);
    return result;
  }

  /**
   * Export a clean single-tile PNG Blob asynchronously for the active PBR map channel.
   * For 8K (8192×8192) or resolutions exceeding GPU maxTextureSize, renders seamless
   * GPU UV-quadrant tiles stitched onto an offscreen canvas so 8K export works reliably everywhere!
   */
  public async exportPNGBlob(
    detailLevel: DetailLevel,
    p: GrassParams,
    resolution: TextureResolution,
    seed: number,
    tile: boolean,
    currentView: RenderViewOptions,
    onExportProgress?: (pct: number) => void
  ): Promise<Blob | null> {
    if (this.disposed || this.gl.isContextLost()) return null;
    const ch: PbrMapChannel = currentView.mapChannel ?? 'albedo';

    // Seamless tiled GPU quadrant bake for 8K (or whenever target > maxTextureSize)
    if (resolution > this.maxTextureSize) {
      const maps = await this.exportTiledHighResPbrMaps(
        detailLevel,
        p,
        resolution,
        seed,
        tile,
        [ch],
        currentView,
        onExportProgress,
        true
      );
      return maps[ch] ?? null;
    }

    const singleSize = detailLevel === 'low' ? resolution : this.currentWorkRes;
    if (currentView.tileGrid > 1 || Boolean(currentView.splitChannel) || this.canvas.width !== singleSize) {
      this.compositeToCanvas(
        detailLevel,
        p,
        resolution,
        seed,
        tile,
        { tileGrid: 1, showSeams: false, mapChannel: ch, anim: currentView.anim },
        singleSize
      );
      this.gl.finish();
    }

    const blob = await new Promise<Blob | null>((resolve) => {
      if (this.canvas.toBlob) {
        this.canvas.toBlob((b) => resolve(b), 'image/png');
      } else {
        resolve(null);
      }
    });

    if (!this.disposed) {
      this.compositeToCanvas(detailLevel, p, resolution, seed, tile, currentView);
    }
    return blob;
  }

  /**
   * Render a fresh (detailLevel, resolution) variant ONCE and extract all requested PBR map
   * channels (Albedo, Normal, Height, Roughness, AO) as single-tile PNG Blobs.
   * Supports optional animation frame state and reusing cached terrain/ground FBOs across frames.
   */
  public async renderAndExportPbrMaps(
    detailLevel: DetailLevel,
    p: GrassParams,
    resolution: TextureResolution,
    seed: number,
    tile: boolean,
    channels: PbrMapChannel[],
    onExportProgress?: (pct: number) => void,
    isCancelled?: () => boolean,
    anim?: AnimationRenderState,
    reuseTerrainGround = false
  ): Promise<Partial<Record<PbrMapChannel, Blob>>> {
    if (this.disposed || this.gl.isContextLost() || isCancelled?.()) return {};
    const uniqueChannels: PbrMapChannel[] =
      channels.length > 0 ? Array.from(new Set(channels)) : ['albedo'];

    if (resolution > this.maxTextureSize) {
      return this.exportTiledHighResPbrMaps(
        detailLevel,
        p,
        resolution,
        seed,
        tile,
        uniqueChannels,
        { tileGrid: 1, showSeams: false, mapChannel: uniqueChannels[0], anim },
        onExportProgress,
        false,
        isCancelled
      );
    }

    onExportProgress?.(4);
    await new Promise<void>((resolve) => {
      let settled = false;
      const done = () => {
        if (!settled) {
          settled = true;
          resolve();
        }
      };
      const handle = this.renderDirty({
        scope: reuseTerrainGround ? 'grass' : 'all',
        detailLevel,
        params: p,
        resolution,
        workResolution: resolution,
        seed,
        tile,
        view: { tileGrid: 1, showSeams: false, mapChannel: uniqueChannels[0], anim },
        onProgress: (prog) => {
          if (isCancelled?.()) {
            handle.cancel();
            done();
            return;
          }
          onExportProgress?.(Math.min(78, Math.max(4, Math.round(prog.pct * 0.76))));
        },
        onComplete: () => done(),
      });
    });

    if (this.disposed || this.gl.isContextLost() || isCancelled?.()) return {};

    const singleSize = detailLevel === 'low' ? resolution : this.currentWorkRes;
    const out: Partial<Record<PbrMapChannel, Blob>> = {};

    for (let i = 0; i < uniqueChannels.length; i++) {
      if (this.disposed || this.gl.isContextLost() || isCancelled?.()) break;
      const ch = uniqueChannels[i];
      this.compositeToCanvas(
        detailLevel,
        p,
        resolution,
        seed,
        tile,
        { tileGrid: 1, showSeams: false, mapChannel: ch, anim },
        singleSize
      );
      this.gl.finish();

      const blob = await new Promise<Blob | null>((resolve) => {
        if (this.canvas.toBlob) {
          this.canvas.toBlob((b) => resolve(b), 'image/png');
        } else {
          resolve(null);
        }
      });
      if (blob) out[ch] = blob;
      onExportProgress?.(Math.min(99, 78 + Math.round(((i + 1) / uniqueChannels.length) * 21)));
    }

    onExportProgress?.(100);
    return out;
  }

  /**
   * Render a fresh (detailLevel, resolution) variant and export a single-tile PNG Blob.
   */
  public async renderAndExportPNGBlob(
    detailLevel: DetailLevel,
    p: GrassParams,
    resolution: TextureResolution,
    seed: number,
    tile: boolean,
    onExportProgress?: (pct: number) => void,
    isCancelled?: () => boolean,
    mapChannel: PbrMapChannel = 'albedo'
  ): Promise<Blob | null> {
    const maps = await this.renderAndExportPbrMaps(
      detailLevel,
      p,
      resolution,
      seed,
      tile,
      [mapChannel],
      onExportProgress,
      isCancelled
    );
    return maps[mapChannel] ?? null;
  }

  private async exportTiledHighResPbrMaps(
    detailLevel: DetailLevel,
    p: GrassParams,
    resolution: TextureResolution,
    seed: number,
    tile: boolean,
    channels: PbrMapChannel[],
    currentView: RenderViewOptions,
    onExportProgress?: (pct: number) => void,
    restoreAfter = true,
    isCancelled?: () => boolean
  ): Promise<Partial<Record<PbrMapChannel, Blob>>> {
    const gl = this.gl;
    const gridN = Math.ceil(resolution / this.maxTextureSize); // 2×2 for 8K on 4K GPU
    const tileRes = Math.round(resolution / gridN);
    const totalTiles = gridN * gridN;

    const stitchEntries: {
      channel: PbrMapChannel;
      canvas: HTMLCanvasElement;
      ctx: CanvasRenderingContext2D;
    }[] = [];

    for (const ch of channels) {
      const c = document.createElement('canvas');
      c.width = resolution;
      c.height = resolution;
      const ctx = c.getContext('2d', { alpha: false });
      if (!ctx) return {};
      stitchEntries.push({ channel: ch, canvas: c, ctx });
    }

    const prevWorkRes = this.currentWorkRes;
    const pixelGridRes = this.computeEffectivePixelGrid(resolution, p);
    this.ensureTargets(tileRes, tile, false);
    this.ensureWeatherNoise(seed, tile);
    this.renderTerrainPass(p, seed, tile, detailLevel);

    const { slices } = this.computeSlices(p, detailLevel, pixelGridRes);
    const { prog: grassProg, vertsPerInstance } = this.getGrassProgramForLod(detailLevel);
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
    const wrapMultiplier = tile ? 9 : 1;
    const instWeight = wrapMultiplier * (vertsPerInstance / 33);
    const bladesPerFrame = Math.max(1200, Math.floor(52000 / instWeight));
    const chunkSize = Math.max(600, Math.min(bladesPerFrame, Math.floor(40000 / instWeight)));
    const totalBladesAllTiles = slices.reduce((sum, s) => sum + s.count, 0) * totalTiles;

    let completedBlades = 0;
    onExportProgress?.(2);

    // Row 0 on 2D canvas is TOP (v near 1.0); row gridN-1 is BOTTOM (v near 0.0)
    for (let row = 0; row < gridN; row++) {
      for (let col = 0; col < gridN; col++) {
        if (this.disposed || gl.isContextLost() || isCancelled?.()) return {};

        const minU = col / gridN;
        const spanU = 1 / gridN;
        const minV = (gridN - 1 - row) / gridN;
        const spanV = 1 / gridN;
        const uvRect: [number, number, number, number] = [minU, minV, spanU, spanV];

        this.renderGroundPass(p, seed, tile, detailLevel, pixelGridRes, uvRect);

        if (this.grassRT) {
          gl.bindFramebuffer(gl.FRAMEBUFFER, this.grassRT.fbo);
          gl.viewport(0, 0, this.grassRT.size, this.grassRT.size);
          gl.clearColor(0, 0, 0, 0);
          gl.clear(gl.COLOR_BUFFER_BIT);
        }

        let dispatchedSinceYield = 0;
        this.bindGrassUniforms(grassProg, p, seed, tile, detailLevel, pixelGridRes, uvRect, currentView.anim);
        for (let s = 0; s < slices.length; s++) {
          const L = slices[s];
          gl.uniform1ui(locSliceIdx, s >>> 0);
          gl.uniform1f(locSliceZ, L.z);
          gl.uniform1f(locTBase, L.tBase);
          gl.uniform1f(locTMid, L.tMid);
          gl.uniform1f(locTTip, L.tTip);
          gl.uniform1f(locLenMul, L.lenMul);
          gl.uniform1f(locWMul, L.wMul);
          gl.uniform1f(locShadowA, L.shadow);
          gl.uniform1i(locUpper, L.z > 0.72 ? 1 : 0);

          for (let offset = 0; offset < L.count; offset += chunkSize) {
            if (this.disposed || gl.isContextLost() || isCancelled?.()) return {};
            const batch = Math.min(chunkSize, L.count - offset);
            gl.uniform1ui(locOffset, offset >>> 0);
            gl.drawArraysInstanced(gl.TRIANGLES, 0, vertsPerInstance, batch * wrapMultiplier);
            dispatchedSinceYield += batch;
            completedBlades += batch;

            if (dispatchedSinceYield >= bladesPerFrame) {
              gl.flush();
              dispatchedSinceYield = 0;
              const pct = Math.min(
                86,
                Math.max(2, Math.round((completedBlades / Math.max(1, totalBladesAllTiles)) * 84))
              );
              onExportProgress?.(pct);
              await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
              if (this.disposed || gl.isContextLost() || isCancelled?.()) return {};
              this.bindGrassUniforms(grassProg, p, seed, tile, detailLevel, pixelGridRes, uvRect, currentView.anim);
              gl.uniform1ui(locSliceIdx, s >>> 0);
              gl.uniform1f(locSliceZ, L.z);
              gl.uniform1f(locTBase, L.tBase);
              gl.uniform1f(locTMid, L.tMid);
              gl.uniform1f(locTTip, L.tTip);
              gl.uniform1f(locLenMul, L.lenMul);
              gl.uniform1f(locWMul, L.wMul);
              gl.uniform1f(locShadowA, L.shadow);
              gl.uniform1i(locUpper, L.z > 0.72 ? 1 : 0);
            }
          }
        }

        this.renderCloverPass(p, seed, tile, detailLevel, pixelGridRes, uvRect, currentView.anim);

        // Composite every requested PBR channel for this quadrant in <0.5ms each!
        for (const entry of stitchEntries) {
          this.compositeToCanvas(
            detailLevel,
            p,
            resolution,
            seed,
            tile,
            { tileGrid: 1, showSeams: false, mapChannel: entry.channel, anim: currentView.anim },
            tileRes,
            uvRect
          );
          gl.finish();
          entry.ctx.drawImage(this.canvas, col * tileRes, row * tileRes, tileRes, tileRes);
        }

        await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
      }
    }

    const out: Partial<Record<PbrMapChannel, Blob>> = {};
    for (let i = 0; i < stitchEntries.length; i++) {
      if (this.disposed || isCancelled?.()) break;
      const entry = stitchEntries[i];
      const blob = await new Promise<Blob | null>((resolve) => {
        entry.canvas.toBlob((b) => resolve(b), 'image/png');
      });
      if (blob) out[entry.channel] = blob;
      onExportProgress?.(Math.min(99, 88 + Math.round(((i + 1) / stitchEntries.length) * 11)));
    }

    // Invalidate cached FBOs (since they held the last quadrant) and optionally restore full-tile viewport
    this.hasGround = false;
    this.hasGrass = false;
    this.hasClover = false;
    if (restoreAfter && !this.disposed && !isCancelled?.()) {
      await new Promise<void>((resolve) => {
        this.renderDirty({
          scope: 'all',
          detailLevel,
          params: p,
          resolution,
          workResolution: prevWorkRes || Math.min(resolution, this.maxTextureSize),
          seed,
          tile,
          view: currentView,
          onComplete: () => resolve(),
        });
      });
    }

    onExportProgress?.(100);
    return out;
  }

  public dispose(): void {
    this.activeCancel?.();
    this.activeCancel = null;
    this.disposed = true;

    const gl = this.gl;
    if (gl.isContextLost()) {
      this.bakedFrames = [];
      this.bakeFbo = null;
      this.terrainRT = null;
      this.weatherNoiseRT = null;
      this.hasWeatherNoise = false;
      this.groundRT = null;
      this.grassRT = null;
      this.cloverRT = null;
      this.uniformCache.clear();
      return;
    }

    this.clearBakedAnimation();
    if (this.bakeFbo) {
      gl.deleteFramebuffer(this.bakeFbo);
      this.bakeFbo = null;
    }

    deleteRenderTarget(gl, this.terrainRT);
    deleteRenderTarget(gl, this.weatherNoiseRT);
    deleteRenderTarget(gl, this.groundRT);
    deleteRenderTarget(gl, this.grassRT);
    deleteRenderTarget(gl, this.cloverRT);
    this.terrainRT = null;
    this.weatherNoiseRT = null;
    this.hasWeatherNoise = false;
    this.groundRT = null;
    this.grassRT = null;
    this.cloverRT = null;

    gl.deleteProgram(this.terrainProg);
    if (this.weatherNoiseProg) gl.deleteProgram(this.weatherNoiseProg);
    gl.deleteProgram(this.groundProg);
    if (this.grassProgHigh) gl.deleteProgram(this.grassProgHigh);
    if (this.grassProgMax) gl.deleteProgram(this.grassProgMax);
    if (this.grassProgStylized) gl.deleteProgram(this.grassProgStylized);
    gl.deleteProgram(this.cloverProg);
    gl.deleteProgram(this.compositeColorStdProg);
    if (this.compositeColorPixelProg) gl.deleteProgram(this.compositeColorPixelProg);
    if (this.compositeColorOilProg) gl.deleteProgram(this.compositeColorOilProg);
    if (this.compositePbrProg) gl.deleteProgram(this.compositePbrProg);
    if (this.playbackProg) gl.deleteProgram(this.playbackProg);
    if (this.emptyVao) gl.deleteVertexArray(this.emptyVao);
    this.uniformCache.clear();
  }
}
