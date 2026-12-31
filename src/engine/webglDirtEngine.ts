/**
 * WebGL2 GPU Procedural Dirt, Soil, Mud & Bare Ground Engine (16px up to true 8K 8192×8192).
 *
 * Layered GPU Pipeline:
 *  1. Terrain Pass (full-domain + sub-tile)  — seamless periodic macro/micro relief, erosion rills,
 *                                              toroidal trail ruts, Voronoi clods & desiccation cracks.
 *  2. Soil Base Pass                         — rich soil archetypes, organic humus/ochre/strata mottling,
 *                                              high-frequency mineral grit, sparse moss & crack shadows.
 *  3. Contact AO & Mud-Collar Pass           — displaced mud rims, tight crevice contact AO & grounded
 *                                              grazing shadows (isolated from height/roughness buffers).
 *  4. Embedded Stones & Pebbles Pass         — Voronoi-faceted rocks & tumbled pebbles reading live
 *                                              ground color/height/moisture for true mud embedment,
 *                                              capillary wetness & mineral grain (zero hovering stickers).
 *  5. Embedded Debris & Growth Pass          — gnarled bark twigs/roots emerging from soil, multi-species
 *                                              veined leaves pressed into mud, curved rooted grass shoots.
 *  6. Unified Composite & PBR Pass           — unified heightfield, finite-difference tangent normals,
 *                                              3×3 wrapped puddle ripples, frost/snow, dew, painterly
 *                                              impasto & stylized cel shading, plus 16-bit Height & ORM.
 *  7. 8K (8192×8192) 4×4096 GPU Atlas        — seamless 4×4 padded chunked rendering into 4 × 4096px
 *                                              quadrants + hardware-zoomed viewport + streaming 8K export.
 */

import {
  DEFAULT_DIRT_PARAMS,
  DIRT_SLIDER_SECTIONS,
  type DirtDirtyScope,
  type DirtParamKey,
  type DirtParams,
} from './dirtSchema';
import type {
  PbrMapChannel,
  TextureResolution,
  TextureStyle,
  TileGridSize,
} from './schema';
import {
  isConstrainedGpuDevice,
  type AnimationRenderState,
  type ExportMapKey,
  type PbrSnapshotSet,
  type RenderHandle,
  type RenderProgress,
  type RenderViewOptions,
  type ViewportCameraState,
} from './webglGrassEngine';
import {
  DEFAULT_EXPORT_FORMAT_OPTIONS,
  encodeStreamingRgbaToFormat,
  resolveExportFormatForTarget,
  transformRgbaBufferInPlace,
  type ExportFormatOptions,
} from '../utils/exportFormats';
import { nextFrame, scheduleFrame } from '../utils/frameScheduler';
import { computeChunkHaloPx } from './chunkHalo';

type InternalRenderChannel = PbrMapChannel | 'orm' | 'height16';

export interface DirtIncrementalRenderOptions {
  scope: 'all' | DirtDirtyScope;
  style: TextureStyle;
  params: DirtParams;
  resolution: TextureResolution;
  seed: number;
  tile: boolean;
  view: RenderViewOptions;
  workResolution?: number;
  suppressCanvasComposite?: boolean;
  onProgress?: (p: RenderProgress) => void;
  onComplete?: (ms: number, totalElements: number) => void;
  onCancel?: () => void;
}

export interface DirtBakeAnimationOptions {
  style: TextureStyle;
  params: DirtParams;
  resolution: TextureResolution;
  frameCount: number;
  seed: number;
  tile: boolean;
  view: RenderViewOptions;
  onProgress?: (p: { frame: number; totalFrames: number; pct: number }) => void;
  isCancelled?: () => boolean;
}

export interface DirtBakePbrAnimationOptions {
  style: TextureStyle;
  params: DirtParams;
  resolution: TextureResolution;
  frameCount: number;
  seed: number;
  tile: boolean;
  restoreView: RenderViewOptions;
  onProgress?: (p: { frame: number; totalFrames: number; pct: number }) => void;
  isCancelled?: () => boolean;
}

// ---------------------------------------------------------------------------
// Shared GLSL ES 3.00 Vertex & Periodic Noise Library
// ---------------------------------------------------------------------------

const FULLSCREEN_VS = `#version 300 es
precision highp float;
precision highp int;
out vec2 vUv;
void main() {
  float x = float((gl_VertexID & 1) << 2) - 1.0;
  float y = float((gl_VertexID & 2) << 1) - 1.0;
  vUv = vec2(x, y) * 0.5 + 0.5;
  gl_Position = vec4(x, y, 0.0, 1.0);
}
`;

const GLSL_NOISE_LIB = /* glsl */ `
uint hashU32(uint x) {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

uint pcgHash(uint v) {
  uint state = v * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

float hashToFloat(uint h) {
  return float(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

uint hash2U(int x, int y, uint seed) {
  uint ux = uint(x) * 374761393u;
  uint uy = uint(y) * 668265263u;
  return hashU32(ux ^ uy ^ (seed * 1442695041u));
}

float hash21(int x, int y, uint seed) {
  return float(hash2U(x, y, seed) & 0x00ffffffu) / 16777216.0;
}

vec2 hash22(int x, int y, uint seed) {
  uint h = hash2U(x, y, seed);
  float a = float(h & 0xffffu) / 65536.0;
  float b = float((h >> 16u) & 0xffffu) / 65536.0;
  return vec2(a, b);
}

int wrapInt(int v, int period) {
  int r = v % period;
  return r < 0 ? r + period : r;
}

vec2 gradDir(int ix, int iy, uint seed) {
  float ang = hash21(ix, iy, seed) * 6.28318530718;
  return vec2(cos(ang), sin(ang));
}

// Seamless periodic gradient noise with independent integer X/Y periods
float gradNoise2DAniso(vec2 uv, vec2 period, int tile, uint seed) {
  int ipx = max(1, int(floor(period.x + 0.5)));
  int ipy = max(1, int(floor(period.y + 0.5)));
  vec2 p = uv * vec2(float(ipx), float(ipy));
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

  int x0 = int(i.x);
  int y0 = int(i.y);
  int x1 = x0 + 1;
  int y1 = y0 + 1;
  if (tile == 1) {
    x0 = wrapInt(x0, ipx);
    y0 = wrapInt(y0, ipy);
    x1 = wrapInt(x1, ipx);
    y1 = wrapInt(y1, ipy);
  }

  float d00 = dot(gradDir(x0, y0, seed), f - vec2(0.0, 0.0));
  float d10 = dot(gradDir(x1, y0, seed), f - vec2(1.0, 0.0));
  float d01 = dot(gradDir(x0, y1, seed), f - vec2(0.0, 1.0));
  float d11 = dot(gradDir(x1, y1, seed), f - vec2(1.0, 1.0));

  float nx0 = mix(d00, d10, u.x);
  float nx1 = mix(d01, d11, u.x);
  return mix(nx0, nx1, u.y) * 0.70710678 + 0.5;
}

float gradNoise2D(vec2 uv, float period, int tile, uint seed) {
  float p = max(1.0, floor(period + 0.5));
  return gradNoise2DAniso(uv, vec2(p, p), tile, seed);
}

float fbm2DAniso(vec2 uv, vec2 basePeriod, int octaves, float gain, int tile, uint seed) {
  float sum = 0.0;
  float amp = 0.5;
  float norm = 0.0;
  vec2 per = vec2(max(1.0, floor(basePeriod.x + 0.5)), max(1.0, floor(basePeriod.y + 0.5)));
  for (int o = 0; o < 7; o++) {
    if (o >= octaves) break;
    sum += amp * gradNoise2DAniso(uv, per, tile, seed + uint(o) * 97u);
    norm += amp;
    per *= 2.0;
    amp *= gain;
  }
  return sum / max(0.0001, norm);
}

float fbm2D(vec2 uv, float basePeriod, int octaves, float gain, int tile, uint seed) {
  float p = max(1.0, floor(basePeriod + 0.5));
  return fbm2DAniso(uv, vec2(p, p), octaves, gain, tile, seed);
}

float ridgedFbm2DAniso(vec2 uv, vec2 basePeriod, int octaves, float gain, int tile, uint seed) {
  float sum = 0.0;
  float amp = 0.5;
  float norm = 0.0;
  vec2 per = vec2(max(1.0, floor(basePeriod.x + 0.5)), max(1.0, floor(basePeriod.y + 0.5)));
  for (int o = 0; o < 6; o++) {
    if (o >= octaves) break;
    float n = gradNoise2DAniso(uv, per, tile, seed + uint(o) * 131u);
    float r = 1.0 - abs(n * 2.0 - 1.0);
    sum += amp * (r * r);
    norm += amp;
    per *= 2.0;
    amp *= gain;
  }
  return sum / max(0.0001, norm);
}

float ridgedFbm2D(vec2 uv, float basePeriod, int octaves, float gain, int tile, uint seed) {
  float p = max(1.0, floor(basePeriod + 0.5));
  return ridgedFbm2DAniso(uv, vec2(p, p), octaves, gain, tile, seed);
}

// Returns vec4(f1Dist, edgeDist (f2 - f1), cellHashA, cellHashB)
vec4 voronoi2D(vec2 uv, float period, float jitter, int tile, uint seed) {
  int ip = max(1, int(floor(period + 0.5)));
  vec2 p = uv * float(ip);
  vec2 n = floor(p);
  vec2 f = fract(p);

  float md1 = 8.0;
  float md2 = 8.0;
  vec2 bestOffset = vec2(0.0);
  vec2 bestHash = vec2(0.0);

  for (int j = -1; j <= 1; j++) {
    for (int i = -1; i <= 1; i++) {
      int cx = int(n.x) + i;
      int cy = int(n.y) + j;
      int wx = tile == 1 ? wrapInt(cx, ip) : cx;
      int wy = tile == 1 ? wrapInt(cy, ip) : cy;
      vec2 o = hash22(wx, wy, seed);
      vec2 pt = vec2(float(i), float(j)) + mix(vec2(0.5), o, jitter) - f;
      float d = dot(pt, pt);
      if (d < md1) {
        md2 = md1;
        md1 = d;
        bestOffset = pt;
        bestHash = o;
      } else if (d < md2) {
        md2 = d;
      }
    }
  }

  float edgeDist = 8.0;
  for (int j = -1; j <= 1; j++) {
    for (int i = -1; i <= 1; i++) {
      int cx = int(n.x) + i;
      int cy = int(n.y) + j;
      int wx = tile == 1 ? wrapInt(cx, ip) : cx;
      int wy = tile == 1 ? wrapInt(cy, ip) : cy;
      vec2 o = hash22(wx, wy, seed);
      vec2 pt = vec2(float(i), float(j)) + mix(vec2(0.5), o, jitter) - f;
      vec2 diff = pt - bestOffset;
      if (dot(diff, diff) > 1e-5) {
        float d = dot(0.5 * (bestOffset + pt), normalize(diff));
        edgeDist = min(edgeDist, d);
      }
    }
  }

  return vec4(sqrt(md1), max(0.0, edgeDist), bestHash.x, bestHash.y);
}

// Smooth local-space (non-tiling) continuous gradient noise for rock/leaf/bark detail
float localNoise2D(vec2 p, uint seed) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  int x0 = int(i.x);
  int y0 = int(i.y);
  float d00 = dot(gradDir(x0, y0, seed), f - vec2(0.0, 0.0));
  float d10 = dot(gradDir(x0 + 1, y0, seed), f - vec2(1.0, 0.0));
  float d01 = dot(gradDir(x0, y0 + 1, seed), f - vec2(0.0, 1.0));
  float d11 = dot(gradDir(x0 + 1, y0 + 1, seed), f - vec2(1.0, 1.0));
  return mix(mix(d00, d10, u.x), mix(d01, d11, u.x), u.y) * 0.70710678 + 0.5;
}

float localFbm2D(vec2 p, int octaves, uint seed) {
  float sum = 0.0;
  float amp = 0.5;
  float norm = 0.0;
  mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
  for (int o = 0; o < 5; o++) {
    if (o >= octaves) break;
    sum += amp * localNoise2D(p, seed + uint(o) * 71u);
    norm += amp;
    p = rot * p * 2.03 + vec2(13.7, 7.1);
    amp *= 0.5;
  }
  return sum / max(0.0001, norm);
}

// Local-space Voronoi for sharp rock cleavage facets & fractures
vec3 localVoronoi2D(vec2 p, uint seed) {
  vec2 n = floor(p);
  vec2 f = fract(p);
  float md1 = 8.0;
  float md2 = 8.0;
  vec2 bestVec = vec2(0.0);
  float bestId = 0.0;
  for (int j = -1; j <= 1; j++) {
    for (int i = -1; i <= 1; i++) {
      int cx = int(n.x) + i;
      int cy = int(n.y) + j;
      vec2 o = hash22(cx, cy, seed);
      vec2 pt = vec2(float(i), float(j)) + o - f;
      float d = dot(pt, pt);
      if (d < md1) {
        md2 = md1;
        md1 = d;
        bestVec = pt;
        bestId = o.x;
      } else if (d < md2) {
        md2 = d;
      }
    }
  }
  return vec3(sqrt(md1), sqrt(md2) - sqrt(md1), bestId);
}

vec3 rgb2hsv(vec3 c) {
  vec4 K = vec4(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
  vec4 p = mix(vec4(c.bg, K.wz), vec4(c.gb, K.xy), step(c.b, c.g));
  vec4 q = mix(vec4(p.xyw, c.r), vec4(c.r, p.yzx), step(p.x, c.r));
  float d = q.x - min(q.w, q.y);
  float e = 1.0e-10;
  return vec3(abs(q.z + (q.w - q.y) / (6.0 * d + e)), d / (q.x + e), q.x);
}

vec3 hsv2rgb(vec3 c) {
  vec4 K = vec4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
  vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
  return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
}
`;

// ---------------------------------------------------------------------------
// Pass 1: Seamless Terrain Height, Clods, Erosion Rills, Toroidal Ruts & Cracks
// Output RGBA: R = height (0..1), G = crackMask (0..1), B = moistureMask (0..1), A = clodMask (0..1)
// ---------------------------------------------------------------------------

const TERRAIN_FS = `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 outTerrain;

uniform uint uSeed;
uniform int uTile;
uniform vec4 uTileRect;

uniform float uLargeRelief;
uniform float uLargeScale;
uniform float uTerrainRelief;
uniform float uTerrainScale;
uniform float uTerrainMicroBump;
uniform float uClodDensity;
uniform float uClodScale;
uniform float uClodRelief;
uniform float uCrackAmount;
uniform float uCrackScale;
uniform float uCrackDepth;
uniform float uErosionRills;
uniform float uTrailRuts;
uniform float uCompaction;
uniform float uMoisturePatches;
uniform float uSoilMoisture;
uniform float uSoilStrata;
uniform int uStyleMode;
uniform float uStylizedChunkiness;

${GLSL_NOISE_LIB}

void main() {
  vec2 rawUv = uTileRect.xy + vUv * uTileRect.zw;
  vec2 uv = uTile == 1 ? fract(rawUv) : clamp(rawUv, 0.0, 1.0);

  // 1. Macro rolling earth swells
  float macroP = max(1.0, floor(2.0 / max(0.35, uLargeScale) + 0.5));
  // A seamless tile cannot hold swells larger than itself (period 1, reached at 1.4x). Above that,
  // fade the finer octaves so the ground keeps getting broader and smoother.
  float macroGain = 0.52 - 0.40 * clamp((uLargeScale - 1.4) / 1.6, 0.0, 1.0);
  float macroH = fbm2D(uv, macroP, 4, macroGain, uTile, uSeed + 101u);

  // 2. Medium terrain undulation (hummocks & shallow dips)
  float medP = max(2.0, floor(4.0 / max(0.35, uTerrainScale) + 0.5));
  float medH = fbm2D(uv, medP, 5, 0.54, uTile, uSeed + 257u);

  // 3. Fine micro bump & soil compaction
  float microH = fbm2D(uv, 24.0, 4, 0.55, uTile, uSeed + 409u);
  float compactFlat = mix(1.0, 0.34, uCompaction);

  float h = 0.52;
  h += (macroH - 0.5) * 0.44 * uLargeRelief;
  h += (medH - 0.5) * 0.34 * uTerrainRelief * compactFlat;
  h += (microH - 0.5) * 0.14 * uTerrainMicroBump * compactFlat;

  // 4. Soil strata / sedimentary ripples (periodic integer periods)
  if (uSoilStrata > 0.001) {
    vec2 sWarp = vec2(
      fbm2D(uv, 3.0, 3, 0.5, uTile, uSeed + 881u) - 0.5,
      fbm2D(uv, 3.0, 3, 0.5, uTile, uSeed + 919u) - 0.5
    ) * 0.14;
    float wave = sin((uv.x * 2.0 + uv.y * 4.0 + sWarp.x * 3.2 + sWarp.y * 2.4) * 6.2831853);
    float ridge = fbm2D(uv + sWarp, 6.0, 3, 0.5, uTile, uSeed + 953u);
    h += (wave * 0.035 + (ridge - 0.5) * 0.06) * uSoilStrata;
  }

  // 5. Trail / cart wheel ruts — 100% TOROIDAL seamless distance across X and Y
  float rutMask = 0.0;
  if (uTrailRuts > 0.001) {
    float meander = (fbm2DAniso(vec2(0.25, uv.y), vec2(2.0, 2.0), 3, 0.5, uTile, uSeed + 521u) - 0.5) * 0.14;
    float x = fract(uv.x + meander);
    float dL = abs(fract(x - 0.30 + 0.5) - 0.5);
    float dR = abs(fract(x - 0.70 + 0.5) - 0.5);
    float rut = smoothstep(0.11, 0.012, dL) + smoothstep(0.11, 0.012, dR);
    rut = clamp(rut, 0.0, 1.0);
    float shoulder =
      smoothstep(0.18, 0.105, dL) * (1.0 - smoothstep(0.105, 0.055, dL)) +
      smoothstep(0.18, 0.105, dR) * (1.0 - smoothstep(0.105, 0.055, dR));
    float treadBump = fbm2DAniso(vec2(x, uv.y), vec2(12.0, 24.0), 2, 0.5, uTile, uSeed + 563u);
    h -= rut * 0.21 * uTrailRuts;
    h += clamp(shoulder, 0.0, 1.0) * 0.075 * uTrailRuts;
    h += rut * (treadBump - 0.5) * 0.045 * uTrailRuts;
    rutMask = rut * uTrailRuts;
  }

  // 6. Water-carved erosion rills — 100% SEAMLESS anisotropic integer periods!
  if (uErosionRills > 0.001) {
    vec2 warp = vec2(
      fbm2D(uv, 3.0, 3, 0.5, uTile, uSeed + 613u) - 0.5,
      fbm2D(uv, 3.0, 3, 0.5, uTile, uSeed + 641u) - 0.5
    ) * 0.11;
    float r1 = ridgedFbm2DAniso(uv + warp, vec2(4.0, 2.0), 4, 0.52, uTile, uSeed + 677u);
    float r2 = ridgedFbm2DAniso(uv - warp * 0.65, vec2(8.0, 4.0), 3, 0.5, uTile, uSeed + 701u);
    float channel = smoothstep(0.56, 0.90, r1) * 0.72 + smoothstep(0.64, 0.93, r2) * 0.36;
    h -= channel * 0.15 * uErosionRills;
  }

  // 7. Voronoi dirt clods & chunky tilled aggregates (responsive to Stylized Clod Boldness)
  float clodMask = 0.0;
  if (uClodDensity > 0.001) {
    float styBold = uStyleMode == 2 ? mix(0.76, 1.48, clamp(uStylizedChunkiness, 0.0, 1.0)) : 1.0;
    float effClodScale = uClodScale * (uStyleMode == 2 ? mix(0.86, 1.32, clamp(uStylizedChunkiness, 0.0, 1.0)) : 1.0);
    float cp1 = max(4.0, floor(14.0 / max(0.35, effClodScale) + 0.5));
    float cp2 = cp1 * 2.0;
    vec2 cWarp = vec2(
      fbm2D(uv, 6.0, 2, 0.5, uTile, uSeed + 733u) - 0.5,
      fbm2D(uv, 6.0, 2, 0.5, uTile, uSeed + 751u) - 0.5
    ) * 0.025;
    vec4 v1 = voronoi2D(uv + cWarp, cp1, 0.92, uTile, uSeed + 769u);
    vec4 v2 = voronoi2D(uv - cWarp * 0.6, cp2, 0.92, uTile, uSeed + 797u);

    float mound1 = smoothstep(0.0, 0.42, v1.y) * smoothstep(0.88, 0.10, v1.x);
    float mound2 = smoothstep(0.0, 0.36, v2.y) * smoothstep(0.85, 0.12, v2.x);
    float clumpGate = smoothstep(0.75 - uClodDensity * 0.72, 0.95 - uClodDensity * 0.62, v1.z * 0.65 + medH * 0.35);
    float clodH = (mound1 * 0.70 + mound2 * 0.35) * clumpGate * uClodDensity;
    h += (clodH - 0.18 * uClodDensity) * 0.22 * uClodRelief * styBold * compactFlat;
    clodMask = clamp(clodH * (uStyleMode == 2 ? mix(0.85, 1.25, uStylizedChunkiness) : 1.0), 0.0, 1.0);
  }

  // 8. Desiccation / mud-drying Voronoi cracks
  float crackMask = 0.0;
  if (uCrackAmount > 0.001) {
    float kp1 = max(2.0, floor(6.0 / max(0.35, uCrackScale) + 0.5));
    float kp2 = kp1 * 2.0;
    vec2 kWarp = vec2(
      fbm2D(uv, 5.0, 3, 0.55, uTile, uSeed + 811u) - 0.5,
      fbm2D(uv, 5.0, 3, 0.55, uTile, uSeed + 827u) - 0.5
    ) * 0.045;
    vec4 kv1 = voronoi2D(uv + kWarp, kp1, 0.94, uTile, uSeed + 853u);
    vec4 kv2 = voronoi2D(uv + kWarp * 1.4, kp2, 0.94, uTile, uSeed + 863u);

    float w1 = mix(0.018, 0.078, uCrackAmount);
    float w2 = mix(0.012, 0.048, uCrackAmount);
    float c1 = 1.0 - smoothstep(w1 * 0.25, w1, kv1.y);
    float c2 = (1.0 - smoothstep(w2 * 0.25, w2, kv2.y)) * smoothstep(0.30, 0.75, uCrackAmount) * 0.62;
    float crackGate = smoothstep(0.12, 0.42, uCrackAmount + (fbm2D(uv, 3.0, 2, 0.5, uTile, uSeed + 877u) - 0.45) * 0.55);
    crackMask = clamp(max(c1, c2) * crackGate, 0.0, 1.0);

    float plateCurl = smoothstep(w1 * 0.8, w1 * 3.8, kv1.y) * (1.0 - smoothstep(w1 * 3.8, 0.42, kv1.y));
    h += plateCurl * 0.045 * uCrackDepth * crackGate;
    h -= crackMask * (0.28 + 0.16 * uCrackDepth) * uCrackDepth;
  }

  // 9. Moisture patch distribution
  float dampNoise = fbm2D(uv, 3.0, 4, 0.55, uTile, uSeed + 997u);
  float lowBias = clamp((0.55 - h) * 1.9, 0.0, 1.0);
  float moisture = clamp(
    uSoilMoisture * 0.72 +
    (dampNoise * 0.60 + lowBias * 0.55 + rutMask * 0.45 - 0.32) * uMoisturePatches,
    0.0,
    1.0
  );

  outTerrain = vec4(clamp(h, 0.0, 1.0), crackMask, moisture, clodMask);
}
`;

// ---------------------------------------------------------------------------
// Pass 1B: Cached Weather Noise LUT (512×512, exact parity with Grass engine!)
// Pre-bakes puddle basins (R, G) and snowdrifts / ice marbling (B, A) once per seed/tile.
// ---------------------------------------------------------------------------

const WEATHER_NOISE_FS = `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 outColor;

uniform uint uSeed;
uniform int uTile;

${GLSL_NOISE_LIB}

void main() {
  float basinA = fbm2D(vUv + vec2(0.19, 0.73), 4.0, 3, 0.5, uTile, uSeed + 3109u);
  float basinB = fbm2D(vUv + vec2(0.61, 0.29), 10.0, 2, 0.5, uTile, uSeed + 3313u);
  float drift = fbm2D(vUv + vec2(0.43, 0.11), 5.0, 3, 0.5, uTile, uSeed + 4127u);
  float fineDrift = fbm2D(vUv + vec2(0.11, 0.67), 16.0, 2, 0.5, uTile, uSeed + 4339u);
  outColor = vec4(basinA, basinB, drift, fineDrift);
}
`;

// ---------------------------------------------------------------------------
// Pass 2: Soil Base Color, Mineral Grit, Strata, Sparse Moss & Micro-Relief
// MRT0: vec4(soilRgb, soilAO)
// MRT1: vec4(finalHeight, roughness, crackMask, moisture)
// ---------------------------------------------------------------------------

const SOIL_BASE_FS = `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outMeta;

uniform sampler2D uTerrainTex;
uniform uint uSeed;
uniform int uTile;
uniform vec4 uTileRect;
uniform float uTexelSize;
uniform float uTexRes;

uniform int uSoilType;
uniform float uSoilBrightness;
uniform float uSoilWarmth;
uniform float uSoilGrit;
uniform float uSoilMoisture;
uniform float uSoilStrata;
uniform float uMineralSparkle;
uniform float uHumusMix;
uniform float uOchreMix;
uniform float uColorVar;
uniform float uSparseMoss;
uniform float uTerrainShadow;
uniform float uRootAO;
uniform float uCompaction;
uniform float uSunAngle;
uniform float uSunElevation;
uniform int uStyleMode;

${GLSL_NOISE_LIB}

void getSoilPalette(int st, out vec3 baseCol, out vec3 darkCol, out vec3 lightCol, out float baseRough) {
  if (st == 1) {
    // 1: Red Clay (rich terracotta iron-oxide clay)
    baseCol = vec3(0.56, 0.30, 0.18);
    darkCol = vec3(0.31, 0.14, 0.08);
    lightCol = vec3(0.72, 0.44, 0.27);
    baseRough = 0.76;
  } else if (st == 2) {
    // 2: Dry Silt (warm sunlit ochre-tan silt)
    baseCol = vec3(0.67, 0.56, 0.41);
    darkCol = vec3(0.45, 0.36, 0.25);
    lightCol = vec3(0.81, 0.71, 0.55);
    baseRough = 0.88;
  } else if (st == 3) {
    // 3: Gravel Path (warm sandy-stone gravel road)
    baseCol = vec3(0.52, 0.47, 0.40);
    darkCol = vec3(0.30, 0.26, 0.22);
    lightCol = vec3(0.69, 0.64, 0.55);
    baseRough = 0.90;
  } else if (st == 4) {
    // 4: Forest Humus (deep rich organic dark forest floor)
    baseCol = vec3(0.24, 0.17, 0.12);
    darkCol = vec3(0.10, 0.072, 0.050);
    lightCol = vec3(0.38, 0.28, 0.19);
    baseRough = 0.84;
  } else if (st == 5) {
    // 5: Muddy Earth (rich dark wet mud)
    baseCol = vec3(0.26, 0.20, 0.14);
    darkCol = vec3(0.11, 0.082, 0.056);
    lightCol = vec3(0.40, 0.31, 0.22);
    baseRough = 0.52;
  } else {
    // 0: Rich Loam (balanced warm topsoil)
    baseCol = vec3(0.40, 0.29, 0.19);
    darkCol = vec3(0.21, 0.14, 0.09);
    lightCol = vec3(0.56, 0.43, 0.29);
    baseRough = 0.84;
  }
}

void main() {
  vec2 rawUv = uTileRect.xy + vUv * uTileRect.zw;
  vec2 uv = uTile == 1 ? fract(rawUv) : clamp(rawUv, 0.0, 1.0);
  float res = max(256.0, uTexRes);
  float hiDetail = smoothstep(512.0, 2048.0, res);
  float ultraDetail = smoothstep(1536.0, 6144.0, res);

  vec4 terr = texture(uTerrainTex, vUv);
  float h = terr.r;
  float crack = terr.g;
  float moisture = terr.b;
  float clod = terr.a;

  // Compute terrain slope using sub-tile neighbors (safe inside padded chunks & wrapped full domain)
  float e = uTexelSize * 1.5;
  vec2 uvL = uTile == 1 && uTileRect.z >= 0.999 ? fract(vUv - vec2(e, 0.0)) : clamp(vUv - vec2(e, 0.0), 0.0, 1.0);
  vec2 uvR = uTile == 1 && uTileRect.z >= 0.999 ? fract(vUv + vec2(e, 0.0)) : clamp(vUv + vec2(e, 0.0), 0.0, 1.0);
  vec2 uvD = uTile == 1 && uTileRect.w >= 0.999 ? fract(vUv - vec2(0.0, e)) : clamp(vUv - vec2(0.0, e), 0.0, 1.0);
  vec2 uvU = uTile == 1 && uTileRect.w >= 0.999 ? fract(vUv + vec2(0.0, e)) : clamp(vUv + vec2(0.0, e), 0.0, 1.0);

  float hL = texture(uTerrainTex, uvL).r;
  float hR = texture(uTerrainTex, uvR).r;
  float hD = texture(uTerrainTex, uvD).r;
  float hU = texture(uTerrainTex, uvU).r;
  vec3 nrm = normalize(vec3((hL - hR) * 4.5, (hD - hU) * 4.5, 1.0));

  vec3 baseCol, darkCol, lightCol;
  float baseRough;
  getSoilPalette(uSoilType, baseCol, darkCol, lightCol, baseRough);

  float m1 = fbm2D(uv, 4.0, 4, 0.55, uTile, uSeed + 1103u);
  float m2 = fbm2D(uv, 12.0, 4, 0.56, uTile, uSeed + 1151u);

  // Resolution-scaled soil micro-silt & mineral grit up to native 8K (coherent with Grass GROUND_FS)
  float grit1 = gradNoise2D(uv, 64.0, uTile, uSeed + 1201u);
  float grit2 = gradNoise2D(uv, 128.0, uTile, uSeed + 1237u);
  float grit3 = gradNoise2D(uv, 384.0, uTile, uSeed + 1277u);
  float microSilt = hiDetail > 0.001
    ? fbm2D(uv + vec2(0.67, 0.37), 1024.0, 2, 0.5, uTile, uSeed + 1289u)
    : 0.5;
  float ultraSilt = ultraDetail > 0.001
    ? gradNoise2D(uv + vec2(0.13, 0.59), 2400.0, uTile, uSeed + 1297u)
    : 0.5;

  float microGrid = min(res, 8192.0);
  vec2 mCoord = floor(uv * microGrid);
  if (uTile == 1) mCoord = mod(mCoord, microGrid);
  float nativeSpeck = hash21(int(mCoord.x), int(mCoord.y), uSeed + 739u);

  float grain = grit1 * 0.42 + grit2 * 0.32 + grit3 * 0.26;
  grain = mix(grain, grain * 0.78 + microSilt * 0.22, hiDetail * 0.85);
  grain = mix(grain, grain * 0.84 + ultraSilt * 0.16, ultraDetail * 0.85);
  grain = mix(grain, nativeSpeck, (0.07 + 0.08 * hiDetail) * (0.35 + 0.65 * uSoilGrit));

  // Painterly & Stylized soften high-frequency noise into organic wash patches + gentle canvas tooth
  if (uStyleMode == 1 || uStyleMode == 2) {
    float washFreq = uStyleMode == 2 ? 8.0 : 10.0;
    float wash = fbm2D(uv + vec2(0.11, 0.27), washFreq, 3, 0.5, uTile, uSeed + 149u);
    float tooth = mix(grit2, microSilt, hiDetail * 0.6);
    grain = mix(wash, tooth, uStyleMode == 2 ? 0.18 : 0.30);
  }
  float fineGrit = grain - 0.5;

  vec3 col = mix(darkCol, lightCol, clamp(m1 * 0.55 + h * 0.45, 0.0, 1.0));
  col = mix(col, baseCol, 0.35);

  // Subtle strata banding
  if (uSoilStrata > 0.001) {
    float strataNoise = fbm2D(uv, 5.0, 3, 0.5, uTile, uSeed + 1301u);
    float band = sin((uv.x * 2.0 + uv.y * 4.0 + strataNoise * 1.4) * 6.2831853) * 0.5 + 0.5;
    col = mix(col, mix(darkCol, lightCol, band), uSoilStrata * 0.34);
  }

  // Humus & ochre pigment mixes
  vec3 humusCol = vec3(0.13, 0.095, 0.07);
  vec3 ochreCol = vec3(0.64, 0.42, 0.21);
  float humusMask = smoothstep(0.32, 0.78, m2) * uHumusMix;
  float ochreMask = smoothstep(0.35, 0.80, 1.0 - m2) * uOchreMix;
  col = mix(col, humusCol, humusMask * 0.65);
  col = mix(col, ochreCol, ochreMask * 0.55);

  // Soil warmth & brightness
  col.r *= (1.0 + uSoilWarmth * 0.22);
  col.g *= (1.0 + uSoilWarmth * 0.05);
  col.b *= (1.0 - uSoilWarmth * 0.20);
  col *= (0.45 + uSoilBrightness * 1.10);

  // Clod edge highlights & crevice shading
  col *= mix(0.88, 1.12, clod);

  // High-frequency sand/soil grit texture & crisp 8K micro-relief
  float gritStrength = uSoilGrit * mix(1.0, 0.55, uCompaction);
  float microRelief = uStyleMode == 0
    ? ((grit3 - 0.5) * 0.14 + (microSilt - 0.5) * 0.12 * hiDetail + (ultraSilt - 0.5) * 0.09 * ultraDetail) * (0.4 + gritStrength * 0.9)
    : 0.0;
  col *= (1.0 + fineGrit * 0.52 * gritStrength + microRelief);
  float microHeight = clamp(h + fineGrit * 0.048 * gritStrength + microRelief * 0.04, 0.0, 1.0);

  // Mineral quartz/mica micro-sparkles (resolves crisply up to 8K)
  float sparkle = 0.0;
  if (uMineralSparkle > 0.001) {
    float sp = gradNoise2D(uv, 192.0, uTile, uSeed + 1361u);
    float sp2 = gradNoise2D(uv, mix(320.0, 960.0, hiDetail), uTile, uSeed + 1399u);
    sparkle = smoothstep(0.84, 0.955, sp * 0.52 + sp2 * 0.48) * uMineralSparkle;
    if (nativeSpeck > 0.985 && hiDetail > 0.25) sparkle = max(sparkle, uMineralSparkle * 0.72 * hiDetail);
    col = mix(col, vec3(0.92, 0.89, 0.82), sparkle * 0.44);
  }

  // Color variation patchiness
  float varN = fbm2D(uv, 6.0, 3, 0.5, uTile, uSeed + 1433u);
  col *= mix(1.0, 0.82 + varN * 0.36, uColorVar);

  // Sparse moss creeping in damp crevices & low valleys
  float mossMask = 0.0;
  if (uSparseMoss > 0.001) {
    float mn1 = fbm2D(uv, 5.0, 4, 0.58, uTile, uSeed + 1481u);
    float mn2 = fbm2D(uv, 24.0, 3, 0.60, uTile, uSeed + 1511u);
    float dampBias = clamp(moisture * 0.55 + (0.58 - h) * 0.75 + 0.18, 0.0, 1.0);
    float thresh = mix(0.86, 0.24, uSparseMoss);
    mossMask = smoothstep(thresh, thresh + 0.16, mn1 * 0.65 + dampBias * 0.35) * smoothstep(0.28, 0.72, mn2);
    vec3 mossDark = vec3(0.14, 0.22, 0.08);
    vec3 mossBright = vec3(0.32, 0.44, 0.14);
    vec3 mossCol = mix(mossDark, mossBright, clamp(mn2 * 0.8 + clod * 0.3, 0.0, 1.0));
    col = mix(col, mossCol, mossMask * 0.88);
    microHeight = clamp(microHeight + mossMask * 0.025, 0.0, 1.0);
  }

  // Moisture darkening (wet soil absorbs light -> richer, darker, smoother)
  float effMoisture = clamp(max(moisture, uSoilMoisture * 0.85), 0.0, 1.0);
  col *= mix(1.0, 0.46, effMoisture * 0.82);

  // Deep desiccation crack interiors
  col *= mix(1.0, 0.14, crack);

  // Directional terrain slope lighting
  float az = radians(uSunAngle);
  float el = radians(clamp(uSunElevation, 6.0, 88.0));
  vec3 sunDir = normalize(vec3(cos(az) * cos(el), sin(az) * cos(el), sin(el)));
  float ndl = dot(nrm, sunDir);
  float slopeLit = mix(1.0, clamp(0.68 + ndl * 0.55, 0.42, 1.24), uTerrainShadow);
  col *= slopeLit;

  // Ambient occlusion (cracks, low troughs & clod pockets)
  float ao = 1.0;
  ao *= mix(1.0, 0.22, crack);
  ao *= mix(1.0, clamp(0.62 + h * 0.55, 0.48, 1.0), uRootAO * 0.72);
  ao = clamp(ao, 0.12, 1.0);
  col *= mix(1.0, ao, 0.42);

  // Painterly & Stylized ground temperature shift (cool shadow crevices, matching Grass GROUND_FS)
  if (uStyleMode == 1 || uStyleMode == 2) {
    float coolShadow = clamp(1.0 - slopeLit * mix(1.0, ao, 0.5), 0.0, 0.65);
    col.r -= coolShadow * (uStyleMode == 2 ? 0.026 : 0.022);
    col.g += coolShadow * (uStyleMode == 2 ? 0.012 : 0.0);
    col.b += coolShadow * (uStyleMode == 2 ? 0.048 : 0.036);
  }

  // Roughness (dry soil rough, wet mud glossy, mineral glint low rough)
  float rough = baseRough;
  rough += fineGrit * 0.14 * gritStrength;
  rough = mix(rough, 0.92, mossMask * 0.7);
  rough = mix(rough, 0.74, uCompaction * 0.45);
  rough = mix(rough, 0.18, effMoisture * 0.82);
  rough = mix(rough, 0.12, sparkle * 0.7);
  rough = clamp(rough, 0.08, 0.98);

  outColor = vec4(clamp(col, 0.0, 1.0), ao);
  outMeta = vec4(microHeight, rough, crack, effMoisture);
}
`;

// ---------------------------------------------------------------------------
// Pass 3 & 4: Grounded Embedded Stones, Gravel & Cobbles
// Pass 0 -> writes to fboContactAO (tight crevice AO + displaced mud rim + short hugging shadow)
// Pass 1 -> reads uGroundTex & uGroundHeightTex -> renders realistic mineral rock embedded IN mud!
// ---------------------------------------------------------------------------

const STONES_VS = `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uTerrainFullTex;
uniform uint uSeed;
uniform int uTile;
uniform vec4 uTileRect;

uniform int uTotalInstances;
uniform int uRockStartIdx;
uniform float uPebbleScale;
uniform float uRockScale;
uniform float uStoneEmbed;
uniform float uDepthSlices;
uniform float uStylizedChunkiness;
uniform int uStyleMode;
uniform float uSunAngle;
uniform float uSunElevation;
uniform float uShadowLength;
uniform int uPassMode; // 0 = mud collar & contact AO, 1 = embedded stone body

out vec2 vLocal;
out vec2 vScreenUv;
out float vSeed;
out float vVar1;
out float vVar2;
out float vIsRock;
out float vEmbed;
out float vAngle;
out float vSize;

${GLSL_NOISE_LIB}

void main() {
  int wrapCopies = (uTile == 1) ? 9 : 1;
  int inst = gl_InstanceID / wrapCopies;
  int copyIdx = gl_InstanceID % wrapCopies;

  if (inst >= uTotalInstances) {
    gl_Position = vec4(-2.0, -2.0, 0.0, 1.0);
    return;
  }

  uint h0 = hashU32(uint(inst) * 1664525u + uSeed * 1013904223u + 31337u);
  uint h1 = hashU32(h0 ^ 0x9e3779b9u);
  uint h2 = hashU32(h1 ^ 0x85ebca6bu);
  uint h3 = hashU32(h2 ^ 0xc2b2ae35u);

  float rx = float(h0 & 0xffffu) / 65536.0;
  float ry = float((h0 >> 16u) & 0xffffu) / 65536.0;
  float rSize = float(h1 & 0xffffu) / 65536.0;
  float rAng = float((h1 >> 16u) & 0xffffu) / 65536.0;
  float rVar1 = float(h2 & 0xffffu) / 65536.0;
  float rVar2 = float((h2 >> 16u) & 0xffffu) / 65536.0;
  float rAspect = 0.64 + (float(h3 & 0xffffu) / 65536.0) * 0.56;
  float rEmbedJitter = float((h3 >> 16u) & 0xffffu) / 65536.0;

  bool isRock = inst >= uRockStartIdx;
  float styScale = uStyleMode == 2 ? mix(0.84, 1.38, clamp(uStylizedChunkiness, 0.0, 1.0)) : 1.0;
  float baseRadius;
  if (isRock) {
    // Realistic cobbles & half-buried fieldstones (power-law biased toward medium stones)
    float t = pow(rSize, 1.55);
    baseRadius = mix(0.014, 0.044, t) * uRockScale * styScale;
  } else {
    // Rich hierarchy: abundant fine grit & gravel + occasional chunky pebbles
    float t = pow(rSize, 2.25);
    baseRadius = mix(0.0026, 0.0135, t) * uPebbleScale * styScale;
  }

  vec2 basePos = vec2(rx, ry);
  int ox = (uTile == 1) ? ((copyIdx % 3) - 1) : 0;
  int oy = (uTile == 1) ? ((copyIdx / 3) - 1) : 0;
  vec2 worldPos = basePos + vec2(float(ox), float(oy));

  // Sample full-domain terrain consistently across ALL wrap copies and ALL 8K chunks!
  vec2 terrUv = uTile == 1 ? fract(worldPos) : clamp(worldPos, 0.0, 1.0);
  vec4 terr = texture(uTerrainFullTex, terrUv);
  float crack = terr.g;
  float moisture = terr.b;

  // Stratify stone burial across uDepthSlices layers (surface scatter -> deeply embedded subsoil cobbles)
  float slices = max(1.0, floor(uDepthSlices + 0.5));
  float sliceIdx = floor(rEmbedJitter * slices);
  float sliceFrac = slices > 1.0 ? (sliceIdx / (slices - 1.0)) : 0.5;
  float sliceSpread = mix(0.18, 0.62, clamp((slices - 1.0) / 5.0, 0.0, 1.0));
  float embed = clamp(
    uStoneEmbed * (0.76 + (sliceFrac - 0.5) * sliceSpread * 1.4) + (1.0 - sliceFrac) * sliceSpread * 0.28 + moisture * 0.14 + crack * 0.16,
    0.08,
    0.92
  );

  // Quick frustum cull against current uTileRect (with generous margin for collar/shadow)
  float pad = baseRadius * (uPassMode == 0 ? 2.4 : 1.55);
  vec2 rectMin = uTileRect.xy - vec2(pad);
  vec2 rectMax = uTileRect.xy + uTileRect.zw + vec2(pad);
  if (worldPos.x < rectMin.x || worldPos.x > rectMax.x || worldPos.y < rectMin.y || worldPos.y > rectMax.y) {
    gl_Position = vec4(-2.0, -2.0, 0.0, 1.0);
    return;
  }

  const vec2 quad[6] = vec2[6](
    vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
    vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0)
  );
  vec2 corner = quad[gl_VertexID];
  float ang = rAng * 6.28318530718;
  float ca = cos(ang);
  float sa = sin(ang);

  // Quad extent: Pass 0 covers mud-collar rim + tight sun-side shadow; Pass 1 covers rock + soil-skirt margin
  float quadScale = (uPassMode == 0) ? 1.55 : 1.18;
  vec2 scaled = vec2(corner.x * baseRadius * rAspect * quadScale, corner.y * baseRadius * quadScale);
  vec2 rotated = vec2(scaled.x * ca - scaled.y * sa, scaled.x * sa + scaled.y * ca);

  vec2 centerPos = worldPos;
  if (uPassMode == 0) {
    // Subtle sun-side shift proportional to stone protrusion above mud (NEVER detached!)
    float az = radians(uSunAngle);
    float el = radians(clamp(uSunElevation, 12.0, 86.0));
    float protrude = (1.0 - embed) * (isRock ? 0.52 : 0.32);
    float sLen = baseRadius * protrude * uShadowLength * clamp(0.65 / max(0.32, tan(el)), 0.15, 0.85);
    centerPos -= vec2(cos(az), sin(az)) * (sLen * 0.45);
  }

  vec2 finalWorld = centerPos + rotated;
  vec2 uvInTile = (finalWorld - uTileRect.xy) / uTileRect.zw;

  vLocal = corner * quadScale;
  vScreenUv = uvInTile;
  vSeed = float(h0 & 0x3fffu);
  vVar1 = rVar1;
  vVar2 = rVar2;
  vIsRock = isRock ? 1.0 : 0.0;
  vEmbed = embed;
  vAngle = ang;
  vSize = baseRadius;

  gl_Position = vec4(uvInTile * 2.0 - 1.0, 0.0, 1.0);
}
`;

const STONES_FS = `#version 300 es
precision highp float;
precision highp int;

in vec2 vLocal;
in vec2 vScreenUv;
in float vSeed;
in float vVar1;
in float vVar2;
in float vIsRock;
in float vEmbed;
in float vAngle;
in float vSize;

layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outMeta;

uniform sampler2D uGroundTex;
uniform sampler2D uGroundHeightTex;
uniform float uStoneAngularity;
uniform float uStoneColorVar;
uniform float uSunAngle;
uniform float uSunElevation;
uniform float uShadowOpacity;
uniform float uShadowLength;
uniform float uWetness;
uniform float uSoilMoisture;
uniform int uPassMode;
uniform int uStyleMode;

${GLSL_NOISE_LIB}

// Computes smooth organic rock radial distance + Voronoi cleavage facet info
void evalRockShape(vec2 p, uint rSeed, float angularity, float isRock, out float radDist, out float facetHeight, out float facetEdge, out vec2 facetGrad) {
  float a = atan(p.y, p.x);
  float r = length(p);

  // Multi-harmonic natural asymmetry (no mechanical regular polygons!)
  float ph1 = float(rSeed & 255u) * 0.02454;
  float ph2 = float((rSeed >> 8u) & 255u) * 0.02454;
  float ph3 = float((rSeed >> 16u) & 255u) * 0.02454;

  float asym = 1.0
    + 0.13 * cos(a * 2.0 + ph1)
    + 0.09 * cos(a * 3.0 + ph2)
    + 0.055 * cos(a * 5.0 + ph3)
    + 0.03 * cos(a * 7.0 + ph1 * 1.7);

  // Domain-warped continuous contour roughness
  float contourN = localFbm2D(p * 2.4 + vec2(ph1, ph2), 3, rSeed + 19u) - 0.5;

  // Angular cleavage planes using local Voronoi cells
  vec3 vor = localVoronoi2D(p * mix(1.65, 2.55, isRock) + vec2(ph2 * 0.7, ph3 * 0.7), rSeed + 53u);
  float angShape = mix(1.0, 0.88 + 0.24 * smoothstep(0.0, 0.55, vor.y), angularity * mix(0.55, 1.0, isRock));
  float rockRadius = asym * angShape + contourN * mix(0.11, 0.22, angularity);
  radDist = r / max(0.32, rockRadius);

  // Facet heightfield & approximate gradient for crisp broken-rock planes
  float eps = 0.04;
  vec3 vorX = localVoronoi2D((p + vec2(eps, 0.0)) * mix(1.65, 2.55, isRock) + vec2(ph2 * 0.7, ph3 * 0.7), rSeed + 53u);
  vec3 vorY = localVoronoi2D((p + vec2(0.0, eps)) * mix(1.65, 2.55, isRock) + vec2(ph2 * 0.7, ph3 * 0.7), rSeed + 53u);
  facetEdge = smoothstep(0.0, 0.28, vor.y);
  facetHeight = mix(0.5, 0.35 + 0.65 * facetEdge, angularity);
  facetGrad = vec2(vorX.y - vor.y, vorY.y - vor.y) / eps;
}

void main() {
  uint rSeed = hashU32(uint(vSeed * 7.0) + 911u);
  float radDist, facetHeight, facetEdge;
  vec2 facetGrad;
  evalRockShape(vLocal, rSeed, uStoneAngularity, vIsRock, radDist, facetHeight, facetEdge, facetGrad);

  // -------------------------------------------------------------------------
  // PASS 0: Grounded Mud Collar Rim + Tight Contact Crevice AO + Grazing Shadow
  // Writes into fboContactAO (R=AO mult, G=mud rim height, B=mud rim strength, A=cast shadow)
  // -------------------------------------------------------------------------
  if (uPassMode == 0) {
    if (radDist > 1.48) discard;

    // 1. Tight contact AO right where the rock enters the mud (0-gap, no floating halo!)
    float contactBand = exp(-max(0.0, radDist - 0.88) * 7.2) * smoothstep(1.42, 0.85, radDist);
    float contactAO = mix(1.0, 0.38, contactBand * mix(0.68, 0.95, vIsRock));

    // 2. Subtle raised displaced mud/soil collar rim right around embedded rock perimeter
    float rimRing = smoothstep(0.84, 1.03, radDist) * (1.0 - smoothstep(1.03, 1.36, radDist));
    float rimNoise = localFbm2D(vLocal * 3.8 + vec2(vVar1 * 9.0, vVar2 * 9.0), 3, rSeed + 107u);
    float rimStrength = rimRing * (0.45 + 0.55 * rimNoise) * mix(0.32, 0.85, vEmbed) * mix(0.65, 1.0, vIsRock);

    // 3. Short grounded grazing cast shadow (only on sun-opposite side, scaled by protrusion!)
    float az = radians(uSunAngle);
    float ca = cos(-vAngle);
    float sa = sin(-vAngle);
    vec2 sunWorld = vec2(cos(az), sin(az));
    vec2 sunLocal = vec2(sunWorld.x * ca - sunWorld.y * sa, sunWorld.x * sa + sunWorld.y * ca);
    float shadowSide = smoothstep(-0.15, 0.65, dot(normalize(vLocal + vec2(1e-4)), -sunLocal));
    float protrude = (1.0 - vEmbed) * mix(0.38, 0.90, vIsRock);
    float castShad = shadowSide * smoothstep(1.42, 0.88, radDist) * protrude * uShadowOpacity * 0.55 * clamp(uShadowLength, 0.35, 1.6);

    float totalDark = clamp((1.0 - contactAO) + castShad * 0.72, 0.0, 0.78);
    // Blending uses MAX on RGB/A via additive-safe encoding: encode darkness in R, rim in G/B
    outColor = vec4(totalDark, rimStrength * 0.55, rimStrength, castShad);
    outMeta = vec4(0.0);
    return;
  }

  // -------------------------------------------------------------------------
  // PASS 1: Realistic Mineral Stone Physically Embedded INTO the Mud / Soil
  // -------------------------------------------------------------------------
  if (radDist > 1.08) discard;

  // Read live underlying soil color, height, roughness, crack & moisture at this pixel!
  vec2 gUv = clamp(vScreenUv, 0.0, 1.0);
  vec4 gColTex = texture(uGroundTex, gUv);
  vec4 gMetaTex = texture(uGroundHeightTex, gUv);
  vec3 soilRgb = gColTex.rgb;
  float soilH = gMetaTex.r;
  float soilRough = gMetaTex.g;
  float soilCrack = gMetaTex.b;
  float soilMoist = max(gMetaTex.a, max(uSoilMoisture * 0.7, uWetness * 0.85));

  // Continuous multi-octave micro-grain & stratification (ZERO blocky floor() noise!)
  vec2 rockCoord = vLocal * mix(3.4, 5.2, vIsRock) + vec2(vVar1 * 23.0, vVar2 * 19.0);
  float grainCoarse = localFbm2D(rockCoord, 4, rSeed + 211u);
  float grainFine = localFbm2D(rockCoord * 3.8, 3, rSeed + 257u);
  float strataLine = sin((rockCoord.x * 1.4 + rockCoord.y * 0.6 + grainCoarse * 2.2) * 3.8) * 0.5 + 0.5;
  float quartzVein = smoothstep(0.84, 0.96, 1.0 - abs(localFbm2D(rockCoord * 1.9 + vec2(4.1, 1.7), 3, rSeed + 307u) * 2.0 - 1.0));

  // 3D Rock dome elevation (0 at perimeter -> 1 at crest)
  float domeBase = sqrt(max(0.0, 1.0 - min(1.0, radDist * radDist)));
  float rockProfile = domeBase * mix(0.82, 1.08, facetHeight) + (grainCoarse - 0.5) * 0.14;
  rockProfile = clamp(rockProfile, 0.0, 1.0);

  // Organic mud-embedment line: mud creeps unevenly up the flanks of the stone!
  float mudNoise = localFbm2D(vLocal * 4.2 + vec2(vVar2 * 11.0, vVar1 * 13.0), 3, rSeed + 359u);
  float mudCreepHeight = mix(0.16, 0.62, vEmbed) * (0.68 + 0.62 * mudNoise) + soilMoist * 0.08;

  // Smooth physical emergence alpha: outer skirt transitions softly out of the mud!
  float outerAA = 1.0 - smoothstep(0.92, 1.05, radDist);
  float buryMask = smoothstep(mudCreepHeight - 0.22, mudCreepHeight + 0.12, rockProfile);
  float mudCoat = (1.0 - buryMask);

  // Natural geological rock archetypes (sandstone, granite, dark slate/basalt, weathered fieldstone)
  vec3 mineralBase;
  vec3 mineralAccent;
  float mineralRough;
  if (vVar1 < 0.26) {
    // Warm river sandstone / ochre limestone
    mineralBase = vec3(0.50, 0.43, 0.34);
    mineralAccent = vec3(0.36, 0.29, 0.22);
    mineralRough = 0.80;
  } else if (vVar1 < 0.54) {
    // Cool speckled granite / gneiss
    mineralBase = vec3(0.47, 0.46, 0.44);
    mineralAccent = vec3(0.28, 0.27, 0.26);
    mineralRough = 0.72;
  } else if (vVar1 < 0.78) {
    // Dark slate / basalt / river shale
    mineralBase = vec3(0.30, 0.31, 0.32);
    mineralAccent = vec3(0.18, 0.19, 0.20);
    mineralRough = 0.66;
  } else {
    // Weathered iron-stained fieldstone
    mineralBase = vec3(0.45, 0.38, 0.31);
    mineralAccent = vec3(0.32, 0.24, 0.18);
    mineralRough = 0.78;
  }

  // Blend stone palette gently toward soil undertones so rocks belong to the local geology
  vec3 soilTint = mix(vec3(0.42, 0.35, 0.28), soilRgb * 1.45, 0.55);
  vec3 rockCol = mix(mineralAccent, mineralBase, clamp(grainCoarse * 0.65 + strataLine * 0.35, 0.0, 1.0));
  rockCol = mix(rockCol, soilTint, mix(0.42, 0.14, uStoneColorVar));

  // Fine mineral flecks & quartz veins
  rockCol *= (0.86 + grainFine * 0.28);
  rockCol = mix(rockCol, mineralBase * 1.38 + vec3(0.12), quartzVein * 0.34 * vIsRock);

  // Subtle lichen/dust highlights on dry protruding crests
  float crestDust = smoothstep(0.58, 0.94, rockProfile) * (1.0 - soilMoist * 0.85) * 0.16;
  rockCol = mix(rockCol, rockCol * 1.18 + vec3(0.06, 0.055, 0.045), crestDust);

  // Compute 3D surface normal (rotated back into world space) for crisp sunlight & facet catching
  vec2 domeSlope = vLocal / max(0.22, sqrt(max(0.05, 1.0 - min(0.95, radDist * radDist))));
  vec2 totalSlope = domeSlope * 1.25 + facetGrad * (0.55 * uStoneAngularity) + vec2(grainCoarse - 0.5, grainFine - 0.5) * 0.45;
  float ca = cos(vAngle);
  float sa = sin(vAngle);
  vec2 worldSlope = vec2(totalSlope.x * ca - totalSlope.y * sa, totalSlope.x * sa + totalSlope.y * ca);
  vec3 rockN = normalize(vec3(-worldSlope.x, -worldSlope.y, 1.65));

  float az = radians(uSunAngle);
  float el = radians(clamp(uSunElevation, 8.0, 88.0));
  vec3 sunDir = normalize(vec3(cos(az) * cos(el), sin(az) * cos(el), sin(el)));
  float ndl = max(0.0, dot(rockN, sunDir));

  // Sharp beveled facet edge highlight + grounded bounce light from soil underneath
  float bevelPop = (1.0 - facetEdge) * uStoneAngularity * 0.12 * smoothstep(0.25, 0.7, rockProfile);
  vec3 litRock = rockCol * (0.46 + ndl * 0.72 + bevelPop) + soilRgb * (0.14 * (1.0 - ndl));

  // Capillary wetness wicking up from damp mud onto the lower flanks of the rock
  float wickMask = smoothstep(0.72, 0.15, rockProfile) * soilMoist;
  float rockWet = clamp(max(uWetness * 0.85, wickMask), 0.0, 1.0);
  litRock *= mix(1.0, 0.54, rockWet * 0.82);

  // Specular glint on wet stones or quartz facets
  vec3 halfVec = normalize(sunDir + vec3(0.0, 0.0, 1.0));
  float specPow = mix(18.0, 64.0, rockWet);
  float spec = pow(max(0.0, dot(rockN, halfVec)), specPow) * mix(0.04, 0.34, rockWet);
  litRock += vec3(spec);

  // TRUE MUD EMBEDMENT: blend clinging soil/mud into the stone's buried lower skirt & crevices!
  float creviceMud = (1.0 - facetEdge) * 0.35 * vEmbed + smoothstep(0.55, 0.88, mudNoise) * 0.25 * vEmbed;
  float mudSpatter = clamp(mudCoat * 0.92 + creviceMud * (1.0 - rockProfile * 0.65), 0.0, 1.0);
  // Darken the clinging mud meniscus slightly for tight wet/crevice realism
  vec3 clingingMud = soilRgb * mix(0.84, 0.66, clamp(mudCoat * 1.1 + soilMoist * 0.4, 0.0, 1.0));
  vec3 finalCol = mix(litRock, clingingMud, mudSpatter);

  // Subtle dark crevice AO right at the mud-meets-rock seam
  float seamAO = mix(0.74, 1.0, smoothstep(0.05, 0.42, buryMask));
  finalCol *= seamAO;

  // Height & Roughness unified with surrounding soil!
  float protrudeH = rockProfile * (1.0 - vEmbed * 0.62) * mix(0.11, 0.28, vIsRock);
  float finalH = clamp(soilH + protrudeH * buryMask + (1.0 - buryMask) * 0.012 * outerAA, 0.0, 1.0);
  float finalRough = mix(mix(mineralRough, 0.18, rockWet * 0.85), soilRough, mudSpatter);
  float finalAO = clamp(mix(0.45, 0.98, buryMask) * (1.0 - soilCrack * 0.25), 0.25, 1.0);

  if (uStyleMode == 2) {
    finalCol = mix(finalCol, floor(finalCol * 5.0 + 0.5) / 5.0, 0.22);
  }

  // Soft grounded opacity: dissolves seamlessly into surrounding soil at perimeter!
  float alpha = outerAA * smoothstep(0.0, 0.26, rockProfile + 0.16 * (1.0 - vEmbed));
  if (alpha < 0.015) discard;

  outColor = vec4(clamp(finalCol, 0.0, 1.0), alpha);
  outMeta = vec4(finalH, clamp(finalRough, 0.08, 0.98), finalAO, alpha);
}
`;

// ---------------------------------------------------------------------------
// Pass 5: Embedded Twigs/Roots, Multi-Species Fallen Leaves & Rooted Grass Shoots
// Pass 0 -> writes tight grounded contact AO into fboContactAO
// Pass 1 -> reads uGroundTex & uGroundHeightTex -> renders realistic embedded debris!
// ---------------------------------------------------------------------------

const DEBRIS_VS = `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D uTerrainFullTex;
uniform uint uSeed;
uniform int uTile;
uniform vec4 uTileRect;

uniform int uTotalInstances;
uniform int uLeafStartIdx;
uniform int uSproutStartIdx;
uniform float uDebrisScale;
uniform float uDebrisClustering;
uniform float uSunAngle;
uniform float uSunElevation;
uniform float uShadowLength;
uniform int uPassMode; // 0 = contact AO, 1 = debris body
uniform int uAnimActive;
uniform float uAnimPhase;
uniform float uAnimDebrisSway;

out vec2 vLocal;
out vec2 vScreenUv;
out float vSeed;
out float vVar1;
out float vVar2;
out float vKind; // 0 = twig/root, 1 = leaf, 2 = grass/weed sprout
out float vAngle;

${GLSL_NOISE_LIB}

void main() {
  int wrapCopies = (uTile == 1) ? 9 : 1;
  int inst = gl_InstanceID / wrapCopies;
  int copyIdx = gl_InstanceID % wrapCopies;

  if (inst >= uTotalInstances) {
    gl_Position = vec4(-2.0, -2.0, 0.0, 1.0);
    return;
  }

  uint h0 = hashU32(uint(inst) * 2246822519u + uSeed * 3266489917u + 7717u);
  uint h1 = hashU32(h0 ^ 0x6c8e9cf5u);
  uint h2 = hashU32(h1 ^ 0x1b873593u);

  float rx = float(h0 & 0xffffu) / 65536.0;
  float ry = float((h0 >> 16u) & 0xffffu) / 65536.0;
  float rSize = float(h1 & 0xffffu) / 65536.0;
  float rAng = float((h1 >> 16u) & 0xffffu) / 65536.0;
  float rVar1 = float(h2 & 0xffffu) / 65536.0;
  float rVar2 = float((h2 >> 16u) & 0xffffu) / 65536.0;

  // Natural debris clustering in pockets/crevices
  vec2 basePos = vec2(rx, ry);
  if (uDebrisClustering > 0.01) {
    vec2 clusterAnchor = floor(basePos * 5.0) / 5.0 + hash22(int(basePos.x * 5.0), int(basePos.y * 5.0), uSeed + 4129u) * 0.2;
    basePos = fract(mix(basePos, clusterAnchor, uDebrisClustering * 0.62));
  }

  int kind = 0;
  if (inst >= uSproutStartIdx) kind = 2;
  else if (inst >= uLeafStartIdx) kind = 1;

  vec2 sizeXY;
  if (kind == 0) {
    // Twigs & exposed roots (varied length & slenderness)
    float len = mix(0.022, 0.068, pow(rSize, 1.25)) * uDebrisScale;
    sizeXY = vec2(len, len * mix(0.24, 0.36, rVar2));
  } else if (kind == 1) {
    // Realistic forest fallen leaves
    float s = mix(0.010, 0.026, pow(rSize, 1.35)) * uDebrisScale;
    sizeXY = vec2(s * mix(1.05, 1.45, rVar2), s * mix(0.75, 1.05, rVar1));
  } else {
    // Rooted sparse grass / weed tuft
    float s = mix(0.014, 0.032, rSize) * uDebrisScale;
    sizeXY = vec2(s, s);
  }

  int ox = (uTile == 1) ? ((copyIdx % 3) - 1) : 0;
  int oy = (uTile == 1) ? ((copyIdx / 3) - 1) : 0;
  vec2 worldPos = basePos + vec2(float(ox), float(oy));

  float pad = max(sizeXY.x, sizeXY.y) * 2.0;
  if (
    worldPos.x < uTileRect.x - pad ||
    worldPos.x > uTileRect.x + uTileRect.z + pad ||
    worldPos.y < uTileRect.y - pad ||
    worldPos.y > uTileRect.y + uTileRect.w + pad
  ) {
    gl_Position = vec4(-2.0, -2.0, 0.0, 1.0);
    return;
  }

  // Gentle seamless loop sway on leaves & sprouts during animation
  float swayAng = 0.0;
  vec2 swayShift = vec2(0.0);
  if (uAnimActive == 1 && uAnimDebrisSway > 0.001 && kind != 0) {
    float phase = uAnimPhase * 6.28318530718 + rVar1 * 6.2831853;
    swayAng = sin(phase) * 0.14 * uAnimDebrisSway * (kind == 2 ? 1.35 : 0.65);
    swayShift = vec2(cos(phase), sin(phase)) * (0.0022 * uAnimDebrisSway * (kind == 2 ? 1.2 : 0.45));
  }

  const vec2 quad[6] = vec2[6](
    vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
    vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0)
  );
  vec2 corner = quad[gl_VertexID];
  float ang = rAng * 6.28318530718 + swayAng;
  float ca = cos(ang);
  float sa = sin(ang);

  float qExpand = (uPassMode == 0) ? 1.22 : 1.0;
  vec2 scaled = corner * sizeXY * qExpand;
  vec2 rotated = vec2(scaled.x * ca - scaled.y * sa, scaled.x * sa + scaled.y * ca);

  vec2 centerPos = worldPos + swayShift;
  if (uPassMode == 0) {
    float az = radians(uSunAngle);
    float el = radians(clamp(uSunElevation, 12.0, 86.0));
    float lift = (kind == 2) ? 0.36 : (kind == 0 ? 0.22 : 0.12);
    float sLen = max(sizeXY.x, sizeXY.y) * lift * uShadowLength * clamp(0.55 / max(0.35, tan(el)), 0.12, 0.65);
    centerPos -= vec2(cos(az), sin(az)) * sLen;
  }

  vec2 finalWorld = centerPos + rotated;
  vec2 uvInTile = (finalWorld - uTileRect.xy) / uTileRect.zw;

  vLocal = corner * qExpand;
  vScreenUv = uvInTile;
  vSeed = float(h0 & 0x3fffu);
  vVar1 = rVar1;
  vVar2 = rVar2;
  vKind = float(kind);
  vAngle = ang;

  gl_Position = vec4(uvInTile * 2.0 - 1.0, 0.0, 1.0);
}
`;

const DEBRIS_FS = `#version 300 es
precision highp float;
precision highp int;

in vec2 vLocal;
in vec2 vScreenUv;
in float vSeed;
in float vVar1;
in float vVar2;
in float vKind;
in float vAngle;

layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outMeta;

uniform sampler2D uGroundTex;
uniform sampler2D uGroundHeightTex;
uniform float uDebrisShadow;
uniform float uSunAngle;
uniform float uSunElevation;
uniform float uWetness;
uniform float uSoilMoisture;
uniform int uPassMode;

${GLSL_NOISE_LIB}

// Distance from point p to quadratic curve / line segment a..b
float sdSegment(vec2 p, vec2 a, vec2 b, out float segT) {
  vec2 pa = p - a;
  vec2 ba = b - a;
  segT = clamp(dot(pa, ba) / max(1e-5, dot(ba, ba)), 0.0, 1.0);
  return length(pa - ba * segT);
}

void main() {
  uint dSeed = hashU32(uint(vSeed * 13.0) + 2713u);
  vec2 gUv = clamp(vScreenUv, 0.0, 1.0);
  vec4 gColTex = texture(uGroundTex, gUv);
  vec4 gMetaTex = texture(uGroundHeightTex, gUv);
  vec3 soilRgb = gColTex.rgb;
  float soilH = gMetaTex.r;
  float soilRough = gMetaTex.g;
  float soilMoist = max(gMetaTex.a, max(uSoilMoisture * 0.7, uWetness * 0.85));

  float az = radians(uSunAngle);
  float el = radians(clamp(uSunElevation, 8.0, 88.0));
  vec3 sunDir = normalize(vec3(cos(az) * cos(el), sin(az) * cos(el), sin(el)));
  float ca = cos(vAngle);
  float sa = sin(vAngle);

  float alpha = 0.0;
  vec3 col = vec3(0.0);
  float heightAdd = 0.0;
  float rough = 0.82;
  float mudCover = 0.0;

  // =========================================================================
  // KIND 0: GNARLED BARK TWIGS & EXPOSED ROOTS SNAKING THROUGH THE MUD
  // =========================================================================
  if (vKind < 0.5) {
    float x = vLocal.x;
    float bendA = (vVar1 - 0.5) * 0.42;
    float bendB = (vVar2 - 0.5) * 0.28;
    float centerY = sin(x * 2.8 + vVar1 * 4.0) * bendA + (x * x - 0.35) * bendB;
    float endTaper = mix(1.0, 0.52, (x + 1.0) * 0.5);
    float knot = 0.05 * exp(-pow((x - (vVar2 - 0.5) * 0.9) * 7.0, 2.0));
    float barkEdgeNoise = (localNoise2D(vec2(x * 8.0, vVar1 * 17.0), dSeed + 13u) - 0.5) * 0.05;
    float mainThick = (0.145 * endTaper + knot + barkEdgeNoise) * smoothstep(0.96, 0.82, abs(x));

    float dMain = abs(vLocal.y - centerY) / max(0.015, mainThick);
    float signedSide = (vLocal.y - centerY) / max(0.015, mainThick);

    // Optional organic forked side twig
    float forkMask = 0.0;
    float forkSigned = 0.0;
    if (vVar1 > 0.35) {
      float fx = (vVar2 - 0.5) * 0.55;
      float fy = sin(fx * 2.8 + vVar1 * 4.0) * bendA + (fx * fx - 0.35) * bendB;
      float dirSign = (vVar1 > 0.68) ? 1.0 : -1.0;
      vec2 fStart = vec2(fx, fy);
      vec2 fEnd = fStart + vec2(0.36, dirSign * 0.52);
      float fT;
      float df = sdSegment(vLocal, fStart, fEnd, fT);
      float fThick = mix(mainThick * 0.72, 0.025, fT);
      forkMask = 1.0 - smoothstep(fThick * 0.75, fThick * 1.15, df);
      forkSigned = clamp(df / max(0.01, fThick), 0.0, 1.0);
    }

    float mainMask = (1.0 - smoothstep(0.74, 1.06, dMain)) * smoothstep(0.95, 0.84, abs(x));
    float bodyMask = max(mainMask, forkMask);
    if (bodyMask < 0.015) discard;

    // Roots & twigs physically dip into the mud near their ends (and arched dips)
    float dipNoise = localFbm2D(vLocal * 4.5 + vec2(vVar1 * 11.0, vVar2 * 7.0), 3, dSeed + 41u);
    float endBury = smoothstep(0.45, 0.92, abs(x));
    float isRoot = step(0.58, vVar2);
    float archDip = isRoot * smoothstep(0.25, 0.82, abs(x));
    mudCover = clamp(endBury * 0.78 + archDip * 0.45 + (dipNoise - 0.35) * 0.42 + soilMoist * 0.22, 0.0, 0.92);

    if (uPassMode == 0) {
      float aoDark = bodyMask * (1.0 - mudCover * 0.65) * 0.58 * uDebrisShadow;
      float mudRim = smoothstep(0.65, 1.05, dMain) * (1.0 - smoothstep(1.05, 1.38, dMain)) * 0.35;
      outColor = vec4(aoDark, mudRim * 0.3, mudRim, aoDark * 0.65);
      outMeta = vec4(0.0);
      return;
    }

    // Cylindrical 3D cross-section normal + longitudinal fibrous bark striations
    float cylT = clamp(signedSide, -1.0, 1.0);
    float cylZ = sqrt(max(0.05, 1.0 - cylT * cylT));
    float barkRidge = localFbm2D(vec2(x * 16.0, signedSide * 2.8) + vec2(vVar1 * 9.0, 0.0), 3, dSeed + 79u);
    float barkCrack = smoothstep(0.32, 0.68, barkRidge);

    vec2 nLocal = vec2((barkRidge - 0.5) * 0.35, cylT * 1.15);
    vec2 nWorld = vec2(nLocal.x * ca - nLocal.y * sa, nLocal.x * sa + nLocal.y * ca);
    vec3 barkN = normalize(vec3(nWorld.x, nWorld.y, cylZ + 0.35));
    float ndl = max(0.0, dot(barkN, sunDir));

    // Weathered grey-brown & damp dark-umber bark tones
    vec3 barkDark = mix(vec3(0.16, 0.11, 0.075), vec3(0.14, 0.125, 0.105), vVar1);
    vec3 barkLight = mix(vec3(0.36, 0.26, 0.18), vec3(0.42, 0.38, 0.32), vVar1);
    vec3 barkCol = mix(barkDark, barkLight, barkCrack * 0.8 + 0.1);
    barkCol *= (0.48 + ndl * 0.72);
    barkCol *= mix(1.0, 0.58, soilMoist * 0.78);

    // Clinging mud smears where twig/root dives into soil!
    vec3 clingingMud = soilRgb * mix(0.84, 0.68, soilMoist);
    col = mix(barkCol, clingingMud, clamp(mudCover * 0.86, 0.0, 0.92));

    alpha = bodyMask * smoothstep(0.98, 0.72, endBury * 0.65 + (1.0 - bodyMask));
    heightAdd = cylZ * (1.0 - mudCover * 0.75) * 0.085;
    rough = mix(mix(0.88, 0.38, soilMoist * 0.7), soilRough, mudCover * 0.8);
  }
  // =========================================================================
  // KIND 1: MULTI-SPECIES FALLEN FOREST LEAVES PRESSED INTO THE MUD
  // =========================================================================
  else if (vKind < 1.5) {
    vec2 p = vLocal;
    // Subtle natural blade curve
    p.y += (p.x * p.x - 0.35) * (vVar2 - 0.5) * 0.24;

    // Petiole stem at base (-0.92..-0.65)
    float stemMask = smoothstep(-0.92, -0.84, p.x) * (1.0 - smoothstep(-0.68, -0.58, p.x)) * (1.0 - smoothstep(0.032, 0.068, abs(p.y)));

    // Normalized coordinate along leaf blade t in [0..1]
    float t = clamp((p.x + 0.68) / 1.54, 0.0, 1.0);
    float bladeWidth = sin(pow(t, 0.78) * 3.14159265) * mix(0.64, 0.86, vVar2);

    // 3 Botanical species outlines: Oak lobed / Birch serrated / Willow slender
    if (vVar1 < 0.36) {
      // Oak-like lobed leaf
      float lobes = 0.78 + 0.26 * sin(t * 15.7 - 0.8);
      bladeWidth *= lobes;
    } else if (vVar1 < 0.72) {
      // Birch/Beech ovate leaf with fine serration teeth
      float teeth = 0.93 + 0.075 * sin(t * 42.0);
      bladeWidth *= teeth * (1.0 - 0.18 * t);
    } else {
      // Elongated willow / woodland leaf
      bladeWidth *= 0.58;
    }

    // Natural decay notches & tattered margin nibble
    float decayN = localFbm2D(p * 5.2 + vec2(vVar1 * 17.0, vVar2 * 13.0), 3, dSeed + 101u);
    bladeWidth *= (0.86 + 0.24 * decayN);

    float inBladeX = smoothstep(-0.68, -0.60, p.x) * (1.0 - smoothstep(0.80, 0.88, p.x));
    float normY = abs(p.y) / max(0.015, bladeWidth);
    float bladeMask = inBladeX * (1.0 - smoothstep(0.84, 1.03, normY));
    // Tattered decay hole occasional
    float hole = smoothstep(0.83, 0.91, localFbm2D(p * 6.5 + vec2(3.1, 7.4), 2, dSeed + 149u)) * step(0.62, vVar2);
    bladeMask *= (1.0 - hole * 0.9);

    float leafMask = max(bladeMask, stemMask);
    if (leafMask < 0.015) discard;

    // 3D cupping/curling profile (edges curl slightly or press down into damp soil)
    float curl = (normY * normY) * mix(0.35, -0.18, soilMoist);
    float leafLift = clamp(0.35 + curl + (decayN - 0.5) * 0.25, 0.05, 0.95);

    // Mud-pressed edges & clinging soil smudges!
    float mudSmudgeN = localFbm2D(p * 4.4 + vec2(vVar2 * 19.0, vVar1 * 5.0), 3, dSeed + 197u);
    float edgePress = smoothstep(0.55, 1.0, normY) * 0.45 + smoothstep(0.55, 0.95, abs(t - 0.5) * 2.0) * 0.35;
    mudCover = clamp(edgePress * (0.45 + soilMoist * 0.55) + smoothstep(0.56, 0.82, mudSmudgeN) * (0.42 + soilMoist * 0.40), 0.0, 0.88);

    if (uPassMode == 0) {
      float aoDark = leafMask * mix(0.46, 0.24, soilMoist) * uDebrisShadow;
      outColor = vec4(aoDark, 0.0, 0.0, aoDark * 0.55);
      outMeta = vec4(0.0);
      return;
    }

    // Realistic branching pinnate venation (midrib + curved secondary lateral veins)
    float midrib = 1.0 - smoothstep(0.018, 0.055, abs(p.y));
    float veinCoord = t * 11.5 - abs(p.y) * 5.5;
    float latVein = pow(max(0.0, 1.0 - abs(fract(veinCoord) - 0.5) * 2.0), 6.0) * (1.0 - smoothstep(0.65, 0.96, normY));
    float veinMask = clamp(midrib * 0.9 + latVein * 0.55, 0.0, 1.0);

    // Rich natural decomposing forest leaf palette (no cartoonish flat orange!)
    vec3 palA = vec3(0.34, 0.22, 0.11); // rich damp umber-chestnut
    vec3 palB = vec3(0.46, 0.31, 0.14); // weathered autumn ochre
    vec3 palC = vec3(0.38, 0.27, 0.16); // dry tan beech leaf
    vec3 palD = vec3(0.28, 0.25, 0.13); // decaying olive-brown leaf
    vec3 leafCol = vVar1 < 0.33
      ? mix(palA, palB, vVar2)
      : (vVar1 < 0.66 ? mix(palB, palC, vVar2) : mix(palC, palD, vVar2));

    // Mottled fungal/decomposition speckles & darker edges
    float mottle = localFbm2D(p * 8.0 + vec2(vVar1 * 21.0, 2.3), 3, dSeed + 239u);
    leafCol *= mix(0.70, 1.18, mottle);
    leafCol = mix(leafCol, leafCol * 0.68, smoothstep(0.62, 0.98, normY) * 0.55);
    leafCol = mix(leafCol, leafCol * 0.78 + vec3(0.05, 0.04, 0.02), veinMask * 0.55);

    // 3D cupped leaf normal + directional shading
    vec2 leafSlope = vec2((t - 0.5) * 0.45, sign(p.y) * normY * 0.75 + (mottle - 0.5) * 0.35);
    vec2 nWorld = vec2(leafSlope.x * ca - leafSlope.y * sa, leafSlope.x * sa + leafSlope.y * ca);
    vec3 leafN = normalize(vec3(-nWorld.x, -nWorld.y, 1.65));
    float ndl = max(0.0, dot(leafN, sunDir));
    leafCol *= (0.56 + ndl * 0.64);

    // Wet leaves darken strongly and pick up glossy damp sheen
    leafCol *= mix(1.0, 0.52, soilMoist * 0.85);
    vec3 halfVec = normalize(sunDir + vec3(0.0, 0.0, 1.0));
    float wetSpec = pow(max(0.0, dot(leafN, halfVec)), 36.0) * soilMoist * 0.24;
    leafCol += vec3(wetSpec);

    // Blend clinging mud smudges directly over pressed portions of the leaf!
    vec3 clingingMud = soilRgb * mix(0.86, 0.70, soilMoist);
    col = mix(leafCol, clingingMud, mudCover * 0.78);

    alpha = leafMask * mix(0.96, 0.72, mudCover * 0.5);
    heightAdd = leafLift * (1.0 - mudCover * 0.7) * 0.032;
    rough = mix(mix(0.76, 0.24, soilMoist * 0.82), soilRough, mudCover * 0.7);
  }
  // =========================================================================
  // KIND 2: ROOTED SPARSE GRASS & WEED SHOOTS EMERGING FROM SOIL POCKET
  // =========================================================================
  else {
    // 6 individually arched tapering grass shoots radiating from a dark soil root pocket
    float bestBlade = 0.0;
    float bestT = 0.0;
    float bestCrease = 0.0;
    vec2 bestDir = vec2(0.0, 1.0);

    for (int b = 0; b < 6; b++) {
      float fb = float(b);
      uint bHash = hashU32(dSeed + uint(b) * 193u);
      float baseAng = (fb / 6.0) * 6.2831853 + (float(bHash & 255u) / 255.0 - 0.5) * 0.72;
      float bladeLen = mix(0.54, 0.96, float((bHash >> 8u) & 255u) / 255.0);
      float curve = (float((bHash >> 16u) & 255u) / 255.0 - 0.5) * 0.42;

      float cb = cos(-baseAng);
      float sb = sin(-baseAng);
      vec2 bp = vec2(vLocal.x * cb - vLocal.y * sb, vLocal.x * sb + vLocal.y * cb);

      float t = clamp(bp.x / max(0.2, bladeLen), 0.0, 1.0);
      float yBend = bp.y - curve * t * t;
      float halfW = mix(0.072, 0.008, pow(t, 0.85)) * smoothstep(0.0, 0.10, t) * (1.0 - smoothstep(0.92, 1.0, t));
      float inX = step(0.0, bp.x) * step(bp.x, bladeLen);
      float mask = inX * (1.0 - smoothstep(halfW * 0.55, halfW * 1.15, abs(yBend)));

      if (mask > bestBlade) {
        bestBlade = mask;
        bestT = t;
        bestCrease = clamp(abs(yBend) / max(0.005, halfW), 0.0, 1.0);
        bestDir = vec2(cos(baseAng), sin(baseAng));
      }
    }

    // Dark soil root pocket right at the center where stems pierce the mud
    float rootSocket = 1.0 - smoothstep(0.04, 0.24, length(vLocal));

    if (uPassMode == 0) {
      float aoDark = max(bestBlade * 0.44, rootSocket * 0.55) * uDebrisShadow;
      outColor = vec4(aoDark, rootSocket * 0.18, rootSocket * 0.35, bestBlade * 0.32 * uDebrisShadow);
      outMeta = vec4(0.0);
      return;
    }

    if (bestBlade < 0.02) discard;

    // Realistic earthy-root -> fresh olive/meadow green -> sun-warmed blade tip gradient
    vec3 rootCol = mix(soilRgb * 0.62, vec3(0.16, 0.22, 0.08), 0.55);
    vec3 midCol = mix(vec3(0.20, 0.33, 0.10), vec3(0.29, 0.41, 0.13), vVar1);
    vec3 tipCol = mix(vec3(0.36, 0.48, 0.16), vec3(0.48, 0.46, 0.19), vVar2);

    vec3 bladeCol = mix(rootCol, midCol, smoothstep(0.0, 0.45, bestT));
    bladeCol = mix(bladeCol, tipCol, smoothstep(0.45, 0.96, bestT));
    // V-fold central crease shading
    bladeCol *= mix(1.12, 0.82, bestCrease);

    vec2 bWorld = vec2(bestDir.x * ca - bestDir.y * sa, bestDir.x * sa + bestDir.y * ca);
    vec3 bN = normalize(vec3(bWorld.x * 0.55, bWorld.y * 0.55, 0.85));
    float ndl = max(0.0, dot(bN, sunDir));
    bladeCol *= (0.58 + ndl * 0.56);
    bladeCol *= mix(1.0, 0.68, soilMoist * 0.65);

    // Smooth root emergence out of soil
    col = mix(soilRgb * 0.72, bladeCol, smoothstep(0.04, 0.22, bestT));
    alpha = bestBlade;
    heightAdd = smoothstep(0.0, 0.85, bestT) * 0.095;
    rough = mix(0.64, 0.28, soilMoist * 0.7);
  }

  float finalH = clamp(soilH + heightAdd, 0.0, 1.0);
  float finalAO = clamp(mix(0.48, 0.96, 1.0 - mudCover * 0.4), 0.28, 1.0);
  outColor = vec4(clamp(col, 0.0, 1.0), alpha);
  outMeta = vec4(finalH, clamp(rough, 0.08, 0.98), finalAO, alpha);
}
`;

// ---------------------------------------------------------------------------
// Pass 6: Unified Grass-Coherent Composite, Weather (Cached LUT Puddles, Ice,
// Ripples, Dew Micro-Domes, Frost/Snow & Prismatic Glitter), Full 5-Brush
// Painterly Oil, Full 5-Look Stylized Cel & Unified PBR Map Outputs
// ---------------------------------------------------------------------------

const COMPOSITE_FS = `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 outColor;

uniform sampler2D uGroundTex;
uniform sampler2D uGroundHeightTex;
uniform sampler2D uContactAoTex;
uniform sampler2D uStonesTex;
uniform sampler2D uStonesMetaTex;
uniform sampler2D uDebrisTex;
uniform sampler2D uDebrisMetaTex;
uniform sampler2D uWeatherNoiseTex;
uniform sampler2D uTerrainFullTex;

uniform uint uSeed;
uniform int uTile;
uniform vec4 uTileRect;
uniform float uTexelSize;
uniform float uTexRes;

// 0=albedo, 1=normal, 2=height, 3=roughness, 4=ao, 5=orm, 6=height16
uniform int uChannelMode;
uniform int uStyleMode; // 0=raw, 1=painterly, 2=stylized

// Color, terrain & lighting
uniform float uHueShift;
uniform float uSaturation;
uniform float uBrightness;
uniform float uCreviceContrast;
uniform float uTipClamp;
uniform float uTipSpecular;
uniform float uSunAngle;
uniform float uSunElevation;
uniform float uReliefAmt;
uniform float uMacroShade;
uniform float uRootAO;
uniform float uSoilMoisture;

// Weather (exact parity with Grass engine)
uniform float uWetness;
uniform float uRainPuddles;
uniform float uPuddleRipples;
uniform float uDewDrops;
uniform float uFrostSnow;

// Animation
uniform int uAnimActive;
uniform float uAnimPhase;
uniform float uAnimDustDrift;
uniform float uAnimDustDir;
uniform float uAnimCloudDrift;
uniform float uAnimRippleLoop;

// Painterly (all 5 brush types + all 5 paint styles)
uniform int uOilBrushType;
uniform int uOilPaintStyle;
uniform float uOilBrushScale;
uniform float uOilBlend;
uniform float uOilWetness;
uniform float uOilSmudge;
uniform float uOilImpasto;
uniform float uOilToneSteps;
uniform float uOilColorJitter;

// Stylized (all 5 art directions)
uniform int uStylizedLook;
uniform float uStylizedBands;
uniform float uStylizedBandSoftness;
uniform float uStylizedOutline;
uniform float uStylizedHueShift;
uniform float uStylizedSimplify;
uniform float uStylizedRimPop;

${GLSL_NOISE_LIB}

vec2 safeUv(vec2 uv) {
  if (uTile == 1 && uTileRect.z >= 0.999 && uTileRect.w >= 0.999) {
    return fract(uv);
  }
  return clamp(uv, 0.0, 1.0);
}

vec2 wrapWeatherUv(vec2 p) {
  return uTile == 1 ? fract(p) : clamp(p, 0.0, 1.0);
}

// Smooth RGB hue-rotation matrix (exact Grass formula — zero HSV discontinuity banding)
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

vec2 evalTerrainNormalXY(vec2 wrappedWorld) {
  const float e = 1.0 / 512.0;
  float hL = texture(uTerrainFullTex, wrapWeatherUv(wrappedWorld - vec2(e, 0.0))).r;
  float hR = texture(uTerrainFullTex, wrapWeatherUv(wrappedWorld + vec2(e, 0.0))).r;
  float hD = texture(uTerrainFullTex, wrapWeatherUv(wrappedWorld - vec2(0.0, e))).r;
  float hU = texture(uTerrainFullTex, wrapWeatherUv(wrappedWorld + vec2(0.0, e))).r;
  vec3 n = normalize(vec3((hL - hR) * 3.8, (hD - hU) * 3.8, 1.0));
  return n.xy;
}

struct DrySurface {
  float terrR;       // full-domain terrain height (0..1)
  float dryGroundH;  // baseline terrain ground elevation
  float gndMicro;    // soil micro-grit + clod elevation
  float canopyH;     // protruding stones, mud rim & debris elevation above soil
  float canopyLum;   // exposed ridge/stone/debris cue for hoarfrost rime & dew
  float canopyAlpha; // exposed surface feature coverage
  float rawHeight;   // unified dry height (soil + collar + stones + debris)
  float rough;       // dry base roughness
  float ao;          // dry base AO
  float clodMask;    // terrain clod prominence
};

struct WeatherField {
  float puddleMask;    // 0..1 open standing water covering submerged surface
  float wetRim;        // 0..1 capillary dampness around shorelines + global wetness
  float waterDepth;    // 0..1 normalized water column depth over submerged surface
  float waterPlaneH;   // globally level standing water height
  float solidSurfaceH; // physical height of soil + stones + debris relative to water table
  float rippleHeight;  // physical ripple & wavelet height offset on liquid water (0 when frozen)
  float iceMask;       // 0..1 frozen ice sheet over puddle water (freezes from shallow margins inward)
  float iceFrost;      // 0..1 cloudy trapped-frost marbling inside frozen ice
  float wetFreeze;     // 0..1 freezing transition of surface wetness & dew into icy rime
  float frostMask;     // 0..1 combined hoarfrost + snow blanket coverage
  float snowBlanket;   // 0..1 deep snow blanket (smooths normals & raises height)
  float frostSparkle;  // 0..1 dynamic micro-facet crystalline ice/snow glint
  float sparkleHue;    // 0..1 per-crystal prismatic tint variation
  float dewMask;       // 0..1 morning dew droplet bead
  vec2  dewGrad;       // micro-dome normal tilt for dew droplet
  vec2  rippleGrad;    // radial raindrop ripple + gentle breeze wave gradient on liquid puddles
  float rippleGlint;   // sunlit crest highlight on liquid puddle ripples
};

DrySurface evalDrySurface(vec2 sUv, vec2 wrappedWorld) {
  DrySurface ds;
  vec4 terr = texture(uTerrainFullTex, wrappedWorld);
  vec4 gCol = texture(uGroundTex, sUv);
  vec4 gMeta = texture(uGroundHeightTex, sUv);
  vec4 cAo = texture(uContactAoTex, sUv);
  vec4 sCol = texture(uStonesTex, sUv);
  vec4 sMeta = texture(uStonesMetaTex, sUv);
  vec4 dCol = texture(uDebrisTex, sUv);
  vec4 dMeta = texture(uDebrisMetaTex, sUv);

  ds.terrR = terr.r;
  ds.clodMask = terr.a;

  float h = clamp(gMeta.r + cAo.g * 0.075, 0.0, 1.0);
  float rough = gMeta.g;
  float contactDark = clamp(cAo.r, 0.0, 0.80);
  float ao = gCol.a * (1.0 - contactDark * 0.72);

  float objH = 0.0;
  float objLum = 0.0;
  float objAlpha = 0.0;

  float sa = clamp(sCol.a, 0.0, 1.0);
  if (sa > 0.004) {
    vec3 sRgb = clamp(sCol.rgb / max(0.004, sa), 0.0, 1.0);
    float smA = max(0.004, sMeta.a);
    float sH = clamp(sMeta.r / smA, 0.0, 1.0);
    float sR = clamp(sMeta.g / smA, 0.06, 0.98);
    float sAO = clamp(sMeta.b / smA, 0.2, 1.0);
    float lift = max(0.0, sH - gMeta.r);
    objH = mix(objH, max(objH, lift * 1.45 + 0.05), sa);
    objLum = max(objLum, dot(sRgb, vec3(0.299, 0.587, 0.114)) * sa);
    objAlpha = max(objAlpha, sa);
    h = mix(h, max(h, sH), sa);
    rough = mix(rough, sR, sa);
    ao = mix(ao, min(ao * 1.15, sAO), sa * 0.85);
  }

  float da = clamp(dCol.a, 0.0, 1.0);
  if (da > 0.004) {
    vec3 dRgb = clamp(dCol.rgb / max(0.004, da), 0.0, 1.0);
    float dmA = max(0.004, dMeta.a);
    float dH = clamp(dMeta.r / dmA, 0.0, 1.0);
    float dR = clamp(dMeta.g / dmA, 0.06, 0.98);
    float dAO = clamp(dMeta.b / dmA, 0.2, 1.0);
    float lift = max(0.0, dH - gMeta.r);
    objH = mix(objH, max(objH, lift * 1.65 + 0.06), da);
    objLum = max(objLum, dot(dRgb, vec3(0.299, 0.587, 0.114)) * da);
    objAlpha = max(objAlpha, da);
    h = mix(h, max(h, dH), da);
    rough = mix(rough, dR, da);
    ao = mix(ao, dAO, da * 0.75);
  }

  // Calibrate heights on the exact same elevation scale as Grass DrySurface so puddles & snow align!
  float gndLum = dot(gCol.rgb, vec3(0.299, 0.587, 0.114));
  float terrWeight = clamp(0.32 + uReliefAmt * 0.68, 0.32, 1.0);
  ds.dryGroundH = mix(0.20, h * 0.64 + 0.03, terrWeight);
  ds.gndMicro = gndLum * 0.10 + ds.clodMask * 0.05;
  ds.canopyH = clamp(objH, 0.0, 0.42);
  // Exposed clod crests + protruding stones/debris catch hoarfrost rime & morning dew beads
  float crestExposure = smoothstep(0.42, 0.78, h) * 0.48 + ds.clodMask * 0.26;
  ds.canopyLum = clamp(max(objLum * 1.15, gndLum * 0.72 + crestExposure * 0.44), 0.0, 1.0);
  ds.canopyAlpha = clamp(max(objAlpha, smoothstep(0.46, 0.76, h) * 0.62 + ds.clodMask * 0.42), 0.0, 1.0);
  ds.rawHeight = clamp(h, 0.0, 1.0);
  ds.rough = clamp(rough, 0.06, 0.98);
  ds.ao = clamp(ao, 0.08, 1.0);
  return ds;
}

// Lightweight height/mask weather evaluator (ZERO 3x3 loops — exact parity with Grass!)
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
    ? texture(uWeatherNoiseTex, wrappedWorld)
    : vec4(0.5);

  // 1. Rain Puddles: globally level water plane in terrain basins with physical stone/clod emergence
  //    + progressive freezing from shallow margins inward as Frost & Snow increases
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
    float featureWick = inBasin * (1.0 - smoothstep(0.0, 0.14, -submergence));
    wf.wetRim = clamp(max(uWetness, max(shoreCapillary, featureWick) * (0.68 + uRainPuddles * 0.32)), 0.0, 1.0);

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

  // 2. Frost & Snow: Stage 1 hoarfrost rime on upper crests/stones -> Stage 2 sculpted snow blanket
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

// Tile-seamless periodic cellular raindrop ripples on standing water (exact Grass algorithm)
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
      vec2 wCell = uTile == 1 ? mod(cell, GRID) : abs(cell);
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
      if (uAnimActive == 1 && uAnimRippleLoop > 0.005) {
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

// Tile-seamless periodic morning dew micro-dome droplets beaded on exposed stones/clods/debris
vec3 evalDewBead(vec2 worldUv, float surfaceMask) {
  if (uDewDrops <= 0.005 || surfaceMask < 0.08) return vec3(0.0);
  float grid = uStyleMode == 1 ? 26.0 : (uStyleMode == 2 ? 32.0 : 48.0);
  vec2 gp = worldUv * grid;
  vec2 cell = floor(gp);
  vec2 wCell = uTile == 1 ? mod(cell, grid) : abs(cell);
  uint h0 = pcgHash(uint(wCell.x) * 374761393u + uint(wCell.y) * 668265263u + (uSeed + 6199u) * 2246822519u);
  uint h1 = pcgHash(h0 + 13u);
  uint h2 = pcgHash(h0 + 37u);
  uint h3 = pcgHash(h0 + 71u);

  float spawnProb = uDewDrops * 0.58 * surfaceMask;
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

// Dynamic 2-layer prismatic micro-facet ice/snow crystal glitter (exact Grass algorithm!)
vec2 evalDynamicSnowGlitter(vec2 wrappedWorld, float coverMask, vec2 sunDirXY) {
  if (coverMask <= 0.01) return vec2(0.0);
  vec2 sunN = normalize(sunDirXY + vec2(0.0001));
  vec3 sunV = normalize(vec3(sunN, 0.62));
  float animRad = uAnimActive == 1 ? (uAnimPhase * 6.2831853) : 0.0;

  float totalGlint = 0.0;
  float hueAcc = 0.5;

  // Layer 1: Primary sunlit crystal facets
  const float gridA = 148.0;
  vec2 cellA = floor(wrappedWorld * gridA);
  if (uTile == 1) cellA = mod(cellA, gridA);
  uint hA0 = pcgHash(uint(cellA.x) * 374761393u + uint(cellA.y) * 668265263u + (uSeed + 4517u) * 2246822519u);
  if (hashToFloat(hA0) > 0.64) {
    float ang = hashToFloat(pcgHash(hA0 + 17u)) * 6.2831853;
    float tilt = 0.14 + hashToFloat(pcgHash(hA0 + 37u)) * 0.68;
    float cPhase = hashToFloat(pcgHash(hA0 + 61u)) * 6.2831853;
    float prism = hashToFloat(pcgHash(hA0 + 89u));
    vec3 facetN = normalize(vec3(cos(ang) * tilt, sin(ang) * tilt, 1.0));
    vec2 driftH = uAnimActive == 1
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
    if (uTile == 1) cellB = mod(cellB, gridB);
    uint hB0 = pcgHash(uint(cellB.x) * 668265263u + uint(cellB.y) * 374761393u + (uSeed + 5107u) * 2246822519u);
    if (hashToFloat(hB0) > 0.68) {
      float ang = hashToFloat(pcgHash(hB0 + 19u)) * 6.2831853;
      float tilt = 0.12 + hashToFloat(pcgHash(hB0 + 43u)) * 0.74;
      float cPhase = hashToFloat(pcgHash(hB0 + 73u)) * 6.2831853;
      float prism = hashToFloat(pcgHash(hB0 + 97u));
      vec3 facetN = normalize(vec3(cos(ang) * tilt, sin(ang) * tilt, 1.0));
      vec2 driftH = uAnimActive == 1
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

WeatherField evalWeatherFull(vec2 wrappedWorld, DrySurface ds, vec2 sunDirXY) {
  WeatherField wf = evalWeatherHeightOnly(wrappedWorld, ds);
  if (uWetness <= 0.002 && uRainPuddles <= 0.002 && uDewDrops <= 0.002 && uFrostSnow <= 0.002) {
    return wf;
  }

  // Liquid raindrop ripples & gentle capillary breeze wavelets (zero when frozen)
  float liquidFrac = clamp(1.0 - wf.iceMask, 0.0, 1.0);
  if (wf.puddleMask > 0.005 && liquidFrac > 0.01 && uPuddleRipples > 0.005) {
    vec4 rip = evalRainRipples(wrappedWorld);
    float wavePhase = uAnimActive == 1 ? (uAnimPhase * 6.2831853) : 0.0;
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

  // Morning dew micro-dome beads on exposed clods, stones & debris
  if (uDewDrops > 0.002 && wf.puddleMask < 0.35) {
    float upperSurface = smoothstep(0.10, 0.40, ds.canopyLum) * smoothstep(0.18, 0.68, ds.canopyAlpha);
    vec3 dew = evalDewBead(wrappedWorld, upperSurface);
    float dryOfPuddle = 1.0 - smoothstep(0.05, 0.35, wf.puddleMask);
    wf.dewMask = dew.z * dryOfPuddle;
    wf.dewGrad = dew.xy * dryOfPuddle;
  }

  // Dynamic micro-facet crystal glitter across snow, hoarfrost & frosted ice sheets
  if (uFrostSnow > 0.002) {
    float glitterCover = clamp(max(wf.frostMask, wf.iceMask * (0.35 + wf.iceFrost * 0.45)), 0.0, 1.0);
    vec2 sp = evalDynamicSnowGlitter(wrappedWorld, glitterCover, sunDirXY);
    wf.frostSparkle = sp.x;
    wf.sparkleHue = sp.y;
  }

  return wf;
}

// Dry base dirt compositor (graded BEFORE Macro Shade, Art Style & Weather — matches Grass order!)
vec3 composeBasePixel(vec2 uv, mat3 hueMat, bool hasHue) {
  vec2 suv = safeUv(uv);
  vec2 worldUv = wrapWeatherUv(uTileRect.xy + suv * uTileRect.zw);

  vec4 gCol = texture(uGroundTex, suv);
  vec4 gMeta = texture(uGroundHeightTex, suv);
  vec4 cAo = texture(uContactAoTex, suv);
  vec4 sCol = texture(uStonesTex, suv);
  vec4 sMeta = texture(uStonesMetaTex, suv);
  vec4 dCol = texture(uDebrisTex, suv);
  vec4 dMeta = texture(uDebrisMetaTex, suv);

  vec3 col = gCol.rgb;
  float h = clamp(gMeta.r + cAo.g * 0.075, 0.0, 1.0);
  float contactDark = clamp(cAo.r, 0.0, 0.80);
  float mudRimStr = clamp(cAo.b, 0.0, 1.0);
  float ao = gCol.a * (1.0 - contactDark * 0.72);

  // Grounded mud collar rim & tight contact AO on soil
  col *= mix(1.0, 0.88, mudRimStr * 0.45);
  col *= (1.0 - contactDark * 0.62);

  // Embedded stones & pebbles
  float sa = clamp(sCol.a, 0.0, 1.0);
  if (sa > 0.004) {
    vec3 sRgb = clamp(sCol.rgb / max(0.004, sa), 0.0, 1.0);
    float smA = max(0.004, sMeta.a);
    float sH = clamp(sMeta.r / smA, 0.0, 1.0);
    float sAO = clamp(sMeta.b / smA, 0.2, 1.0);
    col = mix(col, sRgb, sa);
    h = mix(h, max(h, sH), sa);
    ao = mix(ao, min(ao * 1.15, sAO), sa * 0.85);
  }

  // Embedded twigs, roots, fallen leaves & sparse grass shoots
  float da = clamp(dCol.a, 0.0, 1.0);
  if (da > 0.004) {
    vec3 dRgb = clamp(dCol.rgb / max(0.004, da), 0.0, 1.0);
    float dmA = max(0.004, dMeta.a);
    float dH = clamp(dMeta.r / dmA, 0.0, 1.0);
    float dAO = clamp(dMeta.b / dmA, 0.2, 1.0);
    col = mix(col, dRgb, da);
    h = mix(h, max(h, dH), da);
    ao = mix(ao, dAO, da * 0.75);
  }

  // Animated wind-blown dust veil (periodic)
  if (uAnimActive == 1 && uAnimDustDrift > 0.001) {
    float dirRad = radians(uAnimDustDir);
    vec2 windDir = vec2(cos(dirRad), sin(dirRad));
    vec2 stepVec = uTile == 1 ? vec2(floor(windDir.x + 0.5), floor(windDir.y + 0.5)) : windDir;
    if (uTile == 1 && dot(stepVec, stepVec) < 0.5) {
      stepVec = abs(windDir.x) >= abs(windDir.y)
        ? vec2(windDir.x >= 0.0 ? 1.0 : -1.0, 0.0)
        : vec2(0.0, windDir.y >= 0.0 ? 1.0 : -1.0);
    }
    vec2 dustUv = wrapWeatherUv(worldUv - stepVec * uAnimPhase);
    float d1 = fbm2DAniso(dustUv, vec2(6.0, 12.0), 3, 0.55, uTile, uSeed + 3109u);
    float d2 = fbm2DAniso(wrapWeatherUv(worldUv - stepVec * (uAnimPhase * 2.0)), vec2(12.0, 12.0), 2, 0.5, uTile, uSeed + 3163u);
    float dustMask = smoothstep(0.46, 0.88, d1 * 0.65 + d2 * 0.35) * uAnimDustDrift * 0.36;
    vec3 dustCol = mix(vec3(0.56, 0.47, 0.36), col * 1.38 + vec3(0.08), 0.45);
    col = mix(col, dustCol, dustMask);
  }

  // Color grading (smooth RGB hue matrix, saturation, brightness, crevice contrast, highlight ceiling)
  if (hasHue) {
    col = hueMat * col;
  }
  if (abs(uSaturation - 1.0) > 0.001) {
    float lum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(lum), col, uSaturation);
  }

  col *= uBrightness;

  float creviceShade = mix(1.0, clamp(ao * 1.08, 0.18, 1.0), clamp(uCreviceContrast, 0.0, 1.0) * 0.65);
  col *= creviceShade;
  float cSlope = 1.0 + (clamp(uCreviceContrast, 0.0, 1.0) - 0.5) * 0.46;
  float curLum = dot(col, vec3(0.299, 0.587, 0.114));
  if (curLum > 1e-4) {
    float pivotLum = 0.28;
    float adjLum = clamp(pivotLum + (curLum - pivotLum) * cSlope, 0.005, 1.4);
    col *= (adjLum / curLum);
  }

  float specLift = smoothstep(0.68, 0.98, h) * uTipSpecular * 0.22;
  col += vec3(specLift);

  float maxLum = (152.0 + clamp(uTipClamp, 0.0, 1.0) * 86.0) / 255.0;
  float curMax = max(col.r, max(col.g, col.b));
  if (curMax > maxLum && curMax > 1e-4) {
    col *= (maxLum / curMax);
  }

  return clamp(col, vec3(4.0 / 255.0), vec3(246.0 / 255.0));
}

// Sweeping macro cloud shade (exact Grass formula with wind-aligned animated drift!)
vec3 applyMacroShade(vec3 col, vec2 uv) {
  float effCloud = uMacroShade;
  vec2 driftOffset = vec2(0.0);
  if (uAnimActive == 1 && uAnimCloudDrift > 0.005) {
    effCloud = max(effCloud, uAnimCloudDrift * 0.55);
    float windRad = radians(uAnimDustDir);
    vec2 wDir = vec2(cos(windRad), sin(windRad));
    vec2 stepVec = uTile == 1 ? vec2(floor(wDir.x + 0.5), floor(wDir.y + 0.5)) : wDir;
    if (uTile == 1 && dot(stepVec, stepVec) < 0.5) {
      stepVec = abs(wDir.x) >= abs(wDir.y)
        ? vec2(wDir.x >= 0.0 ? 1.0 : -1.0, 0.0)
        : vec2(0.0, wDir.y >= 0.0 ? 1.0 : -1.0);
    }
    driftOffset = -stepVec * uAnimPhase;
  }
  if (effCloud > 0.001) {
    vec2 worldUv = wrapWeatherUv(uTileRect.xy + uv * uTileRect.zw + driftOffset);
    float cloud = fbm2D(worldUv + vec2(0.37, 0.19), 3.0, 2, 0.5, uTile, uSeed + 503u);
    col *= 1.0 - effCloud * 0.50 * (1.0 - cloud);
  }
  return clamp(col, 0.0, 1.0);
}

// Exact Grass Weather Shading (Wetness/Ice Glaze, Beer-Lambert Puddles, Caustics,
// Sky Reflections, Frozen Ice Sheets, 3D Dew Micro-Domes, 2-Stage Frost & Snow + Prismatic Glitter!)
vec3 applyWeatherToColor(vec3 col, vec2 sUv, vec2 wrappedWorld, WeatherField wf, vec2 sunDirXY) {
  if (uWetness <= 0.002 && uRainPuddles <= 0.002 && uDewDrops <= 0.002 && uFrostSnow <= 0.002) {
    return col;
  }

  // 1. Porous surface darkening & chroma deepening when wet (transitions to cool icy glaze when freezing)
  if (wf.wetRim > 0.005) {
    float luma = dot(col, vec3(0.299, 0.587, 0.114));
    vec3 saturated = mix(vec3(luma), col, 1.0 + wf.wetRim * 0.22 * (1.0 - wf.wetFreeze * 0.65));
    float darken = 1.0 - wf.wetRim * mix(0.30, 0.14, wf.wetFreeze);
    vec3 wetCol = saturated * darken;
    col = mix(wetCol, wetCol * vec3(0.86, 0.94, 1.06) + vec3(0.05, 0.08, 0.11), wf.wetRim * wf.wetFreeze * 0.52);
  }

  // 2. Rain Puddles & Frozen Ice
  if (wf.puddleMask > 0.005) {
    vec2 sunN = normalize(sunDirXY + vec2(0.0001));
    float brightClamp = clamp(uBrightness, 0.24, 1.35);
    float liquidFrac = clamp(1.0 - wf.iceMask, 0.0, 1.0);

    vec3 underCol = col;
    if (liquidFrac > 0.02 && length(wf.rippleGrad) > 0.002) {
      float refUvScale = 1.0 / max(0.1, uTileRect.z);
      vec2 refOff = wf.rippleGrad * (0.0022 + wf.waterDepth * 0.0045) * refUvScale;
      vec2 refractedUv = safeUv(sUv + refOff);
      vec3 gndRef = texture(uGroundTex, refractedUv).rgb;
      vec4 stRef = texture(uStonesTex, refractedUv);
      vec3 rawRef = mix(gndRef, stRef.rgb / max(0.01, stRef.a), clamp(stRef.a, 0.0, 1.0));
      float rLuma = dot(rawRef, vec3(0.299, 0.587, 0.114));
      rawRef = mix(vec3(rLuma), rawRef, 1.22) * 0.70;
      underCol = mix(col, rawRef, clamp(0.42 * wf.puddleMask * liquidFrac, 0.0, 0.42));
    }

    float opticalDepth = wf.waterDepth * 1.15 + 0.08;
    vec3 beerTrans = exp(-vec3(2.85, 1.85, 2.25) * opticalDepth);
    vec3 deepPondCol = vec3(0.024, 0.048, 0.044) * brightClamp * (1.0 - uMacroShade * 0.22);

    float caustic = 0.0;
    if (liquidFrac > 0.02 && wf.waterDepth < 0.75) {
      float cPhase = uAnimActive == 1 ? (uAnimPhase * 6.2831853) : 0.0;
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
    vec4 wRefl = texture(uWeatherNoiseTex, reflUv);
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
    vec2 sunN = normalize(sunDirXY + vec2(0.0001));
    float spec = pow(clamp(dot(normalize(wf.dewGrad + vec2(0.0001)), sunN) * 0.5 + 0.5, 0.0, 1.0), 4.0);
    vec3 liquidDewCol = mix(col * 0.88 + vec3(0.10, 0.15, 0.16), vec3(0.95, 0.99, 1.0), 0.35 + spec * 0.65);
    vec3 frozenDewCol = mix(vec3(0.76, 0.87, 0.96), vec3(0.98, 1.0, 1.0), 0.45 + spec * 0.55) * clamp(uBrightness, 0.40, 1.20);
    vec3 dewCol = mix(liquidDewCol, frozenDewCol, wf.wetFreeze);
    col = mix(col, dewCol, wf.dewMask * (0.55 + spec * 0.45));
  }

  // 4. Frost & Snow accumulation + dynamic micro-facet diamond glitter (exact Grass shading!)
  if (wf.frostMask > 0.005) {
    vec2 terrN = evalTerrainNormalXY(wrappedWorld);
    float sunCatch = clamp(dot(terrN, normalize(sunDirXY + vec2(0.0001))) * 0.65 + 0.55, 0.0, 1.0);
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

vec3 sampleBaseOffset(vec2 uv, vec2 offset, mat3 hueMat, bool hasHue) {
  return composeBasePixel(safeUv(uv + offset), hueMat, hasHue);
}

// Direct port of Grass COMPOSITE_COLOR_OIL_FS (all 5 brush types + all 5 paint styles, UV-calibrated!)
vec3 applyPainterlyColor(vec2 uv, vec3 raw, mat3 hueMat, bool hasHue, vec2 sunDirXY) {
  float uvScale = 1.0 / max(0.1, uTileRect.z);
  float sizeScale = clamp(0.72 + uOilBrushScale * 0.42, 0.75, 2.45);
  float baseUnit = (1.0 / 380.0) * uvScale * sizeScale;

  float effWet = clamp(uOilWetness + (uOilPaintStyle == 1 ? 0.42 : (uOilPaintStyle == 4 ? 0.12 : 0.0)), 0.0, 1.35);
  float effSmudge = clamp(uOilSmudge + (uOilPaintStyle == 1 ? 0.25 : 0.0), 0.0, 1.25);
  float effBlend = clamp(uOilBlend + (uOilPaintStyle == 3 ? 0.14 : (uOilPaintStyle == 1 ? 0.10 : 0.0)), 0.0, 1.0);
  float effImpasto = clamp(uOilImpasto + (uOilPaintStyle == 4 ? 0.48 : (uOilPaintStyle == 1 ? 0.16 : 0.0)), 0.0, 1.45);

  float gradRad = baseUnit * 0.92;
  vec3 cL = sampleBaseOffset(uv, vec2(-gradRad, 0.0), hueMat, hasHue);
  vec3 cR = sampleBaseOffset(uv, vec2( gradRad, 0.0), hueMat, hasHue);
  vec3 cD = sampleBaseOffset(uv, vec2(0.0, -gradRad), hueMat, hasHue);
  vec3 cU = sampleBaseOffset(uv, vec2(0.0,  gradRad), hueMat, hasHue);

  float lL = dot(cL, vec3(0.299, 0.587, 0.114));
  float lR = dot(cR, vec3(0.299, 0.587, 0.114));
  float lD = dot(cD, vec3(0.299, 0.587, 0.114));
  float lU = dot(cU, vec3(0.299, 0.587, 0.114));

  float gx = lR - lL;
  float gy = lU - lD;
  float gMag = length(vec2(gx, gy));
  float windRad = radians(uAnimDustDir);
  vec2 fallbackDir = vec2(cos(windRad), sin(windRad));
  vec2 tang = gMag > 0.012 ? normalize(vec2(-gy, gx)) : fallbackDir;
  vec2 norm = vec2(-tang.y, tang.x);

  float aniso = uOilBrushType == 1 ? 1.08 : (uOilBrushType == 2 ? 1.85 : (uOilBrushType == 3 ? 1.75 : (uOilBrushType == 4 ? 1.35 : 1.55)));
  vec2 worldUv = wrapWeatherUv(uTileRect.xy + uv * uTileRect.zw);

  vec3 smudged = raw;
  if (effSmudge > 0.01) {
    float swirl = (fbm2D(worldUv + vec2(0.23, 0.71), 6.0, 2, 0.5, uTile, uSeed + 613u) - 0.5) * 1.4;
    float cs = cos(swirl * 0.55);
    float sn = sin(swirl * 0.55);
    vec2 dragDir = vec2(tang.x * cs - tang.y * sn, tang.x * sn + tang.y * cs);
    float dragLen = baseUnit * (1.2 + effSmudge * 3.1);

    vec3 s1 = sampleBaseOffset(uv, dragDir * (dragLen * 0.35), hueMat, hasHue);
    vec3 s2 = sampleBaseOffset(uv, dragDir * (dragLen * 0.85), hueMat, hasHue);
    vec3 s3 = sampleBaseOffset(uv, -dragDir * (dragLen * 0.45), hueMat, hasHue);
    vec3 s4 = sampleBaseOffset(uv, dragDir * (dragLen * 1.35) + norm * (dragLen * 0.16), hueMat, hasHue);

    vec3 dragMix = raw * 0.34 + s1 * 0.28 + s2 * 0.18 + s3 * 0.11 + s4 * 0.09;
    smudged = mix(raw, dragMix, clamp(effSmudge * 0.92, 0.0, 0.94));
  }

  vec3 col = smudged;
  if (effBlend > 0.01) {
    float kRad = baseUnit * (0.65 + effBlend * 1.35);
    vec2 tStep = tang * (kRad * aniso);
    vec2 nStep = norm * (kRad / sqrt(aniso));

    vec3 aT    = sampleBaseOffset(uv,  tStep, hueMat, hasHue);
    vec3 aTN   = sampleBaseOffset(uv,  tStep + nStep, hueMat, hasHue);
    vec3 aN    = sampleBaseOffset(uv,  nStep, hueMat, hasHue);
    vec3 aMT   = sampleBaseOffset(uv, -tStep, hueMat, hasHue);
    vec3 aMN   = sampleBaseOffset(uv, -nStep, hueMat, hasHue);
    vec3 aMTN  = sampleBaseOffset(uv, -tStep + nStep, hueMat, hasHue);
    vec3 aTMN  = sampleBaseOffset(uv,  tStep - nStep, hueMat, hasHue);
    vec3 aMTMN = sampleBaseOffset(uv, -tStep - nStep, hueMat, hasHue);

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

  // Brush color jitter (warm/cool pigment variation per dab)
  if (uOilColorJitter > 0.005) {
    float jPeriod = max(4.0, floor(16.0 / max(0.5, uOilBrushScale) + 0.5));
    float j = gradNoise2D(worldUv, jPeriod, uTile, uSeed + 6311u) - 0.5;
    col = rotateHueRGB(col, j * 24.0 * uOilColorJitter);
    float jLum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(jLum), col, 1.0 + j * 0.28 * uOilColorJitter);
  }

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
    float dabNoise = fbm2D(worldUv + vec2(0.41, 0.13), 18.0, 2, 0.5, uTile, uSeed + 809u) - 0.5;
    col += vec3(0.052, 0.044, -0.028) * impHi;
    col += vec3(0.012, 0.024, 0.068) * impLo;
    col += vec3(dabNoise * 0.065, dabNoise * 0.035, -dabNoise * 0.055);
    float iLum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(iLum), col, 1.18);
  } else if (uOilPaintStyle == 3) {
    float ghLo = clamp(1.0 - lum * 2.2, 0.0, 1.0);
    float ghHi = clamp((lum - 0.46) * 2.0, 0.0, 1.0);
    col = mix(col, vec3(col.r * 1.04, col.g * 1.02, col.b * 0.94), 0.32);
    col += vec3(-0.020, 0.016, 0.052) * ghLo;
    col += vec3(0.055, 0.044, -0.016) * ghHi;
  } else if (uOilPaintStyle == 4) {
    col = clamp((col - 0.38) * 1.16 + 0.38, 0.0, 1.0);
  }

  if (effImpasto > 0.01 || effWet > 0.05) {
    vec2 sunN = normalize(sunDirXY + vec2(0.0001));
    float dirGrad = gx * sunN.x + gy * sunN.y;
    float brushFreq = uOilBrushType == 2 ? 28.0 : (uOilBrushType == 3 ? 64.0 : 44.0);
    float grooveA = fbm2D(wrapWeatherUv(worldUv + tang * 0.008), brushFreq, 2, 0.5, uTile, uSeed + 997u);
    float grooveB = fbm2D(wrapWeatherUv(worldUv - tang * 0.008), brushFreq, 2, 0.5, uTile, uSeed + 997u);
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
      col += vec3(0.95, 0.96, 0.88) * wetSpec * 0.55;
    }
  }

  return clamp(col, 0.0, 1.0);
}

// Direct port of Grass COMPOSITE_COLOR_STYLIZED_FS (all 5 art directions, UV-calibrated!)
vec3 applyStylizedColor(vec2 uv, vec3 raw, mat3 hueMat, bool hasHue, vec2 sunDirXY) {
  float uvScale = 1.0 / max(0.1, uTileRect.z);
  float baseStep = (1.0 / 360.0) * uvScale;

  // 1. Edge-preserving 4-quadrant Kuwahara clump simplification
  vec3 col = raw;
  float effSimplify = clamp(uStylizedSimplify + (uStylizedLook == 1 ? 0.14 : (uStylizedLook == 2 ? 0.10 : 0.0)), 0.0, 1.0);
  if (effSimplify > 0.01) {
    float rad = baseStep * (0.55 + effSimplify * 1.15);
    vec3 nR  = sampleBaseOffset(uv, vec2( rad,  0.0), hueMat, hasHue);
    vec3 nL  = sampleBaseOffset(uv, vec2(-rad,  0.0), hueMat, hasHue);
    vec3 nU  = sampleBaseOffset(uv, vec2( 0.0,  rad), hueMat, hasHue);
    vec3 nD  = sampleBaseOffset(uv, vec2( 0.0, -rad), hueMat, hasHue);
    vec3 nRU = sampleBaseOffset(uv, vec2( rad,  rad), hueMat, hasHue);
    vec3 nLU = sampleBaseOffset(uv, vec2(-rad,  rad), hueMat, hasHue);
    vec3 nRD = sampleBaseOffset(uv, vec2( rad, -rad), hueMat, hasHue);
    vec3 nLD = sampleBaseOffset(uv, vec2(-rad, -rad), hueMat, hasHue);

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

  // Apply sweeping cloud shadows before cel quantization
  col = applyMacroShade(col, uv);

  // 2. Cel Tone Banding
  float lum = dot(col, vec3(0.299, 0.587, 0.114));
  float bands = max(2.0, uStylizedBands);
  float soft = clamp(uStylizedBandSoftness * 0.46 + (uStylizedLook == 2 ? 0.08 : (uStylizedLook == 1 ? -0.08 : 0.0)), 0.02, 0.48);
  float scaledL = lum * bands;
  float steppedLum = (floor(scaledL) + smoothstep(0.5 - soft, 0.5 + soft, fract(scaledL))) / bands;
  float bandStrength = uStylizedLook == 1 ? 0.92 : (uStylizedLook == 3 ? 0.88 : (uStylizedLook == 2 ? 0.72 : 0.82));
  float targetLum = mix(lum, steppedLum, bandStrength);
  col *= targetLum / max(0.015, lum);
  lum = targetLum;

  // 3. Anime / Cartoon Hue-Shifted Color Ramp (cool indigo shadows -> sunlit ochre highlights)
  if (uStylizedHueShift > 0.01) {
    float rampDeg = (0.44 - lum) * 34.0 * uStylizedHueShift;
    col = rotateHueRGB(col, rampDeg);

    float shAmt = clamp(1.0 - lum * 2.15, 0.0, 1.0) * uStylizedHueShift;
    float hiAmt = clamp((lum - 0.44) * 1.95, 0.0, 1.0) * uStylizedHueShift;
    col += vec3(-0.024, 0.012, 0.052) * shAmt;
    col += vec3(0.054, 0.040, -0.022) * hiAmt;

    float cLum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(cLum), col, 1.0 + uStylizedHueShift * 0.24);
  }

  // 4. All 5 Art Direction Looks (matching Grass 0..4)
  if (uStylizedLook == 0) {
    // 0: Anime Earth — crisp Makoto Shinkai / BOTW warmth & clarity
    float aLum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(aLum), col, 1.18);
    col = clamp((col - 0.34) * 1.10 + 0.36, 0.0, 1.0);
  } else if (uStylizedLook == 1) {
    // 1: Cel Cartoon — punchy bright saturated graphic shapes
    float cLum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(cLum), col, 1.26);
    col = clamp((col - 0.35) * 1.18 + 0.37, 0.0, 1.0);
  } else if (uStylizedLook == 2) {
    // 2: Ghibli Lush — velvety cool slate-plum shadows & golden sunlit terracotta warmth
    float ghLo = clamp(1.0 - lum * 2.1, 0.0, 1.0);
    float ghHi = clamp((lum - 0.42) * 1.9, 0.0, 1.0);
    col = mix(col, vec3(col.r * 1.05, col.g * 1.02, col.b * 0.94), 0.28);
    col += vec3(-0.018, 0.016, 0.054) * ghLo;
    col += vec3(0.056, 0.044, -0.018) * ghHi;
  } else if (uStylizedLook == 3) {
    // 3: Comic Ink — graphic high-contrast stylized illustration
    float cmLum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(cmLum), col, 1.12);
    col = clamp((col - 0.36) * 1.24 + 0.36, 0.0, 1.0);
  } else {
    // 4: Pastel Art — airy dreamy storybook sand & lavender-cream palette
    float pLum = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(pLum), col, 0.88);
    col = mix(col, vec3(0.84, 0.82, 0.76), 0.16);
    col = clamp(col * 0.92 + vec3(0.08, 0.075, 0.07), 0.0, 1.0);
  }

  // 5. Directional Sunlit Rim & Cel Specular Pop + Razor-Thin Dark-Side Tinted Ink Contours
  float effOutline = clamp(uStylizedOutline + (uStylizedLook == 3 ? 0.32 : (uStylizedLook == 4 ? -0.18 : 0.0)), 0.0, 1.25);
  if (effOutline > 0.01 || uStylizedRimPop > 0.01) {
    float edgeStep = baseStep * (uStylizedLook == 3 ? 0.92 : 0.78);
    vec3 eL = sampleBaseOffset(uv, vec2(-edgeStep, 0.0), hueMat, hasHue);
    vec3 eR = sampleBaseOffset(uv, vec2( edgeStep, 0.0), hueMat, hasHue);
    vec3 eD = sampleBaseOffset(uv, vec2(0.0, -edgeStep), hueMat, hasHue);
    vec3 eU = sampleBaseOffset(uv, vec2(0.0,  edgeStep), hueMat, hasHue);

    float lL = dot(eL, vec3(0.299, 0.587, 0.114));
    float lR = dot(eR, vec3(0.299, 0.587, 0.114));
    float lD = dot(eD, vec3(0.299, 0.587, 0.114));
    float lU = dot(eU, vec3(0.299, 0.587, 0.114));
    float lC = dot(raw, vec3(0.299, 0.587, 0.114));

    if (uStylizedRimPop > 0.01) {
      vec2 sunN = normalize(sunDirXY + vec2(0.0001));
      float dirDiff = (lC - lL) * max(0.0, sunN.x) + (lC - lR) * max(0.0, -sunN.x)
                    + (lC - lD) * max(0.0, sunN.y) + (lC - lU) * max(0.0, -sunN.y);
      float rimEdge = smoothstep(0.045, 0.16, dirDiff) * smoothstep(0.22, 0.55, lum);
      float topSpec = smoothstep(0.56, 0.74, lum) * smoothstep(0.02, 0.10, max(0.0, lC - 0.25 * (lL + lR + lD + lU)));
      vec3 rimCol = uStylizedLook == 4 ? vec3(0.99, 0.96, 0.88) : vec3(0.98, 0.90, 0.68);
      col = mix(col, rimCol, clamp((rimEdge * 0.42 + topSpec * 0.36) * uStylizedRimPop, 0.0, 0.65));
    }

    if (effOutline > 0.01) {
      float gx = lR - lL;
      float gy = lU - lD;
      float grad = length(vec2(gx, gy));
      float maxNeigh = max(max(lL, lR), max(lD, lU));
      float darkSide = smoothstep(0.03, 0.14, maxNeigh - lC);
      float edgeThresh = uStylizedLook == 3 ? 0.085 : 0.115;
      float inkMask = smoothstep(edgeThresh, edgeThresh + 0.14, grad * 0.72 + darkSide * 0.55);
      vec3 inkColor = uStylizedLook == 3
        ? vec3(0.06, 0.05, 0.06)
        : (uStylizedLook == 4 ? vec3(0.24, 0.20, 0.22) : vec3(0.10, 0.07, 0.08));
      col = mix(col, inkColor, clamp(inkMask * effOutline * 0.76, 0.0, 0.88));
    }
  }

  return clamp(col, 0.0, 1.0);
}

// Unified Grass-coherent PBR Height, Normal, Roughness, AO & ORM
float evalHeightFromWeather(DrySurface ds, WeatherField wf, bool includeDetails) {
  float h = ds.rawHeight;
  if (uRainPuddles > 0.002) {
    float waterH = wf.waterPlaneH + (includeDetails ? wf.rippleHeight : 0.0);
    h = mix(wf.solidSurfaceH, waterH, wf.puddleMask);
  }
  if (wf.frostMask > 0.005) {
    h = clamp(h + wf.frostMask * 0.035 + wf.snowBlanket * 0.14, 0.0, 1.0);
  }
  return clamp(h, 0.0, 1.0);
}

float evalSurfaceHeightNeighbor(vec2 uv) {
  vec2 suv = safeUv(uv);
  vec2 wrappedWorld = wrapWeatherUv(uTileRect.xy + suv * uTileRect.zw);
  DrySurface ds = evalDrySurface(suv, wrappedWorld);
  float h = ds.rawHeight;
  if (uRainPuddles > 0.002 || uFrostSnow > 0.002) {
    WeatherField wf = evalWeatherHeightOnly(wrappedWorld, ds);
    h = evalHeightFromWeather(ds, wf, false);
  }
  return clamp(h, 0.0, 1.0);
}

vec4 evalCardinalHeights(vec2 uv, bool forNormal) {
  float uvScale = 1.0 / max(0.1, uTileRect.z);
  float baseRes = clamp(uTexRes, 512.0, 2048.0);
  float stepUv = forNormal
    ? (1.0 / baseRes) * uvScale * (uStyleMode == 1 ? 1.85 : (uStyleMode == 2 ? 1.55 : 1.15))
    : (2.2 / baseRes) * uvScale;
  float hL = evalSurfaceHeightNeighbor(uv - vec2(stepUv, 0.0));
  float hR = evalSurfaceHeightNeighbor(uv + vec2(stepUv, 0.0));
  float hU = evalSurfaceHeightNeighbor(uv + vec2(0.0, stepUv));
  float hD = evalSurfaceHeightNeighbor(uv - vec2(0.0, stepUv));
  return vec4(hL, hR, hU, hD);
}

vec3 evalNormalMap(vec2 wrappedWorld, WeatherField wf, vec4 cardH) {
  float dx = (cardH.y - cardH.x) * 4.0;
  float dy = (cardH.z - cardH.w) * 4.0;

  float microStrength = uStyleMode == 1
    ? (1.45 + uOilImpasto * 1.1)
    : (uStyleMode == 2 ? 1.65 : 2.35);
  vec2 terrN = evalTerrainNormalXY(wrappedWorld) * (0.45 + uReliefAmt * 0.75);
  vec3 n = normalize(vec3(-dx * microStrength + terrN.x * 0.45, -dy * microStrength + terrN.y * 0.45, 1.0));

  if (uRainPuddles > 0.002 || uFrostSnow > 0.002 || uDewDrops > 0.002) {
    if (wf.dewMask > 0.01) {
      vec3 dewN = normalize(vec3(wf.dewGrad * 0.85, 1.0));
      n = normalize(mix(n, dewN, wf.dewMask * 0.75));
    }
    if (wf.puddleMask > 0.005) {
      vec3 waterN = normalize(vec3(-wf.rippleGrad.x * 0.28, -wf.rippleGrad.y * 0.28, 1.0));
      vec3 iceN = normalize(vec3((wf.iceFrost - 0.5) * 0.06, (wf.iceFrost - 0.5) * 0.06, 1.0));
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

float evalRoughnessScalar(DrySurface ds, WeatherField wf) {
  float rough = ds.rough;

  if (uStyleMode == 1 && uOilWetness > 0.02) {
    rough = mix(rough, max(0.18, rough * 0.45), uOilWetness * 0.72);
  } else if (uStyleMode == 2) {
    rough = mix(rough, 0.72, 0.30);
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

  return clamp(rough, 0.03, 0.96);
}

float evalAoScalar(DrySurface ds, WeatherField wf, vec4 cardH) {
  float hC = evalHeightFromWeather(ds, wf, false);
  float hAvg = (cardH.x + cardH.y + cardH.z + cardH.w) * 0.25;
  float cavity = clamp((hAvg - hC) * 4.2, 0.0, 0.55);
  float ao = clamp(ds.ao - cavity * 0.55, 0.06, 1.0);

  if (uRainPuddles > 0.002 || uFrostSnow > 0.002) {
    if (wf.puddleMask > 0.005) {
      ao = mix(ao, mix(0.80, 0.98, wf.waterDepth), wf.puddleMask * 0.85);
    }
    if (wf.snowBlanket > 0.01) {
      ao = mix(ao, 0.74 + ao * 0.26, wf.snowBlanket * 0.65);
    }
  }

  return clamp(ao, 0.06, 1.0);
}

void main() {
  int activeMode = uChannelMode;

  float az = radians(uSunAngle);
  vec2 sunDirXY = vec2(cos(az), sin(az));
  vec2 wrappedWorld = wrapWeatherUv(uTileRect.xy + vUv * uTileRect.zw);
  DrySurface ds = evalDrySurface(vUv, wrappedWorld);
  WeatherField wf = evalWeatherFull(wrappedWorld, ds, sunDirXY);

  if (activeMode == 0) {
    bool hasHue = abs(uHueShift) >= 0.01;
    mat3 hueMat = hasHue ? buildHueMat(uHueShift) : mat3(1.0);
    vec3 raw = composeBasePixel(vUv, hueMat, hasHue);
    vec3 col;
    if (uStyleMode == 1) {
      col = applyPainterlyColor(vUv, raw, hueMat, hasHue, sunDirXY);
    } else if (uStyleMode == 2) {
      col = applyStylizedColor(vUv, raw, hueMat, hasHue, sunDirXY);
    } else {
      col = applyMacroShade(raw, vUv);
    }
    col = applyWeatherToColor(col, vUv, wrappedWorld, wf, sunDirXY);
    outColor = vec4(clamp(col, 0.0, 1.0), 1.0);
    return;
  }

  if (activeMode == 2) {
    outColor = vec4(vec3(evalHeightFromWeather(ds, wf, true)), 1.0);
    return;
  }

  if (activeMode == 6) {
    float h16 = floor(clamp(evalHeightFromWeather(ds, wf, true), 0.0, 1.0) * 65535.0 + 0.5);
    float hi = floor(h16 / 256.0);
    float lo = h16 - hi * 256.0;
    outColor = vec4(hi / 255.0, lo / 255.0, 0.0, 1.0);
    return;
  }

  if (activeMode == 3) {
    outColor = vec4(vec3(evalRoughnessScalar(ds, wf)), 1.0);
    return;
  }

  vec4 cardH = evalCardinalHeights(vUv, activeMode == 1);

  if (activeMode == 1) {
    outColor = vec4(evalNormalMap(wrappedWorld, wf, cardH), 1.0);
    return;
  }

  float aoVal = evalAoScalar(ds, wf, cardH);
  if (activeMode == 4) {
    outColor = vec4(vec3(aoVal), 1.0);
    return;
  }

  // activeMode == 5: Packed ORM (R=AO, G=Roughness, B=Metallic 0.0, A=1.0)
  float roughVal = evalRoughnessScalar(ds, wf);
  outColor = vec4(aoVal, roughVal, 0.0, 1.0);
}
`;

// ---------------------------------------------------------------------------
// Pass 7A: Crop Blit Shader (copies padded chunk inner rect into 4096px atlas quadrant)
// ---------------------------------------------------------------------------

const CROP_BLIT_FS = `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 outColor;

uniform sampler2D uSrcTex;
uniform vec4 uSrcUvRect; // [u0, v0, uSpan, vSpan]

void main() {
  vec2 suv = uSrcUvRect.xy + vUv * uSrcUvRect.zw;
  outColor = texture(uSrcTex, suv);
}
`;

// ---------------------------------------------------------------------------
// Pass 7B: Standard Single-Texture Present Shader (<= 4K)
// Includes Grass-coherent mipmap box-average downsampling for 16px..384px
// with contrast restoration & normal-map renormalization + crisp dashed seams!
// ---------------------------------------------------------------------------

const PRESENT_FS = `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 outColor;

uniform sampler2D uTex;
uniform float uTileGrid;
uniform int uShowSeams;
uniform int uUseMipDownsample;
uniform int uIsNormalMap;
uniform float uSrcRes;
uniform float uOutRes;
uniform float uCanvasSize;

void main() {
  float g = max(1.0, uTileGrid);
  vec2 tileUv = g > 1.0 ? fract(vUv * g) : clamp(vUv, 0.0, 1.0);
  vec3 col;

  if (uUseMipDownsample == 1) {
    float outR = max(16.0, uOutRes);
    vec2 cellCenter = (floor(tileUv * outR) + 0.5) / outR;
    float ratio = max(1.0, uSrcRes / outR);
    float logR = log2(ratio);
    float mipLod = max(0.0, logR - 1.0);
    float qOff = (ratio < 1.65 ? 0.16 : 0.25) / outR;

    vec3 s0 = textureLod(uTex, cellCenter + vec2(-qOff, -qOff), mipLod).rgb;
    vec3 s1 = textureLod(uTex, cellCenter + vec2( qOff, -qOff), mipLod).rgb;
    vec3 s2 = textureLod(uTex, cellCenter + vec2(-qOff,  qOff), mipLod).rgb;
    vec3 s3 = textureLod(uTex, cellCenter + vec2( qOff,  qOff), mipLod).rgb;
    vec3 boxAvg = (s0 + s1 + s2 + s3) * 0.25;

    if (uIsNormalMap == 1) {
      vec3 n = boxAvg * 2.0 - 1.0;
      float len = max(0.0001, length(n));
      col = (n / len) * 0.5 + 0.5;
    } else {
      vec3 sC = textureLod(uTex, cellCenter, max(0.0, logR - 1.35)).rgb;
      float centerMix = clamp(1.0 - (ratio - 1.0) * 0.82, 0.22, 0.72);
      col = mix(boxAvg, sC, centerMix);

      vec3 coarse = textureLod(uTex, cellCenter, mipLod + 1.45).rgb;
      float restoreAmt = clamp(0.28 + 0.15 * logR, 0.0, 0.72);
      col = col + (col - coarse) * restoreAmt;
    }
  } else {
    // Explicit gradients: fract() jumps at tile borders would otherwise pick a tiny mip there
    vec2 gridUv = vUv * g;
    col = textureGrad(uTex, tileUv, dFdx(gridUv), dFdy(gridUv)).rgb;
    if (uIsNormalMap == 1) {
      col = normalize(col * 2.0 - 1.0 + vec3(0.0, 0.0, 1e-4)) * 0.5 + 0.5;
    }
  }

  if (uShowSeams == 1 && g > 1.0) {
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

  outColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

// ---------------------------------------------------------------------------
// Pass 7C: Hardware-Zoomed 8K (4×4096 GPU Quadrant Atlas) Present Shader
// Exact Grass 3-tier filtering: native 8K <= 1.15, 4-tap supersample 1.15..3.25,
// 4-tap mipmapped overview >= 3.25, plus studio backdrop & crisp dashed seams!
// ---------------------------------------------------------------------------

const ATLAS_PRESENT_FS = `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 outColor;

uniform sampler2D uQuad0; // bottom-left  [0..0.5, 0..0.5]
uniform sampler2D uQuad1; // bottom-right [0.5..1, 0..0.5]
uniform sampler2D uQuad2; // top-left     [0..0.5, 0.5..1]
uniform sampler2D uQuad3; // top-right    [0.5..1, 0.5..1]
uniform sampler2D uOverview;

uniform vec4 uCamRect; // [uMin, vMin, uSpan, vSpan] in stage [0..1] space
uniform vec2 uViewportPx;
uniform float uAtlasRes;
uniform float uQuadRes;
uniform float uOverviewRes;
uniform float uTileGrid;
uniform int uShowSeams;
uniform int uForceOverview;
uniform int uHasOverview;

vec3 sampleAtlasTap(vec2 uv, bool snapNearest) {
  vec2 w = fract(uv);
  bool right = w.x >= 0.5;
  bool top = w.y >= 0.5;
  vec2 qUv = vec2(right ? (w.x - 0.5) * 2.0 : w.x * 2.0, top ? (w.y - 0.5) * 2.0 : w.y * 2.0);
  if (snapNearest) {
    qUv = (floor(qUv * uQuadRes) + 0.5) / uQuadRes;
  } else {
    float halfTex = 0.5 / max(1.0, uQuadRes);
    qUv = clamp(qUv, vec2(halfTex), vec2(1.0 - halfTex));
  }
  if (!top && !right) return texture(uQuad0, qUv).rgb;
  if (!top && right)  return texture(uQuad1, qUv).rgb;
  if (top && !right)  return texture(uQuad2, qUv).rgb;
  return texture(uQuad3, qUv).rgb;
}

vec3 sampleOverviewMip(vec2 tileUv, float uvPerPx) {
  float ovTexelsPerPx = uvPerPx * max(1.0, uOverviewRes);
  float lod = max(0.0, log2(max(1.0, ovTexelsPerPx)) - 0.55);
  float off = uvPerPx * 0.22;
  vec2 o0 = vec2( 0.375,  0.125) * (off * 2.0);
  vec2 o1 = vec2(-0.125,  0.375) * (off * 2.0);
  vec2 o2 = vec2(-0.375, -0.125) * (off * 2.0);
  vec2 o3 = vec2( 0.125, -0.375) * (off * 2.0);
  return (
    textureLod(uOverview, tileUv + o0, lod).rgb +
    textureLod(uOverview, tileUv + o1, lod).rgb +
    textureLod(uOverview, tileUv + o2, lod).rgb +
    textureLod(uOverview, tileUv + o3, lod).rgb
  ) * 0.25;
}

void main() {
  vec2 stageUv = vec2(uCamRect.x + vUv.x * uCamRect.z, uCamRect.y + vUv.y * uCamRect.w);
  if (stageUv.x < 0.0 || stageUv.x > 1.0 || stageUv.y < 0.0 || stageUv.y > 1.0) {
    vec2 deltaPx = (vUv - vec2(0.5)) * uViewportPx;
    float maxR = max(1.0, length(uViewportPx * 0.5));
    float d = clamp(length(deltaPx) / maxR, 0.0, 1.0);
    vec3 bg = mix(vec3(0.06667, 0.09412, 0.07843), vec3(0.03137, 0.04314, 0.03922), d);
    outColor = vec4(bg, 1.0);
    return;
  }

  float g = max(1.0, uTileGrid);
  vec2 tileUv = g > 1.0 ? fract(stageUv * g) : clamp(stageUv, 0.0, 1.0);
  float stagePx = uViewportPx.x / max(0.0001, uCamRect.z);
  float uvPerPx = g / max(1.0, stagePx);
  float texelsPerPx = uvPerPx * max(1.0, uAtlasRes);

  vec3 col;
  if (uForceOverview == 1 && uHasOverview == 1) {
    col = sampleOverviewMip(tileUv, uvPerPx);
  } else if (texelsPerPx <= 1.15) {
    col = sampleAtlasTap(tileUv, texelsPerPx <= 1.02);
  } else if (texelsPerPx >= 3.25 && uHasOverview == 1) {
    col = sampleOverviewMip(tileUv, uvPerPx);
  } else {
    vec2 o0 = vec2( 0.22,  0.08) * uvPerPx;
    vec2 o1 = vec2(-0.08,  0.22) * uvPerPx;
    vec2 o2 = vec2(-0.22, -0.08) * uvPerPx;
    vec2 o3 = vec2( 0.08, -0.22) * uvPerPx;
    col = (
      sampleAtlasTap(tileUv + o0, false) +
      sampleAtlasTap(tileUv + o1, false) +
      sampleAtlasTap(tileUv + o2, false) +
      sampleAtlasTap(tileUv + o3, false)
    ) * 0.25;
  }

  if (uShowSeams == 1 && g > 1.0) {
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

// ---------------------------------------------------------------------------
// FBO Helper Types
// ---------------------------------------------------------------------------

interface FboTarget {
  fbo: WebGLFramebuffer;
  tex: WebGLTexture;
  size: number;
  wrapRepeat: boolean;
}

interface DualFboTarget {
  fbo: WebGLFramebuffer;
  tex0: WebGLTexture;
  tex1: WebGLTexture;
  size: number;
  wrapRepeat: boolean;
}

function channelToMode(ch: InternalRenderChannel | PbrMapChannel): number {
  switch (ch) {
    case 'albedo':
      return 0;
    case 'normal':
      return 1;
    case 'height':
      return 2;
    case 'roughness':
      return 3;
    case 'ao':
      return 4;
    case 'orm':
      return 5;
    case 'height16':
      return 6;
    default:
      return 0;
  }
}

function styleToMode(st: TextureStyle): number {
  if (st === 'painterly') return 1;
  if (st === 'stylized') return 2;
  return 0;
}

/** Reusable readback scratch so streaming exports don't allocate per strip */
class StripBuffers {
  private raw = new Uint8Array(0);
  private flipped = new Uint8Array(0);

  ensure(length: number): { raw: Uint8Array; flipped: Uint8Array } {
    if (this.raw.length !== length) {
      this.raw = new Uint8Array(length);
      this.flipped = new Uint8Array(length);
    }
    return { raw: this.raw, flipped: this.flipped };
  }
}

/** Everything needed to draw the cached full-tile layers */
interface LayerRequest {
  style: TextureStyle;
  params: DirtParams;
  seed: number;
  tile: boolean;
  workRes: number;
  anim?: AnimationRenderState;
  /** Force a rebuild even when the cached layers already match */
  force?: boolean;
}

const LAYER_PARAM_SCOPES: [DirtParamKey, DirtDirtyScope][] = DIRT_SLIDER_SECTIONS.flatMap(
  (section) =>
    section.sliders
      .filter((slider) => slider.scope !== 'composite')
      .map((slider): [DirtParamKey, DirtDirtyScope] => [slider.key, slider.scope])
);

const PBR_CHANNELS: PbrMapChannel[] = ['albedo', 'normal', 'height', 'roughness', 'ao'];

const FULL_RECT: [number, number, number, number] = [0, 0, 1, 1];

/** Loop pose baked into the debris layer ('static' when nothing in it moves) */
function debrisPoseKey(p: DirtParams, anim?: AnimationRenderState): string {
  const moves =
    p.animDebrisSway > 0 && (p.twigsRoots > 0 || p.leafLitter > 0 || p.sparseGrass > 0);
  return anim?.active && moves ? String(Math.round(anim.phase * 100000)) : 'static';
}

// ---------------------------------------------------------------------------
// WebGLDirtEngine
// ---------------------------------------------------------------------------

export class WebGLDirtEngine {
  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext;
  private disposed = false;

  private maxTextureSize = 4096;
  private constrainedGpu = false;

  private progTerrain: WebGLProgram;
  private progWeatherNoise: WebGLProgram;
  private progSoilBase: WebGLProgram;
  private progStones: WebGLProgram;
  private progDebris: WebGLProgram;
  private progComposite: WebGLProgram;
  private progCropBlit: WebGLProgram;
  private progPresent: WebGLProgram;
  private progAtlasPresent: WebGLProgram;
  private emptyVao: WebGLVertexArrayObject;

  // Full-domain terrain (always [0,0,1,1] for 100% consistent stone/debris heights across chunks & wraps)
  private fboTerrainFull: FboTarget | null = null;
  // Cached 512×512 seamless Weather Noise LUT (exact Grass basins & snow drifts)
  private fboWeatherNoise: FboTarget | null = null;
  private weatherNoiseSeed = -1;
  private weatherNoiseTile: boolean | null = null;
  // Active-rect pipeline targets (sized to workRes up to 4096, or chunkPaddedRes in 8K mode)
  private fboTerrain: FboTarget | null = null;
  private fboGround: DualFboTarget | null = null;
  private fboContactAO: FboTarget | null = null;
  private fboStones: DualFboTarget | null = null;
  private fboDebris: DualFboTarget | null = null;
  private fboComposite: FboTarget | null = null;
  private fboSnapshot: FboTarget | null = null;

  // 8K (8192×8192) 2×2 GPU Quadrant Atlas (4 × 4096px textures + 2048px mipmapped overview)
  private atlasQuads: (FboTarget | null)[] = [null, null, null, null];
  private atlasOverview: FboTarget | null = null;
  // 2048px overview of the split-compare channel (right side of the wipe while in 8K mode)
  private atlasSplitOverview: FboTarget | null = null;
  private atlasSplitKey = '';
  private atlasActive = false;
  private atlasReady = false;
  private atlasQuadsReady = false;
  private atlasQuadSize = 4096;
  /** Settings the finished 8K quads were rendered with ('' while incomplete) */
  private atlasKey = '';

  // GPU-resident mipmapped loop frames (no CPU readback or per-frame re-upload)
  private bakedFrames: WebGLTexture[] = [];
  private bakedFrameSize = 0;
  private bakedIsNormalMap = false;
  /** Index of the baked frame on screen, or -1 while the live render is visible */
  private bakedOnScreenIdx = -1;
  private bakedView: { tileGrid: TileGridSize; showSeams: boolean } = {
    tileGrid: 1,
    showSeams: false,
  };

  // Settings the cached full-tile layers were rendered with
  private layersValid = false;
  private layerParams: DirtParams = { ...DEFAULT_DIRT_PARAMS };
  private layerStyle: TextureStyle = 'raw';
  private layerSeed = -1;
  private layerTile = true;
  private layerDebrisPose = 'static';

  private uniformCache = new Map<WebGLProgram, Map<string, WebGLUniformLocation | null>>();

  // Last displayed render
  private lastParams: DirtParams = { ...DEFAULT_DIRT_PARAMS };
  private lastSeed = 318421;
  private lastTile = true;
  private lastStyle: TextureStyle = 'raw';
  private lastOutputRes: TextureResolution = 2048;
  private lastView: RenderViewOptions = { tileGrid: 1, showSeams: false, mapChannel: 'albedo' };
  private viewportCamera: ViewportCameraState | null = null;

  private cancelActiveRender: (() => void) | null = null;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    if (!gl) {
      throw new Error('WebGL2 is required for the Dirt Texture Engine.');
    }
    this.gl = gl;

    this.constrainedGpu = isConstrainedGpuDevice();
    const hwMaxTex = (gl.getParameter(gl.MAX_TEXTURE_SIZE) as number) || 4096;
    const hwMaxRb = (gl.getParameter(gl.MAX_RENDERBUFFER_SIZE) as number) || 4096;
    const hwMaxVp = gl.getParameter(gl.MAX_VIEWPORT_DIMS) as Int32Array | number[] | null;
    const hwMaxVpDim = hwMaxVp ? Math.min(hwMaxVp[0] || 4096, hwMaxVp[1] || 4096) : 4096;
    const desktopCap = this.constrainedGpu ? 2048 : 4096;
    this.maxTextureSize = Math.max(1024, Math.min(desktopCap, hwMaxTex, hwMaxRb, hwMaxVpDim));

    this.emptyVao = gl.createVertexArray()!;
    this.progTerrain = this.compileProgram(FULLSCREEN_VS, TERRAIN_FS);
    this.progWeatherNoise = this.compileProgram(FULLSCREEN_VS, WEATHER_NOISE_FS);
    this.progSoilBase = this.compileProgram(FULLSCREEN_VS, SOIL_BASE_FS);
    this.progStones = this.compileProgram(STONES_VS, STONES_FS);
    this.progDebris = this.compileProgram(DEBRIS_VS, DEBRIS_FS);
    this.progComposite = this.compileProgram(FULLSCREEN_VS, COMPOSITE_FS);
    this.progCropBlit = this.compileProgram(FULLSCREEN_VS, CROP_BLIT_FS);
    this.progPresent = this.compileProgram(FULLSCREEN_VS, PRESENT_FS);
    this.progAtlasPresent = this.compileProgram(FULLSCREEN_VS, ATLAS_PRESENT_FS);
  }

  public getMaxSupportedResolution(): number {
    return this.maxTextureSize >= 4096 ? 8192 : this.maxTextureSize * 2;
  }

  private compileShader(type: number, source: string): WebGLShader {
    const gl = this.gl;
    const sh = gl.createShader(type);
    if (!sh) throw new Error('Failed to create WebGL shader');
    gl.shaderSource(sh, source);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh) || 'Unknown shader compile error';
      gl.deleteShader(sh);
      throw new Error(`Dirt shader compile failed: ${log}`);
    }
    return sh;
  }

  private compileProgram(vsSrc: string, fsSrc: string): WebGLProgram {
    const gl = this.gl;
    const vs = this.compileShader(gl.VERTEX_SHADER, vsSrc);
    const fs = this.compileShader(gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram()!;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog) || 'Unknown link error';
      gl.deleteProgram(prog);
      throw new Error(`Dirt program link failed: ${log}`);
    }
    return prog;
  }

  private loc(prog: WebGLProgram, name: string): WebGLUniformLocation | null {
    let map = this.uniformCache.get(prog);
    if (!map) {
      map = new Map();
      this.uniformCache.set(prog, map);
    }
    let location = map.get(name);
    if (location === undefined) {
      location = this.gl.getUniformLocation(prog, name);
      map.set(name, location);
    }
    return location;
  }

  private createTexture(
    size: number,
    linear = true,
    wrapRepeat = true,
    mipmapped = false
  ): WebGLTexture {
    const gl = this.gl;
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(
      gl.TEXTURE_2D,
      gl.TEXTURE_MIN_FILTER,
      mipmapped ? gl.LINEAR_MIPMAP_LINEAR : linear ? gl.LINEAR : gl.NEAREST
    );
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, linear ? gl.LINEAR : gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapRepeat ? gl.REPEAT : gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapRepeat ? gl.REPEAT : gl.CLAMP_TO_EDGE);
    gl.bindTexture(gl.TEXTURE_2D, null);
    return tex;
  }

  private setTextureWrap(tex: WebGLTexture, wrapRepeat: boolean): void {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    const mode = wrapRepeat ? gl.REPEAT : gl.CLAMP_TO_EDGE;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, mode);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, mode);
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  private ensureSingleFbo(
    cur: FboTarget | null,
    size: number,
    wrapRepeat = true,
    mipmapped = false
  ): FboTarget {
    if (cur && cur.size === size) {
      if (cur.wrapRepeat !== wrapRepeat) {
        this.setTextureWrap(cur.tex, wrapRepeat);
        cur.wrapRepeat = wrapRepeat;
      }
      return cur;
    }
    const gl = this.gl;
    if (cur) {
      gl.deleteTexture(cur.tex);
      gl.deleteFramebuffer(cur.fbo);
    }
    const tex = this.createTexture(size, true, wrapRepeat, mipmapped);
    const fbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { fbo, tex, size, wrapRepeat };
  }

  private ensureDualFbo(cur: DualFboTarget | null, size: number, wrapRepeat = true): DualFboTarget {
    if (cur && cur.size === size) {
      if (cur.wrapRepeat !== wrapRepeat) {
        this.setTextureWrap(cur.tex0, wrapRepeat);
        this.setTextureWrap(cur.tex1, wrapRepeat);
        cur.wrapRepeat = wrapRepeat;
      }
      return cur;
    }
    const gl = this.gl;
    if (cur) {
      gl.deleteTexture(cur.tex0);
      gl.deleteTexture(cur.tex1);
      gl.deleteFramebuffer(cur.fbo);
    }
    const tex0 = this.createTexture(size, true, wrapRepeat, false);
    const tex1 = this.createTexture(size, true, wrapRepeat, false);
    const fbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex0, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, tex1, 0);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { fbo, tex0, tex1, size, wrapRepeat };
  }

  private resolveInternalWorkRes(requested: TextureResolution, override?: number): number {
    const target = override ?? requested;
    // Match Grass: supersample 16px..256px at 512px for clean mipmap box-average downsampling
    if (target <= 256) return Math.min(this.maxTextureSize, 512);
    return Math.min(this.maxTextureSize, Math.max(256, target));
  }

  private ensureWeatherNoise(seed: number, tile: boolean): void {
    const targetSize = 512;
    this.fboWeatherNoise = this.ensureSingleFbo(this.fboWeatherNoise, targetSize, tile, false);
    if (this.weatherNoiseSeed === seed && this.weatherNoiseTile === tile) return;

    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fboWeatherNoise.fbo);
    gl.viewport(0, 0, targetSize, targetSize);
    gl.disable(gl.BLEND);
    gl.useProgram(this.progWeatherNoise);
    gl.bindVertexArray(this.emptyVao);
    gl.uniform1ui(this.loc(this.progWeatherNoise, 'uSeed'), seed >>> 0);
    gl.uniform1i(this.loc(this.progWeatherNoise, 'uTile'), tile ? 1 : 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.weatherNoiseSeed = seed;
    this.weatherNoiseTile = tile;
  }

  private ensurePipelineTargets(workRes: number, tile: boolean, isSubTile = false): void {
    const wrap = isSubTile ? false : tile;
    const sizeChanged = !this.fboTerrain || this.fboTerrain.size !== workRes;
    const fullTerrainRes = Math.min(1024, Math.max(512, workRes));
    this.fboTerrainFull = this.ensureSingleFbo(this.fboTerrainFull, fullTerrainRes, tile, false);
    this.fboTerrain = this.ensureSingleFbo(this.fboTerrain, workRes, wrap, false);
    this.fboGround = this.ensureDualFbo(this.fboGround, workRes, wrap);
    this.fboContactAO = this.ensureSingleFbo(this.fboContactAO, workRes, wrap, false);
    this.fboStones = this.ensureDualFbo(this.fboStones, workRes, wrap);
    this.fboDebris = this.ensureDualFbo(this.fboDebris, workRes, wrap);
    this.fboComposite = this.ensureSingleFbo(this.fboComposite, workRes, wrap, false);
    if (sizeChanged || isSubTile) this.layersValid = false;
  }

  private ensureAtlasTargets(quadSize: number): void {
    this.atlasQuadSize = quadSize;
    for (let i = 0; i < 4; i++) {
      this.atlasQuads[i] = this.ensureSingleFbo(this.atlasQuads[i], quadSize, false, false);
    }
    const overviewSize = Math.min(2048, quadSize);
    this.atlasOverview = this.ensureSingleFbo(this.atlasOverview, overviewSize, true, true);
  }

  private releaseAtlasTargets(): void {
    const gl = this.gl;
    for (let i = 0; i < 4; i++) {
      const q = this.atlasQuads[i];
      if (q) {
        gl.deleteTexture(q.tex);
        gl.deleteFramebuffer(q.fbo);
        this.atlasQuads[i] = null;
      }
    }
    if (this.atlasOverview) {
      gl.deleteTexture(this.atlasOverview.tex);
      gl.deleteFramebuffer(this.atlasOverview.fbo);
      this.atlasOverview = null;
    }
    if (this.atlasSplitOverview) {
      gl.deleteTexture(this.atlasSplitOverview.tex);
      gl.deleteFramebuffer(this.atlasSplitOverview.fbo);
      this.atlasSplitOverview = null;
    }
    this.atlasSplitKey = '';
    this.atlasKey = '';
    this.atlasActive = false;
    this.atlasReady = false;
    this.atlasQuadsReady = false;
  }

  private buildAtlasKey(
    style: TextureStyle,
    params: DirtParams,
    seed: number,
    tile: boolean,
    channel: InternalRenderChannel,
    anim?: AnimationRenderState
  ): string {
    const pose = anim?.active ? Math.round(anim.phase * 100000) : 'static';
    return `${style}|${seed}|${tile}|${channel}|${pose}|${JSON.stringify(params)}`;
  }

  // -------------------------------------------------------------------------
  // Cached Full-Tile Layers
  // -------------------------------------------------------------------------

  /**
   * Bring terrain, soil, stones & debris up to date for a full tile, redrawing only the layers whose
   * inputs really changed. Preview, 3D capture, loop baking and export all go through here, so none
   * of them can composite on top of layers that another one left behind.
   */
  private ensureLayers(req: LayerRequest): number {
    const { style, params, seed, tile, workRes, anim } = req;
    this.ensurePipelineTargets(workRes, tile, false);

    const rebuildAll =
      req.force ||
      !this.layersValid ||
      this.layerStyle !== style ||
      this.layerSeed !== seed ||
      this.layerTile !== tile;
    const dirty = new Set<DirtDirtyScope>();
    if (!rebuildAll) {
      for (const [key, scope] of LAYER_PARAM_SCOPES) {
        if (this.layerParams[key] !== params[key]) dirty.add(scope);
      }
    }
    const pose = debrisPoseKey(params, anim);
    const needTerrain = rebuildAll || dirty.has('terrain');
    const needGround = needTerrain || dirty.has('all-lit') || dirty.has('ground');
    // Stones and debris sample the soil color/moisture beneath them and share one contact-AO buffer
    const needObjects =
      needGround ||
      dirty.has('stones') ||
      dirty.has('debris') ||
      this.layerDebrisPose !== pose;

    let elements = 0;
    if (needTerrain) {
      this.drawTerrainInto(this.fboTerrainFull!, params, style, seed, tile, FULL_RECT);
      this.drawTerrainInto(this.fboTerrain!, params, style, seed, tile, FULL_RECT);
    }
    if (needGround) this.drawSoilBasePass(params, style, seed, tile, FULL_RECT);
    if (needObjects) {
      this.clearContactAO();
      elements += this.drawStonesPass(params, style, seed, tile, FULL_RECT);
      elements += this.drawDebrisPass(
        params,
        seed,
        tile,
        FULL_RECT,
        Boolean(anim?.active),
        anim?.phase ?? 0
      );
    }

    this.layersValid = true;
    this.layerParams = { ...params };
    this.layerStyle = style;
    this.layerSeed = seed;
    this.layerTile = tile;
    this.layerDebrisPose = pose;
    return elements;
  }

  private ensureLayersForDisplay(view: RenderViewOptions): void {
    this.ensureLayers({
      style: this.lastStyle,
      params: this.lastParams,
      seed: this.lastSeed,
      tile: this.lastTile,
      workRes: this.resolveInternalWorkRes(this.lastOutputRes),
      anim: view.anim,
    });
  }

  // -------------------------------------------------------------------------
  // Individual GPU Passes
  // -------------------------------------------------------------------------

  private drawTerrainInto(
    target: FboTarget,
    params: DirtParams,
    style: TextureStyle,
    seed: number,
    tile: boolean,
    tileRect: [number, number, number, number]
  ): void {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
    gl.viewport(0, 0, target.size, target.size);
    gl.disable(gl.BLEND);
    gl.useProgram(this.progTerrain);
    gl.bindVertexArray(this.emptyVao);

    gl.uniform1ui(this.loc(this.progTerrain, 'uSeed'), seed >>> 0);
    gl.uniform1i(this.loc(this.progTerrain, 'uTile'), tile ? 1 : 0);
    gl.uniform4f(this.loc(this.progTerrain, 'uTileRect'), tileRect[0], tileRect[1], tileRect[2], tileRect[3]);

    gl.uniform1f(this.loc(this.progTerrain, 'uLargeRelief'), params.largeTerrainRelief / 100);
    gl.uniform1f(this.loc(this.progTerrain, 'uLargeScale'), params.largeTerrainScale);
    gl.uniform1f(this.loc(this.progTerrain, 'uTerrainRelief'), params.terrainRelief / 100);
    gl.uniform1f(this.loc(this.progTerrain, 'uTerrainScale'), params.terrainScale);
    gl.uniform1f(this.loc(this.progTerrain, 'uTerrainMicroBump'), params.terrainMicroBump / 100);
    gl.uniform1f(this.loc(this.progTerrain, 'uClodDensity'), params.clodDensity / 100);
    gl.uniform1f(this.loc(this.progTerrain, 'uClodScale'), params.clodScale);
    gl.uniform1f(this.loc(this.progTerrain, 'uClodRelief'), params.clodRelief / 100);
    gl.uniform1f(this.loc(this.progTerrain, 'uCrackAmount'), params.crackAmount / 100);
    gl.uniform1f(this.loc(this.progTerrain, 'uCrackScale'), params.crackScale);
    gl.uniform1f(this.loc(this.progTerrain, 'uCrackDepth'), params.crackDepth / 100);
    gl.uniform1f(this.loc(this.progTerrain, 'uErosionRills'), params.erosionRills / 100);
    gl.uniform1f(this.loc(this.progTerrain, 'uTrailRuts'), params.trailRuts / 100);
    gl.uniform1f(this.loc(this.progTerrain, 'uCompaction'), params.compaction / 100);
    gl.uniform1f(this.loc(this.progTerrain, 'uMoisturePatches'), params.moisturePatches / 100);
    gl.uniform1f(this.loc(this.progTerrain, 'uSoilMoisture'), params.soilMoisture / 100);
    gl.uniform1f(this.loc(this.progTerrain, 'uSoilStrata'), params.soilStrata / 100);
    gl.uniform1i(this.loc(this.progTerrain, 'uStyleMode'), styleToMode(style));
    gl.uniform1f(this.loc(this.progTerrain, 'uStylizedChunkiness'), params.stylizedChunkiness / 100);

    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  private drawSoilBasePass(
    params: DirtParams,
    style: TextureStyle,
    seed: number,
    tile: boolean,
    tileRect: [number, number, number, number]
  ): void {
    const gl = this.gl;
    const fbo = this.fboGround!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.fbo);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    gl.viewport(0, 0, fbo.size, fbo.size);
    gl.disable(gl.BLEND);
    gl.useProgram(this.progSoilBase);
    gl.bindVertexArray(this.emptyVao);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.fboTerrain!.tex);
    gl.uniform1i(this.loc(this.progSoilBase, 'uTerrainTex'), 0);
    gl.uniform1ui(this.loc(this.progSoilBase, 'uSeed'), seed >>> 0);
    gl.uniform1i(this.loc(this.progSoilBase, 'uTile'), tile ? 1 : 0);
    gl.uniform4f(this.loc(this.progSoilBase, 'uTileRect'), tileRect[0], tileRect[1], tileRect[2], tileRect[3]);
    gl.uniform1f(this.loc(this.progSoilBase, 'uTexelSize'), 1.0 / fbo.size);
    gl.uniform1f(this.loc(this.progSoilBase, 'uTexRes'), fbo.size / Math.max(0.05, tileRect[2]));

    gl.uniform1i(this.loc(this.progSoilBase, 'uSoilType'), Math.round(params.soilType));
    gl.uniform1f(this.loc(this.progSoilBase, 'uSoilBrightness'), params.soilBrightness / 100);
    gl.uniform1f(this.loc(this.progSoilBase, 'uSoilWarmth'), params.soilWarmth / 50);
    gl.uniform1f(this.loc(this.progSoilBase, 'uSoilGrit'), params.soilGrit / 100);
    gl.uniform1f(this.loc(this.progSoilBase, 'uSoilMoisture'), params.soilMoisture / 100);
    gl.uniform1f(this.loc(this.progSoilBase, 'uSoilStrata'), params.soilStrata / 100);
    gl.uniform1f(this.loc(this.progSoilBase, 'uMineralSparkle'), params.mineralSparkle / 100);
    gl.uniform1f(this.loc(this.progSoilBase, 'uHumusMix'), params.humusMix / 100);
    gl.uniform1f(this.loc(this.progSoilBase, 'uOchreMix'), params.ochreMix / 100);
    gl.uniform1f(this.loc(this.progSoilBase, 'uColorVar'), params.colorVar / 100);
    gl.uniform1f(this.loc(this.progSoilBase, 'uSparseMoss'), params.sparseMoss / 100);
    gl.uniform1f(this.loc(this.progSoilBase, 'uTerrainShadow'), params.terrainShadow / 100);
    gl.uniform1f(this.loc(this.progSoilBase, 'uRootAO'), params.rootAO / 100);
    gl.uniform1f(this.loc(this.progSoilBase, 'uCompaction'), params.compaction / 100);
    gl.uniform1f(this.loc(this.progSoilBase, 'uSunAngle'), params.sunAngle);
    gl.uniform1f(this.loc(this.progSoilBase, 'uSunElevation'), params.sunElevation);
    gl.uniform1i(this.loc(this.progSoilBase, 'uStyleMode'), styleToMode(style));

    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  private clearContactAO(): void {
    const gl = this.gl;
    const fbo = this.fboContactAO!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.fbo);
    gl.viewport(0, 0, fbo.size, fbo.size);
    gl.disable(gl.BLEND);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }

  private drawStonesPass(
    params: DirtParams,
    style: TextureStyle,
    seed: number,
    tile: boolean,
    tileRect: [number, number, number, number]
  ): number {
    const gl = this.gl;
    const fbo = this.fboStones!;
    const aoFbo = this.fboContactAO!;

    // Clear stones buffer
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.fbo);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    gl.viewport(0, 0, fbo.size, fbo.size);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    const maxScale = this.constrainedGpu ? 0.65 : 1.0;
    const pebbleCount = Math.round((params.pebbleDensity / 100) * 1650 * maxScale);
    const rockCount = Math.round((params.rockDensity / 100) * 140 * maxScale);
    const total = pebbleCount + rockCount;
    if (total <= 0) {
      return 0;
    }

    gl.useProgram(this.progStones);
    gl.bindVertexArray(this.emptyVao);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.fboTerrainFull!.tex);
    gl.uniform1i(this.loc(this.progStones, 'uTerrainFullTex'), 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.fboGround!.tex0);
    gl.uniform1i(this.loc(this.progStones, 'uGroundTex'), 1);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.fboGround!.tex1);
    gl.uniform1i(this.loc(this.progStones, 'uGroundHeightTex'), 2);

    gl.uniform1ui(this.loc(this.progStones, 'uSeed'), seed >>> 0);
    gl.uniform1i(this.loc(this.progStones, 'uTile'), tile ? 1 : 0);
    gl.uniform4f(this.loc(this.progStones, 'uTileRect'), tileRect[0], tileRect[1], tileRect[2], tileRect[3]);
    gl.uniform1i(this.loc(this.progStones, 'uTotalInstances'), total);
    gl.uniform1i(this.loc(this.progStones, 'uRockStartIdx'), pebbleCount);
    gl.uniform1f(this.loc(this.progStones, 'uPebbleScale'), params.pebbleScale);
    gl.uniform1f(this.loc(this.progStones, 'uRockScale'), params.rockScale);
    gl.uniform1f(this.loc(this.progStones, 'uStoneEmbed'), params.stoneEmbed / 100);
    gl.uniform1f(this.loc(this.progStones, 'uDepthSlices'), params.depthSlices);
    gl.uniform1f(this.loc(this.progStones, 'uStylizedChunkiness'), params.stylizedChunkiness / 100);
    gl.uniform1f(this.loc(this.progStones, 'uStoneAngularity'), params.stoneAngularity / 100);
    gl.uniform1f(this.loc(this.progStones, 'uStoneColorVar'), params.stoneColorVar / 100);
    gl.uniform1f(this.loc(this.progStones, 'uSunAngle'), params.sunAngle);
    gl.uniform1f(this.loc(this.progStones, 'uSunElevation'), params.sunElevation);
    gl.uniform1f(this.loc(this.progStones, 'uShadowOpacity'), params.shadowOpacity / 100);
    gl.uniform1f(this.loc(this.progStones, 'uShadowLength'), params.shadowLength);
    gl.uniform1f(this.loc(this.progStones, 'uWetness'), params.wetness / 100);
    gl.uniform1f(this.loc(this.progStones, 'uSoilMoisture'), params.soilMoisture / 100);
    gl.uniform1i(this.loc(this.progStones, 'uStyleMode'), styleToMode(style));

    const wrapCopies = tile ? 9 : 1;
    const drawCount = total * wrapCopies;

    // Pass 0: Grounded mud collar & tight contact AO into fboContactAO (MAX blend avoids dark overlap artifacts)
    gl.bindFramebuffer(gl.FRAMEBUFFER, aoFbo.fbo);
    gl.viewport(0, 0, aoFbo.size, aoFbo.size);
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.MAX);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.uniform1i(this.loc(this.progStones, 'uPassMode'), 0);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, drawCount);

    // Pass 1: Embedded stone bodies into fboStones (standard premultiplied-over accumulation)
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.fbo);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    gl.viewport(0, 0, fbo.size, fbo.size);
    gl.blendEquation(gl.FUNC_ADD);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.uniform1i(this.loc(this.progStones, 'uPassMode'), 1);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, drawCount);

    gl.disable(gl.BLEND);
    return total;
  }

  private drawDebrisPass(
    params: DirtParams,
    seed: number,
    tile: boolean,
    tileRect: [number, number, number, number],
    animActive: boolean,
    animPhase: number
  ): number {
    const gl = this.gl;
    const fbo = this.fboDebris!;
    const aoFbo = this.fboContactAO!;

    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.fbo);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    gl.viewport(0, 0, fbo.size, fbo.size);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    const maxScale = this.constrainedGpu ? 0.65 : 1.0;
    const twigCount = Math.round((params.twigsRoots / 100) * 180 * maxScale);
    const leafCount = Math.round((params.leafLitter / 100) * 280 * maxScale);
    const sproutCount = Math.round((params.sparseGrass / 100) * 210 * maxScale);
    const total = twigCount + leafCount + sproutCount;
    if (total <= 0) {
      return 0;
    }

    gl.useProgram(this.progDebris);
    gl.bindVertexArray(this.emptyVao);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.fboTerrainFull!.tex);
    gl.uniform1i(this.loc(this.progDebris, 'uTerrainFullTex'), 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.fboGround!.tex0);
    gl.uniform1i(this.loc(this.progDebris, 'uGroundTex'), 1);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.fboGround!.tex1);
    gl.uniform1i(this.loc(this.progDebris, 'uGroundHeightTex'), 2);

    gl.uniform1ui(this.loc(this.progDebris, 'uSeed'), seed >>> 0);
    gl.uniform1i(this.loc(this.progDebris, 'uTile'), tile ? 1 : 0);
    gl.uniform4f(this.loc(this.progDebris, 'uTileRect'), tileRect[0], tileRect[1], tileRect[2], tileRect[3]);
    gl.uniform1i(this.loc(this.progDebris, 'uTotalInstances'), total);
    gl.uniform1i(this.loc(this.progDebris, 'uLeafStartIdx'), twigCount);
    gl.uniform1i(this.loc(this.progDebris, 'uSproutStartIdx'), twigCount + leafCount);
    gl.uniform1f(this.loc(this.progDebris, 'uDebrisScale'), params.debrisScale);
    gl.uniform1f(this.loc(this.progDebris, 'uDebrisClustering'), params.debrisClustering / 100);
    gl.uniform1f(this.loc(this.progDebris, 'uDebrisShadow'), params.debrisShadow / 100);
    gl.uniform1f(this.loc(this.progDebris, 'uSunAngle'), params.sunAngle);
    gl.uniform1f(this.loc(this.progDebris, 'uSunElevation'), params.sunElevation);
    gl.uniform1f(this.loc(this.progDebris, 'uShadowLength'), params.shadowLength);
    gl.uniform1f(this.loc(this.progDebris, 'uWetness'), params.wetness / 100);
    gl.uniform1f(this.loc(this.progDebris, 'uSoilMoisture'), params.soilMoisture / 100);
    gl.uniform1i(this.loc(this.progDebris, 'uAnimActive'), animActive ? 1 : 0);
    gl.uniform1f(this.loc(this.progDebris, 'uAnimPhase'), animPhase);
    gl.uniform1f(this.loc(this.progDebris, 'uAnimDebrisSway'), params.animDebrisSway / 100);

    const wrapCopies = tile ? 9 : 1;
    const drawCount = total * wrapCopies;

    // Pass 0: Tight grounded contact AO into fboContactAO (MAX blend)
    gl.bindFramebuffer(gl.FRAMEBUFFER, aoFbo.fbo);
    gl.viewport(0, 0, aoFbo.size, aoFbo.size);
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.MAX);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.uniform1i(this.loc(this.progDebris, 'uPassMode'), 0);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, drawCount);

    // Pass 1: Embedded twigs, leaves & sprouts into fboDebris
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.fbo);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    gl.viewport(0, 0, fbo.size, fbo.size);
    gl.blendEquation(gl.FUNC_ADD);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.uniform1i(this.loc(this.progDebris, 'uPassMode'), 1);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, drawCount);

    gl.disable(gl.BLEND);
    return total;
  }

  private drawCompositePass(
    params: DirtParams,
    style: TextureStyle,
    seed: number,
    tile: boolean,
    tileRect: [number, number, number, number],
    view: RenderViewOptions
  ): void {
    // Ensure cached 512×512 Grass-coherent weather noise LUT is up to date BEFORE binding fboComposite
    this.ensureWeatherNoise(seed, tile);

    const gl = this.gl;
    const fbo = this.fboComposite!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.fbo);
    gl.viewport(0, 0, fbo.size, fbo.size);
    gl.disable(gl.BLEND);
    gl.useProgram(this.progComposite);
    gl.bindVertexArray(this.emptyVao);

    const bindTex = (unit: number, name: string, tex: WebGLTexture) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.uniform1i(this.loc(this.progComposite, name), unit);
    };

    bindTex(0, 'uGroundTex', this.fboGround!.tex0);
    bindTex(1, 'uGroundHeightTex', this.fboGround!.tex1);
    bindTex(2, 'uContactAoTex', this.fboContactAO!.tex);
    bindTex(3, 'uStonesTex', this.fboStones!.tex0);
    bindTex(4, 'uStonesMetaTex', this.fboStones!.tex1);
    bindTex(5, 'uDebrisTex', this.fboDebris!.tex0);
    bindTex(6, 'uDebrisMetaTex', this.fboDebris!.tex1);
    bindTex(7, 'uWeatherNoiseTex', this.fboWeatherNoise!.tex);
    bindTex(8, 'uTerrainFullTex', this.fboTerrainFull!.tex);

    gl.uniform1ui(this.loc(this.progComposite, 'uSeed'), seed >>> 0);
    gl.uniform1i(this.loc(this.progComposite, 'uTile'), tile ? 1 : 0);
    gl.uniform4f(this.loc(this.progComposite, 'uTileRect'), tileRect[0], tileRect[1], tileRect[2], tileRect[3]);
    gl.uniform1f(this.loc(this.progComposite, 'uTexelSize'), 1.0 / fbo.size);
    gl.uniform1f(this.loc(this.progComposite, 'uTexRes'), fbo.size / Math.max(0.05, tileRect[2]));

    const ch: InternalRenderChannel | PbrMapChannel =
      view.internalChannelOverride ?? view.mapChannel ?? 'albedo';
    gl.uniform1i(this.loc(this.progComposite, 'uChannelMode'), channelToMode(ch));
    gl.uniform1i(this.loc(this.progComposite, 'uStyleMode'), styleToMode(style));

    gl.uniform1f(this.loc(this.progComposite, 'uHueShift'), params.hueShift);
    gl.uniform1f(this.loc(this.progComposite, 'uSaturation'), params.saturation / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uBrightness'), params.brightness / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uCreviceContrast'), params.creviceContrast / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uTipClamp'), params.tipClamp / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uTipSpecular'), params.tipSpecular / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uSunAngle'), params.sunAngle);
    gl.uniform1f(this.loc(this.progComposite, 'uSunElevation'), params.sunElevation);
    gl.uniform1f(
      this.loc(this.progComposite, 'uReliefAmt'),
      Math.min(1.0, (params.largeTerrainRelief * 0.55 + params.terrainRelief * 0.65) / 100)
    );
    gl.uniform1f(this.loc(this.progComposite, 'uMacroShade'), params.macroShade / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uRootAO'), params.rootAO / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uSoilMoisture'), params.soilMoisture / 100);

    gl.uniform1f(this.loc(this.progComposite, 'uWetness'), params.wetness / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uRainPuddles'), params.rainPuddles / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uPuddleRipples'), params.puddleRipples / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uDewDrops'), params.dewDrops / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uFrostSnow'), params.frostSnow / 100);

    const anim: AnimationRenderState | undefined = view.anim;
    gl.uniform1i(this.loc(this.progComposite, 'uAnimActive'), anim?.active ? 1 : 0);
    gl.uniform1f(this.loc(this.progComposite, 'uAnimPhase'), anim?.phase ?? 0);
    gl.uniform1f(this.loc(this.progComposite, 'uAnimDustDrift'), params.animDustDrift / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uAnimDustDir'), params.animDustDir);
    gl.uniform1f(this.loc(this.progComposite, 'uAnimCloudDrift'), params.animCloudDrift / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uAnimRippleLoop'), params.animRippleLoop / 100);

    gl.uniform1i(this.loc(this.progComposite, 'uOilBrushType'), Math.round(params.oilBrushType));
    gl.uniform1i(this.loc(this.progComposite, 'uOilPaintStyle'), Math.round(params.oilPaintStyle));
    gl.uniform1f(this.loc(this.progComposite, 'uOilBrushScale'), params.oilBrushScale);
    gl.uniform1f(this.loc(this.progComposite, 'uOilBlend'), params.oilBlend / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uOilWetness'), params.oilWetness / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uOilSmudge'), params.oilSmudge / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uOilImpasto'), params.oilImpasto / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uOilToneSteps'), params.oilToneSteps / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uOilColorJitter'), params.oilColorJitter / 100);

    gl.uniform1i(this.loc(this.progComposite, 'uStylizedLook'), Math.round(params.stylizedLook));
    gl.uniform1f(this.loc(this.progComposite, 'uStylizedBands'), params.stylizedBands);
    gl.uniform1f(this.loc(this.progComposite, 'uStylizedBandSoftness'), params.stylizedBandSoftness / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uStylizedOutline'), params.stylizedOutline / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uStylizedHueShift'), params.stylizedHueShift / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uStylizedSimplify'), params.stylizedSimplify / 100);
    gl.uniform1f(this.loc(this.progComposite, 'uStylizedRimPop'), params.stylizedRimPop / 100);

    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  // -------------------------------------------------------------------------
  // Seamless Padded Chunked 8K (8192×8192) Atlas Builder (4 × 4096px Quads)
  // -------------------------------------------------------------------------

  private blitCroppedChunkInto(
    srcTex: WebGLTexture,
    srcUvRect: [number, number, number, number],
    dstFbo: WebGLFramebuffer,
    dstX: number,
    dstY: number,
    dstW: number,
    dstH: number
  ): void {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, dstFbo);
    gl.viewport(dstX, dstY, dstW, dstH);
    gl.disable(gl.BLEND);
    gl.useProgram(this.progCropBlit);
    gl.bindVertexArray(this.emptyVao);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, srcTex);
    gl.uniform1i(this.loc(this.progCropBlit, 'uSrcTex'), 0);
    gl.uniform4f(
      this.loc(this.progCropBlit, 'uSrcUvRect'),
      srcUvRect[0],
      srcUvRect[1],
      srcUvRect[2],
      srcUvRect[3]
    );
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  /** Composite one channel of the current full-tile layers into a mipmapped overview target. */
  private compositeIntoOverview(
    target: FboTarget,
    style: TextureStyle,
    params: DirtParams,
    seed: number,
    tile: boolean,
    channel: PbrMapChannel,
    anim?: AnimationRenderState
  ): void {
    const gl = this.gl;
    this.ensureLayers({ style, params, seed, tile, workRes: target.size, anim });
    this.drawCompositePass(params, style, seed, tile, FULL_RECT, {
      tileGrid: 1,
      showSeams: false,
      mapChannel: channel,
      anim,
    });
    this.blitCroppedChunkInto(
      this.fboComposite!.tex,
      FULL_RECT,
      target.fbo,
      0,
      0,
      target.size,
      target.size
    );
    gl.bindTexture(gl.TEXTURE_2D, target.tex);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  /** Keep the split-compare overview (right half of the 8K wipe) in sync with the live settings */
  private ensureSplitOverview(view: RenderViewOptions): void {
    if (!view.splitChannel || !this.atlasOverview) return;
    const key = this.buildAtlasKey(
      this.lastStyle,
      this.lastParams,
      this.lastSeed,
      this.lastTile,
      view.splitChannel,
      view.anim
    );
    if (this.atlasSplitKey === key && this.atlasSplitOverview) return;
    this.atlasSplitOverview = this.ensureSingleFbo(
      this.atlasSplitOverview,
      this.atlasOverview.size,
      true,
      true
    );
    this.compositeIntoOverview(
      this.atlasSplitOverview,
      this.lastStyle,
      this.lastParams,
      this.lastSeed,
      this.lastTile,
      view.splitChannel,
      view.anim
    );
    this.atlasSplitKey = key;
  }

  /**
   * Renders a full 8K (8192×8192) (or 4096px on constrained GPUs) texture via 16 padded chunks.
   * Each chunk's halo covers the widest neighbor sample of the active style, so normals, painterly
   * strokes and stylized outlines match across chunk borders.
   *
   * With `visible`, the mipmapped overview is shown first and the quads become the live 8K view.
   * Exports pass false: they only borrow the quads and leave the on-screen overview alone.
   */
  private async renderPadded8kAtlas(job: {
    params: DirtParams;
    style: TextureStyle;
    seed: number;
    tile: boolean;
    view: RenderViewOptions;
    visible: boolean;
    onProgress?: (pct: number) => void;
    isCancelled?: () => boolean;
  }): Promise<boolean> {
    const { params, style, seed, tile, view, visible, onProgress, isCancelled } = job;
    const channel: InternalRenderChannel =
      view.internalChannelOverride ?? view.mapChannel ?? 'albedo';
    const quadSize = this.maxTextureSize >= 4096 ? 4096 : 2048;
    const chunksPerQuadAxis = 2; // 2×2 chunks per quadrant = 4×4 = 16 chunks total
    const innerSize = quadSize / chunksPerQuadAxis; // 2048px (or 1024px on mobile)
    const totalChunksAxis = chunksPerQuadAxis * 2; // 4
    const totalRes = quadSize * 2; // 8192 (or 4096 on mobile)
    const padPx = computeChunkHaloPx(style, params, totalRes, 24);
    const paddedSize = innerSize + padPx * 2;

    this.ensureAtlasTargets(quadSize);
    this.atlasActive = true;
    this.atlasQuadsReady = false;
    this.atlasKey = '';

    if (visible) {
      this.lastParams = { ...params };
      this.lastSeed = seed;
      this.lastTile = tile;
      this.lastStyle = style;
      this.lastOutputRes = 8192;
      this.lastView = { ...view };
      this.bakedOnScreenIdx = -1;
      // The mipmapped 2048px overview comes first so the 8K viewport updates immediately
      this.compositeIntoOverview(
        this.atlasOverview!,
        style,
        params,
        seed,
        tile,
        view.mapChannel ?? 'albedo',
        view.anim
      );
      this.ensureSplitOverview(view);
      this.atlasReady = true;
      this.presentAtlasToCanvas(view);
    }

    // Now render 16 seamless padded chunks into the 4 × 4096px GPU quadrants
    const padUv = padPx / totalRes;
    const innerUv = innerSize / totalRes;
    const spanUv = paddedSize / totalRes;
    const cropU0 = padPx / paddedSize;
    const cropSpan = innerSize / paddedSize;
    const totalChunks = totalChunksAxis * totalChunksAxis;
    let done = 0;

    for (let cy = 0; cy < totalChunksAxis; cy++) {
      for (let cx = 0; cx < totalChunksAxis; cx++) {
        if (this.disposed || this.gl.isContextLost() || isCancelled?.()) return false;

        // First chunk, or a 3D/split capture resized the shared layer targets between two chunks
        if (this.layersValid || !this.fboTerrain || this.fboTerrain.size !== paddedSize) {
          this.ensurePipelineTargets(paddedSize, tile, true);
          this.drawTerrainInto(this.fboTerrainFull!, params, style, seed, tile, FULL_RECT);
        }

        const rect: [number, number, number, number] = [
          cx * innerUv - padUv,
          cy * innerUv - padUv,
          spanUv,
          spanUv,
        ];
        this.drawChunkLayers(params, style, seed, tile, rect, view.anim);
        this.drawCompositePass(params, style, seed, tile, rect, {
          ...view,
          internalChannelOverride: channel,
          tileGrid: 1,
          showSeams: false,
        });

        const qx = cx >= chunksPerQuadAxis ? 1 : 0;
        const qy = cy >= chunksPerQuadAxis ? 1 : 0;
        this.blitCroppedChunkInto(
          this.fboComposite!.tex,
          [cropU0, cropU0, cropSpan, cropSpan],
          this.atlasQuads[qy * 2 + qx]!.fbo,
          (cx % chunksPerQuadAxis) * innerSize,
          (cy % chunksPerQuadAxis) * innerSize,
          innerSize,
          innerSize
        );

        done++;
        onProgress?.(Math.round((done / totalChunks) * 100));
        // Yield every chunk so UI progress & cancel stay responsive
        await nextFrame();
      }
    }
    if (this.disposed || this.gl.isContextLost() || isCancelled?.()) return false;

    if (visible) {
      this.atlasQuadsReady = true;
      this.atlasKey = this.buildAtlasKey(style, params, seed, tile, channel, view.anim);
    }
    return true;
  }

  private drawChunkLayers(
    params: DirtParams,
    style: TextureStyle,
    seed: number,
    tile: boolean,
    rect: [number, number, number, number],
    anim?: AnimationRenderState
  ): void {
    this.drawTerrainInto(this.fboTerrain!, params, style, seed, tile, rect);
    this.drawSoilBasePass(params, style, seed, tile, rect);
    this.clearContactAO();
    this.drawStonesPass(params, style, seed, tile, rect);
    this.drawDebrisPass(params, seed, tile, rect, Boolean(anim?.active), anim?.phase ?? 0);
  }

  // -------------------------------------------------------------------------
  // Viewport Presentation (<= 4K direct & 8K hardware-zoomed atlas)
  // -------------------------------------------------------------------------

  private resizeCanvas(width: number, height: number): void {
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
  }

  /** Draw a full-tile texture (with tile grid, seams & minification) into the canvas or an FBO. */
  private drawPresent(options: {
    tex: WebGLTexture;
    srcRes: number;
    outputRes: number;
    view: Pick<RenderViewOptions, 'tileGrid' | 'showSeams'>;
    isNormalMap: boolean;
    target: WebGLFramebuffer | null;
    targetSize: number;
    hasMipmaps?: boolean;
    /** Horizontal [start, end) range in target pixels */
    clipX?: [number, number];
  }): void {
    const gl = this.gl;
    const { tex, srcRes, outputRes, view, target, targetSize, clipX } = options;
    const pixelDownsample = outputRes <= 384 && srcRes > outputRes * 1.01;
    const minified = pixelDownsample || srcRes * view.tileGrid > targetSize * 1.01;

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(
      gl.TEXTURE_2D,
      gl.TEXTURE_MIN_FILTER,
      minified ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR
    );
    if (minified && !options.hasMipmaps) gl.generateMipmap(gl.TEXTURE_2D);

    gl.bindFramebuffer(gl.FRAMEBUFFER, target);
    gl.viewport(0, 0, targetSize, targetSize);
    gl.disable(gl.BLEND);
    gl.useProgram(this.progPresent);
    gl.bindVertexArray(this.emptyVao);

    gl.uniform1i(this.loc(this.progPresent, 'uTex'), 0);
    gl.uniform1f(this.loc(this.progPresent, 'uTileGrid'), view.tileGrid);
    gl.uniform1i(this.loc(this.progPresent, 'uShowSeams'), view.showSeams ? 1 : 0);
    gl.uniform1i(this.loc(this.progPresent, 'uUseMipDownsample'), pixelDownsample ? 1 : 0);
    gl.uniform1i(
      this.loc(this.progPresent, 'uIsNormalMap'),
      options.isNormalMap && minified ? 1 : 0
    );
    gl.uniform1f(this.loc(this.progPresent, 'uSrcRes'), srcRes);
    gl.uniform1f(this.loc(this.progPresent, 'uOutRes'), outputRes);
    gl.uniform1f(this.loc(this.progPresent, 'uCanvasSize'), targetSize);

    if (clipX) {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(clipX[0], 0, Math.max(0, clipX[1] - clipX[0]), targetSize);
    }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  /** Composite the current layers and show them (<= 4K), wiping between two maps when comparing. */
  private presentLiveView(view: RenderViewOptions): void {
    const size = Math.min(this.maxTextureSize, Math.max(256, this.lastOutputRes));
    this.resizeCanvas(size, size);

    const drawChannel = (channel: PbrMapChannel, clipX?: [number, number]) => {
      this.drawCompositePass(
        this.lastParams,
        this.lastStyle,
        this.lastSeed,
        this.lastTile,
        FULL_RECT,
        { ...view, mapChannel: channel }
      );
      this.drawPresent({
        tex: this.fboComposite!.tex,
        srcRes: this.fboComposite!.size,
        outputRes: this.lastOutputRes,
        view,
        isNormalMap: channel === 'normal',
        target: null,
        targetSize: size,
        clipX,
      });
    };

    const primary = view.mapChannel ?? 'albedo';
    if (!view.splitChannel) {
      drawChannel(primary);
      return;
    }
    const splitPx = Math.round((view.splitPos ?? 0.5) * size);
    drawChannel(primary, [0, splitPx]);
    drawChannel(view.splitChannel, [splitPx, size]);
  }

  /** Draw the 8K stage through the viewport camera. `forced` replaces the atlas by one texture. */
  private drawStage(
    view: Pick<RenderViewOptions, 'tileGrid' | 'showSeams'>,
    forced: { tex: WebGLTexture; size: number } | null,
    clipFromStageX?: number
  ): void {
    const gl = this.gl;
    const cam = this.viewportCamera;
    const maxCanvasDim = this.constrainedGpu ? 2048 : 3840;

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
    this.resizeCanvas(canvasW, canvasH);

    const width = gl.drawingBufferWidth;
    const height = gl.drawingBufferHeight;
    const prog = this.progAtlasPresent;
    const overview = forced ?? this.atlasOverview;

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);
    gl.disable(gl.BLEND);
    gl.useProgram(prog);
    gl.bindVertexArray(this.emptyVao);

    for (let i = 0; i < 4; i++) {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(gl.TEXTURE_2D, this.atlasQuads[i]?.tex ?? overview?.tex ?? null);
      gl.uniform1i(this.loc(prog, `uQuad${i}`), i);
    }
    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D, overview?.tex ?? null);
    gl.uniform1i(this.loc(prog, 'uOverview'), 4);

    gl.uniform4f(this.loc(prog, 'uCamRect'), uMin, vMin, uSpan, vSpan);
    gl.uniform2f(this.loc(prog, 'uViewportPx'), width, height);
    gl.uniform1f(this.loc(prog, 'uAtlasRes'), this.atlasQuadSize * 2);
    gl.uniform1f(this.loc(prog, 'uQuadRes'), this.atlasQuadSize);
    gl.uniform1f(this.loc(prog, 'uOverviewRes'), overview?.size ?? 2048);
    gl.uniform1f(this.loc(prog, 'uTileGrid'), view.tileGrid);
    gl.uniform1i(this.loc(prog, 'uShowSeams'), view.showSeams ? 1 : 0);
    gl.uniform1i(this.loc(prog, 'uForceOverview'), forced || !this.atlasQuadsReady ? 1 : 0);
    gl.uniform1i(this.loc(prog, 'uHasOverview'), overview ? 1 : 0);

    if (clipFromStageX !== undefined) {
      const clipPx = Math.round(((clipFromStageX - uMin) / uSpan) * width);
      const start = Math.max(0, Math.min(width, clipPx));
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(start, 0, width - start, height);
    }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.disable(gl.SCISSOR_TEST);
  }

  private presentAtlasToCanvas(view: RenderViewOptions): void {
    if (!this.atlasReady) return;
    this.drawStage(view, null);
    if (view.splitChannel && this.atlasSplitOverview) {
      this.drawStage(view, this.atlasSplitOverview, view.splitPos ?? 0.5);
    }
  }

  public setViewportCamera(cam: ViewportCameraState | null): void {
    this.viewportCamera = cam;
    if (this.disposed || this.gl.isContextLost()) return;
    if (this.bakedOnScreenIdx >= 0) {
      this.presentBakedFrame(this.bakedOnScreenIdx, this.bakedView);
    } else if (this.lastOutputRes > 4096 && this.atlasActive) {
      this.presentAtlasToCanvas(this.lastView);
    }
  }

  /**
   * Show the last render with different view settings (map, tile grid, seams, split).
   * Returns false when the 8K quads hold another map and a new render is required.
   */
  public compositeToCanvas(view: RenderViewOptions): boolean {
    if (this.disposed || this.gl.isContextLost()) return true;
    const channelChanged = this.lastView.mapChannel !== view.mapChannel;

    if (this.lastOutputRes > 4096) {
      if (!this.atlasActive || !this.atlasReady) return true;
      if (channelChanged) return false;
      this.lastView = { ...view };
      this.bakedOnScreenIdx = -1;
      this.ensureSplitOverview(view);
      this.presentAtlasToCanvas(view);
      return true;
    }

    this.lastView = { ...view };
    if (!this.fboComposite) return true;
    this.bakedOnScreenIdx = -1;
    this.ensureLayersForDisplay(view);
    this.presentLiveView(view);
    return true;
  }

  public renderDirty(opts: DirtIncrementalRenderOptions): RenderHandle {
    this.cancelActiveRender?.();
    const startMs = performance.now();
    let settled = false;

    const settle = () => {
      settled = true;
      if (this.cancelActiveRender === cancel) this.cancelActiveRender = null;
    };
    const cancel = () => {
      if (settled) return;
      settle();
      cancelFrame();
      opts.onCancel?.();
    };
    const complete = (elements: number) => {
      settle();
      opts.onProgress?.({
        label: 'Done',
        pct: 100,
        renderedBlades: elements,
        totalBlades: elements,
      });
      opts.onComplete?.(performance.now() - startMs, elements);
    };

    const renderAtlas = async () => {
      const { params, style, seed, tile, view } = opts;
      const key = this.buildAtlasKey(
        style,
        params,
        seed,
        tile,
        view.mapChannel ?? 'albedo',
        view.anim
      );
      if (opts.scope !== 'all' && this.atlasQuadsReady && this.atlasKey === key) {
        this.lastView = { ...view };
        this.bakedOnScreenIdx = -1;
        this.ensureSplitOverview(view);
        this.presentAtlasToCanvas(view);
        complete(16);
        return;
      }
      const ok = await this.renderPadded8kAtlas({
        params,
        style,
        seed,
        tile,
        view,
        visible: true,
        onProgress: (pct) => {
          if (settled) return;
          opts.onProgress?.({
            label: 'Rendering 8K Dirt',
            pct,
            renderedBlades: Math.round((pct / 100) * 16),
            totalBlades: 16,
          });
        },
        isCancelled: () => settled,
      });
      if (settled) return;
      if (!ok) {
        cancel();
        return;
      }
      if (this.bakedOnScreenIdx < 0) this.presentAtlasToCanvas(this.lastView);
      complete(16);
    };

    const cancelFrame = scheduleFrame(() => {
      if (this.disposed || this.gl.isContextLost()) {
        cancel();
        return;
      }
      if (opts.resolution > 4096) {
        void renderAtlas();
        return;
      }

      if (this.atlasActive) this.releaseAtlasTargets();
      const elements = this.ensureLayers({
        style: opts.style,
        params: opts.params,
        seed: opts.seed,
        tile: opts.tile,
        workRes: this.resolveInternalWorkRes(opts.resolution, opts.workResolution),
        anim: opts.view.anim,
        force: opts.scope === 'all',
      });
      this.lastParams = { ...opts.params };
      this.lastSeed = opts.seed;
      this.lastTile = opts.tile;
      this.lastStyle = opts.style;
      this.lastOutputRes = opts.resolution;
      this.lastView = { ...opts.view };
      this.bakedOnScreenIdx = -1;
      this.presentLiveView(opts.view);
      complete(elements);
    });

    this.cancelActiveRender = cancel;
    return { cancel };
  }

  // -------------------------------------------------------------------------
  // CPU Snapshots (3D preview, blend library, thumbnails & A/B compare)
  // -------------------------------------------------------------------------

  /** Minify a texture on the GPU, then read back only the small result as a 2D canvas. */
  private readTextureToCanvas(options: {
    tex: WebGLTexture;
    srcRes: number;
    outputRes: number;
    outSize: number;
    isNormalMap: boolean;
    hasMipmaps?: boolean;
    view?: Pick<RenderViewOptions, 'tileGrid' | 'showSeams'>;
  }): HTMLCanvasElement {
    const gl = this.gl;
    const { outSize } = options;
    this.fboSnapshot = this.ensureSingleFbo(this.fboSnapshot, outSize, false, false);
    this.drawPresent({
      ...options,
      view: options.view ?? { tileGrid: 1, showSeams: false },
      target: this.fboSnapshot.fbo,
      targetSize: outSize,
    });

    const pixels = new Uint8Array(outSize * outSize * 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fboSnapshot.fbo);
    gl.readPixels(0, 0, outSize, outSize, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    const canvas = document.createElement('canvas');
    canvas.width = outSize;
    canvas.height = outSize;
    const ctx = canvas.getContext('2d', { alpha: false });
    if (!ctx) throw new Error('Could not create a 2D canvas for the texture snapshot.');
    const image = ctx.createImageData(outSize, outSize);
    const rowBytes = outSize * 4;
    for (let y = 0; y < outSize; y++) {
      const srcRow = (outSize - 1 - y) * rowBytes;
      image.data.set(pixels.subarray(srcRow, srcRow + rowBytes), y * rowBytes);
    }
    ctx.putImageData(image, 0, 0);
    return canvas;
  }

  /** Capture all 5 maps without touching the visible canvas. */
  public capturePbrMapsFor3D(
    style: TextureStyle,
    params: DirtParams,
    resolution: TextureResolution,
    seed: number,
    tile: boolean,
    anim?: AnimationRenderState,
    snapshotSize = 1024
  ): PbrSnapshotSet | null {
    if (this.disposed || this.gl.isContextLost()) return null;
    const outSize = Math.min(snapshotSize, resolution);
    // 8K keeps its layers in chunks, so the snapshot gets its own small full-tile render
    const workRes =
      resolution > 4096 ? Math.max(512, outSize) : this.resolveInternalWorkRes(resolution);
    this.ensureLayers({ style, params, seed, tile, workRes, anim });

    const out = {} as PbrSnapshotSet;
    for (const channel of PBR_CHANNELS) {
      this.drawCompositePass(params, style, seed, tile, FULL_RECT, {
        tileGrid: 1,
        showSeams: false,
        mapChannel: channel,
        anim,
      });
      out[channel] = this.readTextureToCanvas({
        tex: this.fboComposite!.tex,
        srcRes: this.fboComposite!.size,
        outputRes: resolution,
        outSize,
        isNormalMap: channel === 'normal',
      });
    }
    return out;
  }

  public renderSnapshot(
    params: DirtParams,
    style: TextureStyle,
    seed: number,
    tile: boolean,
    size: TextureResolution
  ): PbrSnapshotSet | null {
    return this.capturePbrMapsFor3D(style, params, size, seed, tile, undefined, size);
  }

  /** Single-tile color thumbnail of the displayed texture, whatever map or tile grid is showing. */
  public captureColorThumbnail(size: number): HTMLCanvasElement | null {
    if (this.disposed || this.gl.isContextLost() || !this.fboComposite) return null;
    const anim = this.lastView.anim;
    const workRes =
      this.lastOutputRes > 4096 ? 512 : this.resolveInternalWorkRes(this.lastOutputRes);
    this.ensureLayers({
      style: this.lastStyle,
      params: this.lastParams,
      seed: this.lastSeed,
      tile: this.lastTile,
      workRes,
      anim,
    });
    this.drawCompositePass(
      this.lastParams,
      this.lastStyle,
      this.lastSeed,
      this.lastTile,
      FULL_RECT,
      { tileGrid: 1, showSeams: false, mapChannel: 'albedo', anim }
    );
    return this.readTextureToCanvas({
      tex: this.fboComposite.tex,
      srcRes: this.fboComposite.size,
      outputRes: this.lastOutputRes,
      outSize: size,
      isNormalMap: false,
    });
  }

  /** Unsplit capture of the current stage (tile grid included) for the A/B compare reference. */
  public captureSnapshotDataUrl(maxDim = 1024): string | null {
    if (this.disposed || this.gl.isContextLost()) return null;
    const view = this.lastView;
    const channel = view.mapChannel ?? 'albedo';
    let source: { tex: WebGLTexture; size: number; hasMipmaps: boolean };

    if (this.bakedOnScreenIdx >= 0) {
      source = {
        tex: this.bakedFrames[this.bakedOnScreenIdx],
        size: this.bakedFrameSize,
        hasMipmaps: true,
      };
    } else if (this.lastOutputRes > 4096) {
      if (!this.atlasOverview || !this.atlasReady) return null;
      source = { tex: this.atlasOverview.tex, size: this.atlasOverview.size, hasMipmaps: true };
    } else {
      if (!this.fboComposite) return null;
      this.ensureLayersForDisplay(view);
      this.drawCompositePass(
        this.lastParams,
        this.lastStyle,
        this.lastSeed,
        this.lastTile,
        FULL_RECT,
        { ...view, mapChannel: channel }
      );
      source = { tex: this.fboComposite.tex, size: this.fboComposite.size, hasMipmaps: false };
    }

    const canvas = this.readTextureToCanvas({
      tex: source.tex,
      srcRes: source.size,
      outputRes: this.lastOutputRes,
      outSize: Math.min(maxDim, Math.max(256, this.lastOutputRes)),
      isNormalMap: channel === 'normal',
      hasMipmaps: source.hasMipmaps,
      view,
    });
    return canvas.toDataURL('image/png');
  }

  // -------------------------------------------------------------------------
  // GPU-Resident Animation Loop
  // -------------------------------------------------------------------------

  public clearBakedAnimation(): void {
    if (!this.gl.isContextLost()) {
      for (const tex of this.bakedFrames) this.gl.deleteTexture(tex);
    }
    this.bakedFrames = [];
    this.bakedFrameSize = 0;
    this.bakedOnScreenIdx = -1;
  }

  public getBakedFrameCount(): number {
    return this.bakedFrames.length;
  }

  /** Largest loop resolution whose mipmapped frames fit the VRAM budget */
  private chooseBakeSize(resolution: TextureResolution, frameCount: number): number {
    const budget = (this.constrainedGpu ? 160 : 1200) * 1024 * 1024;
    let size = this.resolveInternalWorkRes(resolution);
    while (size > 512 && frameCount * size * size * 4 * 1.34 > budget) {
      size = Math.max(512, Math.round(size / 2));
    }
    return size;
  }

  /**
   * Bake a seamless loop straight into GPU textures. Only the debris layer is redrawn per frame
   * (and only when it sways); everything else animates in the compositor.
   */
  public async bakeAnimationLoop(
    opts: DirtBakeAnimationOptions
  ): Promise<{ frameCount: number; resolution: number } | null> {
    if (this.disposed || this.gl.isContextLost()) return null;
    this.cancelActiveRender?.();
    this.clearBakedAnimation();

    const gl = this.gl;
    const { style, params, seed, tile, frameCount, view, onProgress, isCancelled } = opts;
    const splitChannel = view.splitChannel ?? null;
    let size = this.chooseBakeSize(opts.resolution, frameCount);
    let frames: WebGLTexture[] = [];
    const discard = () => {
      for (const tex of frames) gl.deleteTexture(tex);
      frames = [];
    };

    for (let i = 0; i < frameCount; i++) {
      if (this.disposed || gl.isContextLost() || isCancelled?.()) {
        discard();
        return null;
      }

      while (gl.getError() !== gl.NO_ERROR) {
        // Drain older errors so the allocation check below is reliable
      }
      const tex = this.createTexture(size, true, tile, true);
      frames.push(tex);
      if (gl.getError() === gl.OUT_OF_MEMORY) {
        discard();
        if (size <= 512) return null;
        size = Math.max(512, Math.round(size / 2));
        i = -1;
        continue;
      }

      const anim: AnimationRenderState = { active: true, phase: i / frameCount };
      this.ensureLayers({ style, params, seed, tile, workRes: size, anim });
      const drawChannel = (mapChannel: PbrMapChannel) =>
        this.drawCompositePass(params, style, seed, tile, FULL_RECT, {
          tileGrid: 1,
          showSeams: false,
          mapChannel,
          anim,
        });
      drawChannel(view.mapChannel ?? 'albedo');
      if (splitChannel) {
        const splitPx = Math.round((view.splitPos ?? 0.5) * size);
        gl.enable(gl.SCISSOR_TEST);
        gl.scissor(splitPx, 0, size - splitPx, size);
        drawChannel(splitChannel);
        gl.disable(gl.SCISSOR_TEST);
      }

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fboComposite!.fbo);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 0, 0, size, size);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);

      onProgress?.({
        frame: i + 1,
        totalFrames: frameCount,
        pct: Math.round(((i + 1) / frameCount) * 100),
      });
      await nextFrame();
    }

    if (this.disposed || gl.isContextLost() || isCancelled?.()) {
      discard();
      return null;
    }
    this.bakedFrames = frames;
    this.bakedFrameSize = size;
    this.bakedIsNormalMap = view.mapChannel === 'normal' && !splitChannel;
    return { frameCount, resolution: Math.min(opts.resolution, size) };
  }

  public async bakePbrAnimationLoop(
    opts: DirtBakePbrAnimationOptions
  ): Promise<{ frames: PbrSnapshotSet[]; resolution: number } | null> {
    if (this.disposed || this.gl.isContextLost()) return null;
    this.cancelActiveRender?.();
    const { style, params, seed, tile, frameCount, onProgress, isCancelled } = opts;
    const outSize = Math.min(this.constrainedGpu ? 512 : 768, opts.resolution);
    const workRes = Math.max(512, outSize);

    const frames: PbrSnapshotSet[] = [];
    for (let i = 0; i < frameCount; i++) {
      if (this.disposed || this.gl.isContextLost() || isCancelled?.()) return null;
      const anim: AnimationRenderState = { active: true, phase: i / frameCount };
      this.ensureLayers({ style, params, seed, tile, workRes, anim });
      const set = {} as PbrSnapshotSet;
      for (const channel of PBR_CHANNELS) {
        this.drawCompositePass(params, style, seed, tile, FULL_RECT, {
          tileGrid: 1,
          showSeams: false,
          mapChannel: channel,
          anim,
        });
        set[channel] = this.readTextureToCanvas({
          tex: this.fboComposite!.tex,
          srcRes: workRes,
          outputRes: outSize,
          outSize,
          isNormalMap: channel === 'normal',
        });
      }
      frames.push(set);
      onProgress?.({
        frame: i + 1,
        totalFrames: frameCount,
        pct: Math.round(((i + 1) / frameCount) * 100),
      });
      await nextFrame();
    }
    return { frames, resolution: outSize };
  }

  public presentBakedFrame(
    frameIndex: number,
    view: { tileGrid: TileGridSize; showSeams: boolean }
  ): boolean {
    const tex = this.bakedFrames[frameIndex];
    if (!tex || this.disposed || this.gl.isContextLost()) return false;
    this.bakedOnScreenIdx = frameIndex;
    this.bakedView = { tileGrid: view.tileGrid, showSeams: view.showSeams };

    if (this.lastOutputRes > 4096) {
      this.drawStage(view, { tex, size: this.bakedFrameSize });
      return true;
    }

    const size = this.chooseBakedCanvasSize(view.tileGrid);
    this.resizeCanvas(size, size);
    this.drawPresent({
      tex,
      srcRes: this.bakedFrameSize,
      outputRes: this.lastOutputRes,
      view,
      isNormalMap: this.bakedIsNormalMap,
      target: null,
      targetSize: size,
      hasMipmaps: true,
    });
    return true;
  }

  /** Fit the playback backbuffer to the on-screen size so 4K loops don't push 64 MB per frame */
  private chooseBakedCanvasSize(tileGrid: number): number {
    const full = Math.min(
      this.maxTextureSize,
      Math.max(256, Math.min(this.lastOutputRes, this.bakedFrameSize) * tileGrid)
    );
    const cam = this.viewportCamera;
    if (full <= 1024 || !cam || cam.fitSide <= 8) return full;
    const effDpr = Math.min(Math.max(1, cam.dpr || 1), 2);
    const stagePx = Math.ceil((cam.fitSide * cam.zoom * effDpr) / 256) * 256;
    return Math.max(1024, Math.min(full, stagePx));
  }

  // -------------------------------------------------------------------------
  // Low-Memory Zero-Seam Streaming Export (16px up to true 8K 8192×8192!)
  // -------------------------------------------------------------------------

  /**
   * Export one map. Consecutive calls with the same settings and resolution reuse the rendered
   * layers, so a 5-map pack draws terrain, soil, stones and debris once instead of five times.
   */
  public async exportMapBlob(
    channel: ExportMapKey,
    targetRes: TextureResolution,
    opts: {
      style: TextureStyle;
      params: DirtParams;
      seed: number;
      tile: boolean;
      formatOptions?: ExportFormatOptions;
      anim?: AnimationRenderState;
      onProgress?: (pct: number) => void;
      isCancelled?: () => boolean;
    }
  ): Promise<Blob | null> {
    if (this.disposed || this.gl.isContextLost()) return null;
    this.cancelActiveRender?.();
    const { style, params, seed, tile, anim, onProgress } = opts;
    const fmtOpts = opts.formatOptions ?? DEFAULT_EXPORT_FORMAT_OPTIONS;
    const isCancelled = () =>
      this.disposed || this.gl.isContextLost() || Boolean(opts.isCancelled?.());

    const isUnityMask = channel === 'packed' && fmtOpts.channelPack === 'unity_mask';
    const hasAlpha = isUnityMask;
    const effFormat = resolveExportFormatForTarget(fmtOpts.format, hasAlpha);
    const use16BitHeight = channel === 'height' && effFormat === 'png16';
    const isGrayscale = channel === 'height' || channel === 'roughness' || channel === 'ao';
    const internalCh: InternalRenderChannel =
      channel === 'packed' ? 'orm' : use16BitHeight ? 'height16' : channel;
    const transformMode =
      channel === 'normal' && fmtOpts.normalConvention === 'directx'
        ? 'invert_g'
        : isUnityMask
          ? 'orm_to_unity_mask'
          : 'none';
    const view: RenderViewOptions = {
      tileGrid: 1,
      showSeams: false,
      mapChannel: channel === 'packed' ? 'albedo' : channel,
      internalChannelOverride: internalCh,
      anim,
    };
    const encodeStrips = (
      produceTopDownRgbaStrip: (topRowY: number, rows: number) => Uint8Array | null,
      startPct: number
    ) =>
      encodeStreamingRgbaToFormat({
        width: targetRes,
        height: targetRes,
        format: effFormat,
        quality: fmtOpts.quality,
        hasAlpha,
        isGrayscale,
        rg16HeightSource: use16BitHeight,
        produceTopDownRgbaStrip: (topRowY, rows) => {
          const strip = produceTopDownRgbaStrip(topRowY, rows);
          if (strip) transformRgbaBufferInPlace(strip, transformMode);
          return strip;
        },
        onProgress: (frac) => onProgress?.(Math.round(startPct + frac * (100 - startPct))),
        isCancelled,
      });

    // <= maxTextureSize: one seamless pass
    if (targetRes <= this.maxTextureSize) {
      const renderRes = this.resolveInternalWorkRes(targetRes);
      this.ensureLayers({ style, params, seed, tile, workRes: renderRes, anim });
      this.drawCompositePass(params, style, seed, tile, FULL_RECT, view);
      onProgress?.(45);

      if (renderRes > targetRes && use16BitHeight) {
        return encodeStrips(this.createHeight16Downsampler(renderRes, targetRes), 45);
      }
      let source = this.fboComposite!;
      if (renderRes > targetRes) {
        // Area-average low resolutions exactly like the 2D preview does
        this.fboSnapshot = this.ensureSingleFbo(this.fboSnapshot, targetRes, false, false);
        this.drawPresent({
          tex: source.tex,
          srcRes: renderRes,
          outputRes: targetRes,
          view: { tileGrid: 1, showSeams: false },
          isNormalMap: channel === 'normal',
          target: this.fboSnapshot.fbo,
          targetSize: targetRes,
        });
        source = this.fboSnapshot;
      }
      const fbo = source.fbo;
      const strips = new StripBuffers();
      return encodeStrips(
        (topRowY, rows) => this.readTopDownStrip(fbo, targetRes, topRowY, rows, strips),
        45
      );
    }

    // 8K: seamless padded 4×4 chunks -> 4 quads -> streaming strips (~2 MB CPU RAM)
    const quadSize = targetRes / 2;
    if (this.maxTextureSize >= quadSize) {
      const ok = await this.renderPadded8kAtlas({
        params,
        style,
        seed,
        tile,
        view,
        visible: false,
        onProgress: (pct) => onProgress?.(Math.round(pct * 0.65)),
        isCancelled,
      });
      if (!ok) return null;

      const left = new StripBuffers();
      const right = new StripBuffers();
      let combined = new Uint8Array(0);
      const halfRow = quadSize * 4;
      // Strip heights divide the quad size, so a strip never straddles the two quad rows
      return encodeStrips((topRowY, rows) => {
        const inTopHalf = topRowY < quadSize;
        const localTop = inTopHalf ? topRowY : topRowY - quadSize;
        const quadL = this.atlasQuads[inTopHalf ? 2 : 0];
        const quadR = this.atlasQuads[inTopHalf ? 3 : 1];
        if (!quadL || !quadR) return null;
        const l = this.readTopDownStrip(quadL.fbo, quadSize, localTop, rows, left);
        const r = this.readTopDownStrip(quadR.fbo, quadSize, localTop, rows, right);
        const length = targetRes * rows * 4;
        if (combined.length !== length) combined = new Uint8Array(length);
        for (let y = 0; y < rows; y++) {
          combined.set(l.subarray(y * halfRow, (y + 1) * halfRow), y * halfRow * 2);
          combined.set(r.subarray(y * halfRow, (y + 1) * halfRow), y * halfRow * 2 + halfRow);
        }
        return combined;
      }, 65);
    }

    // 8K on GPUs without 4096px targets: render one 1024px tile row at a time, on demand
    return encodeStrips(this.createTileRowRenderer(targetRes, params, style, seed, tile, view), 0);
  }

  /** Read rows [topRowY, topRowY + rows) of a square FBO as top-down RGBA. */
  private readTopDownStrip(
    fbo: WebGLFramebuffer,
    size: number,
    topRowY: number,
    rows: number,
    buffers: StripBuffers
  ): Uint8Array {
    const gl = this.gl;
    const length = size * rows * 4;
    const { raw, flipped } = buffers.ensure(length);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.readPixels(0, size - topRowY - rows, size, rows, gl.RGBA, gl.UNSIGNED_BYTE, raw);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const rowBytes = size * 4;
    for (let y = 0; y < rows; y++) {
      const src = (rows - 1 - y) * rowBytes;
      flipped.set(raw.subarray(src, src + rowBytes), y * rowBytes);
    }
    return flipped;
  }

  /** Exact 16-bit box average: packed high/low bytes must be combined before filtering. */
  private createHeight16Downsampler(
    renderRes: number,
    targetRes: number
  ): (topRowY: number, rows: number) => Uint8Array {
    const gl = this.gl;
    const full = new Uint8Array(renderRes * renderRes * 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fboComposite!.fbo);
    gl.readPixels(0, 0, renderRes, renderRes, gl.RGBA, gl.UNSIGNED_BYTE, full);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    const step = renderRes / targetRes;
    return (topRowY, rows) => {
      const out = new Uint8Array(targetRes * rows * 4);
      for (let r = 0; r < rows; r++) {
        const glRow = targetRes - 1 - (topRowY + r);
        const sy0 = Math.floor(glRow * step);
        const sy1 = Math.min(renderRes, Math.max(sy0 + 1, Math.floor((glRow + 1) * step)));
        for (let x = 0; x < targetRes; x++) {
          const sx0 = Math.floor(x * step);
          const sx1 = Math.min(renderRes, Math.max(sx0 + 1, Math.floor((x + 1) * step)));
          let sum = 0;
          for (let sy = sy0; sy < sy1; sy++) {
            for (let sx = sx0; sx < sx1; sx++) {
              const s = (sy * renderRes + sx) * 4;
              sum += full[s] * 256 + full[s + 1];
            }
          }
          const avg = Math.min(65535, Math.round(sum / ((sy1 - sy0) * (sx1 - sx0))));
          const d = (r * targetRes + x) * 4;
          out[d] = avg >> 8;
          out[d + 1] = avg & 255;
          out[d + 3] = 255;
        }
      }
      return out;
    };
  }

  private createTileRowRenderer(
    targetRes: number,
    params: DirtParams,
    style: TextureStyle,
    seed: number,
    tile: boolean,
    view: RenderViewOptions
  ): (topRowY: number, rows: number) => Uint8Array {
    const gl = this.gl;
    const innerSize = 1024;
    const padPx = computeChunkHaloPx(style, params, targetRes, 24);
    const paddedSize = innerSize + padPx * 2;
    const tilesPerAxis = targetRes / innerSize;
    const rowBytes = targetRes * 4;
    const rowPixels = new Uint8Array(rowBytes * innerSize);
    const tilePixels = new Uint8Array(innerSize * innerSize * 4);
    let loadedRow = -1;

    const renderRow = (tileRow: number) => {
      this.ensurePipelineTargets(paddedSize, tile, true);
      this.drawTerrainInto(this.fboTerrainFull!, params, style, seed, tile, FULL_RECT);
      for (let tx = 0; tx < tilesPerAxis; tx++) {
        const rect: [number, number, number, number] = [
          (tx * innerSize - padPx) / targetRes,
          ((tilesPerAxis - 1 - tileRow) * innerSize - padPx) / targetRes,
          paddedSize / targetRes,
          paddedSize / targetRes,
        ];
        this.drawChunkLayers(params, style, seed, tile, rect, view.anim);
        this.drawCompositePass(params, style, seed, tile, rect, view);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.fboComposite!.fbo);
        gl.readPixels(padPx, padPx, innerSize, innerSize, gl.RGBA, gl.UNSIGNED_BYTE, tilePixels);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        for (let y = 0; y < innerSize; y++) {
          const src = (innerSize - 1 - y) * innerSize * 4;
          rowPixels.set(
            tilePixels.subarray(src, src + innerSize * 4),
            y * rowBytes + tx * innerSize * 4
          );
        }
      }
    };

    // Strip heights divide the 1024px tile size, so a strip never straddles two tile rows
    return (topRowY, rows) => {
      const tileRow = Math.floor(topRowY / innerSize);
      if (tileRow !== loadedRow) {
        renderRow(tileRow);
        loadedRow = tileRow;
      }
      const start = (topRowY - tileRow * innerSize) * rowBytes;
      return rowPixels.subarray(start, start + rows * rowBytes);
    };
  }

  /**
   * @param releaseContext Pass true when the canvas itself is being discarded. Browsers cap live
   * WebGL contexts (~16) and otherwise keep the old one, with its VRAM, until garbage collection.
   */
  public dispose(releaseContext = false): void {
    if (this.disposed) return;
    this.disposed = true;
    this.cancelActiveRender?.();
    const gl = this.gl;

    const freeSingle = (t: FboTarget | null) => {
      if (!t) return;
      gl.deleteTexture(t.tex);
      gl.deleteFramebuffer(t.fbo);
    };
    const freeDual = (t: DualFboTarget | null) => {
      if (!t) return;
      gl.deleteTexture(t.tex0);
      gl.deleteTexture(t.tex1);
      gl.deleteFramebuffer(t.fbo);
    };

    freeSingle(this.fboTerrainFull);
    freeSingle(this.fboWeatherNoise);
    freeSingle(this.fboTerrain);
    freeDual(this.fboGround);
    freeSingle(this.fboContactAO);
    freeDual(this.fboStones);
    freeDual(this.fboDebris);
    freeSingle(this.fboComposite);
    freeSingle(this.fboSnapshot);
    this.releaseAtlasTargets();
    this.clearBakedAnimation();

    gl.deleteProgram(this.progTerrain);
    gl.deleteProgram(this.progWeatherNoise);
    gl.deleteProgram(this.progSoilBase);
    gl.deleteProgram(this.progStones);
    gl.deleteProgram(this.progDebris);
    gl.deleteProgram(this.progComposite);
    gl.deleteProgram(this.progCropBlit);
    gl.deleteProgram(this.progPresent);
    gl.deleteProgram(this.progAtlasPresent);
    gl.deleteVertexArray(this.emptyVao);
    this.uniformCache.clear();
    if (releaseContext) {
      gl.getExtension('WEBGL_lose_context')?.loseContext();
    }
  }
}

/**
 * Offscreen one-shot helper used by the 2-Material Blend Studio to auto-synthesize
 * a crisp Dirt PBR snapshot set if the user clicks Blend before visiting the Dirt tab.
 */
export function synthesizeDefaultDirtPbrSnapshot(
  params: DirtParams = DEFAULT_DIRT_PARAMS,
  style: TextureStyle = 'raw',
  seed = 318421,
  tile = true,
  snapshotSize = 512
): PbrSnapshotSet | null {
  let engine: WebGLDirtEngine | null = null;
  try {
    const offCanvas = document.createElement('canvas');
    offCanvas.width = snapshotSize;
    offCanvas.height = snapshotSize;
    engine = new WebGLDirtEngine(offCanvas);
    return engine.renderSnapshot(params, style, seed, tile, snapshotSize as TextureResolution);
  } catch {
    return null;
  } finally {
    engine?.dispose(true);
  }
}
